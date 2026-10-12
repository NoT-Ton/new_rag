-- Web context/section retrieval v1. Additive: existing history/corpus unchanged.
BEGIN;
SET search_path TO public,extensions;
ALTER TABLE public.b0_requests ADD COLUMN IF NOT EXISTS diagnostics jsonb NOT NULL DEFAULT '[]'::jsonb;
CREATE OR REPLACE FUNCTION public.b0_get_chunks(corpus_key text, chunk_keys text[])
RETURNS TABLE(metadata jsonb)
LANGUAGE sql STABLE SET search_path=public,extensions AS $$
  SELECT c.metadata FROM public.b0_chunks c
  WHERE c.corpus_hash=corpus_key AND c.chunk_id=ANY(chunk_keys[1:200]);
$$;
REVOKE ALL ON FUNCTION public.b0_get_chunks(text,text[]) FROM PUBLIC;
DO $$ BEGIN
  IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
    REVOKE ALL ON FUNCTION public.b0_get_chunks(text,text[]) FROM anon,authenticated;
  END IF;
  IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname='service_role') THEN
    GRANT EXECUTE ON FUNCTION public.b0_get_chunks(text,text[]) TO service_role;
  END IF;
END $$;

CREATE OR REPLACE FUNCTION public.b0_dispatch(op text, payload jsonb, browser_token_hash text)
RETURNS jsonb LANGUAGE plpgsql SET search_path=public,extensions AS $$
DECLARE
  b public.b0_browsers; p public.b0_participants; c public.b0_conversations;
  r public.b0_requests; cid uuid; rid uuid; new_lease uuid; n integer; history_json jsonb;
BEGIN
  IF op='session_set' THEN
    IF length(btrim(payload->>'studentCode')) NOT BETWEEN 1 AND 100 THEN RAISE EXCEPTION 'B0_CONFLICT'; END IF;
    INSERT INTO public.b0_browsers(token_hash) VALUES(browser_token_hash) ON CONFLICT DO NOTHING;
  END IF;
  SELECT * INTO b FROM public.b0_browsers WHERE token_hash=browser_token_hash FOR UPDATE;
  IF b.id IS NULL THEN
    IF op='session_get' THEN RETURN jsonb_build_object('studentCode',NULL); END IF;
    RAISE EXCEPTION 'B0_SESSION';
  END IF;
  IF op='session_set' THEN
    INSERT INTO public.b0_participants(browser_id,student_code) VALUES(b.id,btrim(payload->>'studentCode')) ON CONFLICT DO NOTHING;
    SELECT * INTO p FROM public.b0_participants WHERE browser_id=b.id AND student_code=btrim(payload->>'studentCode');
    UPDATE public.b0_browsers SET active_participant_id=p.id WHERE id=b.id;
    RETURN jsonb_build_object('studentCode',p.student_code);
  END IF;
  SELECT * INTO p FROM public.b0_participants WHERE id=b.active_participant_id AND browser_id=b.id;
  IF op='session_get' THEN RETURN jsonb_build_object('studentCode',p.student_code); END IF;
  IF p.id IS NULL THEN RAISE EXCEPTION 'B0_SESSION'; END IF;
  IF op='conversations' THEN
    RETURN coalesce((SELECT jsonb_agg(to_jsonb(t) ORDER BY t.updated_at DESC) FROM
      (SELECT id,title,updated_at FROM public.b0_conversations WHERE participant_id=p.id ORDER BY updated_at DESC) t),'[]');
  END IF;
  IF op='conversation_create' THEN
    INSERT INTO public.b0_conversations(participant_id) VALUES(p.id) RETURNING * INTO c;
    RETURN jsonb_build_object('id',c.id,'title',c.title,'updated_at',c.updated_at);
  END IF;
  cid:=(payload->>'conversationId')::uuid;
  SELECT co.* INTO c FROM public.b0_conversations co JOIN public.b0_participants pa ON pa.id=co.participant_id
    WHERE co.id=cid AND (co.participant_id=p.id OR (op IN ('finish','fail') AND pa.browser_id=b.id)) FOR UPDATE OF co;
  IF c.id IS NULL THEN RAISE EXCEPTION 'B0_NOT_FOUND'; END IF;
  -- Recover an abandoned invocation after the server timeout plus a grace period.
  UPDATE public.b0_messages m SET status='failed',content=CASE WHEN m.role='assistant' THEN 'คำขอก่อนหน้าหยุดทำงาน กรุณาลองใหม่' ELSE m.content END
    FROM public.b0_requests q WHERE m.request_id=q.id AND q.conversation_id=cid AND q.state='pending' AND q.started_at<now()-interval '300 seconds';
  UPDATE public.b0_requests SET state='failed',error_message='คำขอก่อนหน้าหยุดทำงาน กรุณาลองใหม่'
    WHERE conversation_id=cid AND state='pending' AND started_at<now()-interval '300 seconds';
  IF op='messages' THEN
    RETURN coalesce((SELECT jsonb_agg(to_jsonb(m) ORDER BY turn_index,CASE role WHEN 'user' THEN 0 ELSE 1 END)
      FROM public.b0_messages m WHERE conversation_id=cid),'[]');
  END IF;
  rid:=(payload->>'requestId')::uuid;
  SELECT * INTO r FROM public.b0_requests WHERE id=rid;
  IF op='begin' THEN
    IF r.id IS NOT NULL THEN
      IF r.conversation_id<>cid OR r.question<>payload->>'message' THEN RAISE EXCEPTION 'B0_CONFLICT'; END IF;
      IF r.state='complete' THEN RETURN jsonb_build_object('requestId',rid,'replay',true,'result',r.result,'history','[]'); END IF;
      IF r.state='pending' THEN RAISE EXCEPTION 'B0_BUSY'; END IF;
      IF EXISTS(SELECT 1 FROM public.b0_requests WHERE conversation_id=cid AND turn_index>r.turn_index) THEN RAISE EXCEPTION 'B0_CONFLICT'; END IF;
    END IF;
    IF EXISTS(SELECT 1 FROM public.b0_requests WHERE conversation_id=cid AND state='pending') THEN RAISE EXCEPTION 'B0_BUSY'; END IF;
    IF (SELECT count(*) FROM public.b0_rate_events WHERE browser_id=b.id AND created_at>now()-interval '1 minute')>=greatest(1,least(60,(payload->>'rateLimit')::integer)) THEN RAISE EXCEPTION 'B0_RATE'; END IF;
    INSERT INTO public.b0_rate_events(browser_id) VALUES(b.id);
    new_lease:=gen_random_uuid();
    IF r.id IS NULL THEN
      SELECT coalesce(max(turn_index),0)+1 INTO n FROM public.b0_requests WHERE conversation_id=cid;
      INSERT INTO public.b0_requests(id,conversation_id,question,turn_index,state,lease) VALUES(rid,cid,payload->>'message',n,'pending',new_lease) RETURNING * INTO r;
      INSERT INTO public.b0_messages(request_id,conversation_id,turn_index,role,content,status) VALUES
        (rid,cid,n,'user',r.question,'pending'),(rid,cid,n,'assistant','','pending');
    ELSE
      UPDATE public.b0_requests SET state='pending',lease=new_lease,started_at=now(),error_message=NULL WHERE id=rid RETURNING * INTO r;
      UPDATE public.b0_messages SET status='pending',content=CASE role WHEN 'user' THEN r.question ELSE '' END,metadata='{}' WHERE request_id=rid;
    END IF;
    SELECT coalesce(jsonb_agg(jsonb_build_object('turn_id','t'||m.turn_index||':'||m.role,'role',m.role,'content',m.content,'resolution',m.metadata->'resolution')
      ORDER BY m.turn_index,CASE m.role WHEN 'user' THEN 0 ELSE 1 END),'[]') INTO history_json
      FROM public.b0_messages m JOIN public.b0_requests q ON q.id=m.request_id
      WHERE m.conversation_id=cid AND q.state='complete';
    UPDATE public.b0_conversations SET title=CASE WHEN title='บทสนทนาใหม่' THEN left(r.question,64) ELSE title END,updated_at=now() WHERE id=cid;
    RETURN jsonb_build_object('requestId',rid,'lease',new_lease,'turnIndex',r.turn_index,'replay',false,'history',history_json);
  END IF;
  -- Finish/fail stays bound to the participant selected when begin ran. Server supplies the
  -- original browser token; switching student codes must not redirect an in-flight answer.
  IF r.id IS NULL OR r.conversation_id<>cid OR r.lease<>(payload->>'lease')::uuid OR r.state<>'pending' THEN RAISE EXCEPTION 'B0_CONFLICT'; END IF;
  IF op IN ('finish','fail') THEN
    INSERT INTO public.b0_usage(request_id,lease,payload) SELECT rid,r.lease,value FROM jsonb_array_elements(coalesce(payload->'usage','[]'));
    UPDATE public.b0_requests SET state=CASE op WHEN 'finish' THEN 'complete' ELSE 'failed' END,
      result=payload->'result',error_message=payload->>'error',
      diagnostics=diagnostics || jsonb_build_array(jsonb_build_object('lease',r.lease,'attempts',coalesce(payload->'diagnostics','[]'::jsonb))) WHERE id=rid;
    UPDATE public.b0_messages SET status=CASE op WHEN 'finish' THEN 'complete' ELSE 'failed' END,
      content=CASE role WHEN 'user' THEN r.question ELSE CASE op WHEN 'finish' THEN payload->'result'->'answer'->>'answer' ELSE payload->>'error' END END,
      metadata=CASE role WHEN 'assistant' THEN coalesce(payload->'result','{}') ELSE '{}' END WHERE request_id=rid;
    UPDATE public.b0_conversations SET updated_at=now() WHERE id=cid;
    RETURN jsonb_build_object('ok',true);
  END IF;
  RAISE EXCEPTION 'B0_CONFLICT';
END;
$$;

COMMIT;

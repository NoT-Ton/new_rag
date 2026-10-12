-- Read-only conversation export for the Supabase SQL Editor.
-- One row per request/turn, including complete, failed and pending requests.
-- Edit only the two filters below; NULL means all students/conversations.
-- Keep student codes as text, e.g. '00123'::text.
WITH params AS (
  SELECT
    NULL::text AS student_code,
    NULL::uuid AS conversation_id
),
selected_requests AS (
  SELECT
    r.*,
    p.student_code,
    p.id AS participant_id,
    c.title AS conversation_title
  FROM public.b0_requests AS r
  JOIN public.b0_conversations AS c ON c.id = r.conversation_id
  JOIN public.b0_participants AS p ON p.id = c.participant_id
  CROSS JOIN params AS filters
  WHERE (filters.student_code IS NULL OR p.student_code = filters.student_code)
    AND (filters.conversation_id IS NULL OR c.id = filters.conversation_id)
),
usage_by_request AS (
  -- Aggregate before joining messages so multiple model calls/retries cannot
  -- multiply the exported turns. Preserve each usage row's lease and payload.
  SELECT
    u.request_id,
    jsonb_agg(to_jsonb(u) ORDER BY u.created_at, u.id) AS usage_json
  FROM public.b0_usage AS u
  JOIN selected_requests AS r ON r.id = u.request_id
  GROUP BY u.request_id
),
export_rows AS (
  SELECT
    r.student_code,
    r.participant_id,
    r.conversation_id,
    r.conversation_title,
    r.id AS request_id,
    r.turn_index,
    to_char(r.created_at AT TIME ZONE 'UTC',
      'YYYY-MM-DD"T"HH24:MI:SS.US"Z"') AS request_created_at_utc,
    r.state AS status,
    r.question,
    -- A failed request's assistant message contains an error, not an answer.
    CASE WHEN r.state = 'complete'
      THEN coalesce(a.content, r.result #>> '{answer,answer}')
    END AS answer,
    r.error_message,
    r.result ->> 'mode' AS mode,
    r.result AS result_json,
    usage.usage_json,
    r.diagnostics AS diagnostics_json
  FROM selected_requests AS r
  LEFT JOIN public.b0_messages AS a
    ON a.request_id = r.id AND a.role = 'assistant'
  LEFT JOIN usage_by_request AS usage ON usage.request_id = r.id
)
SELECT * FROM export_rows
ORDER BY student_code COLLATE "C", participant_id, conversation_id,
  turn_index, request_id;

-- To verify the expected CSV row count, replace ONLY the final SELECT above
-- (including its ORDER BY) with this SELECT; keep the same WITH and filters:
-- SELECT count(*) AS exported_rows,
--        count(DISTINCT request_id) AS unique_requests
-- FROM export_rows;

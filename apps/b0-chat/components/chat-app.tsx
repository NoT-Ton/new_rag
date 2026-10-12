"use client";
import { useCallback,useEffect,useRef,useState } from "react";
import { AssistantRuntimeProvider,ComposerPrimitive,MessagePrimitive,ThreadPrimitive,useAuiState,useExternalStoreRuntime,type AppendMessage,type ThreadMessageLike } from "@assistant-ui/react";
import { ArrowRight,BookOpen,Check,ChevronRight,FileText,History as HistoryIcon,Menu,MessageSquare,Plus,Send,Sparkles,UserRound,X } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import type { AnswerResult,Citation,Conversation,Message,Session } from "@/lib/types";
import { messageMarkdown } from "@/lib/message-markdown";
import {AnswerDiagram} from './answer-diagram';

async function api<T>(url:string,options?:RequestInit):Promise<T> {
  const response=await fetch(url,{...options,cache:'no-store'});
  const data=await response.json();
  if(!response.ok) throw new Error(data.error||'ไม่สามารถเชื่อมต่อบริการได้');
  return data as T;
}
const post=(value:unknown):RequestInit=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
const suggestions=['ประชากรและกลุ่มตัวอย่างต่างกันอย่างไร?','อธิบายความตรงและความเชื่อมั่นของเครื่องมือ','สูตร KR-20 ใช้ในกรณีใด?'];
function Logo({small=false}:{small?:boolean}) {return <div className={`logo ${small?'small':''}`}><BookOpen size={small?18:25}/></div>;}
function Identity({onDone,current,error:initialError}:{onDone:(s:Session)=>void;current:string|null;error:string}) {
  const [code,setCode]=useState(current||''),[busy,setBusy]=useState(false),[error,setError]=useState(initialError);
  return <main className="entry">
    <section className="entry-story"><div className="entry-brand"><Logo/><span>ผู้ช่วยงานวิจัย<small>THAI TEXTBOOK ASSISTANT</small></span></div>
      <div className="entry-copy"><span className="eyebrow">เรียนรู้จากหลักฐาน</span><h1>คำถามของคุณ<br/>มีหนังสือช่วยตอบ</h1><p>ค้นแนวคิด วิธีการ และสูตรจากตำราระเบียบวิธีวิจัย<br/>พร้อมแหล่งอ้างอิงที่เปิดอ่านได้ทุกคำตอบ</p>
        <div className="book-stack"><div className="book-card"><FileText size={28}/><strong>ระเบียบวิธีวิจัย</strong><span>แนวคิด · เครื่องมือ · การวิเคราะห์</span><div className="book-lines"><i/><i/><i/></div></div><div className="mini-card"><Check size={17}/><span>อ้างอิงชื่อหนังสือและหน้า</span></div></div>
      </div><p className="entry-foot">10 หนังสือ <span>·</span> 294 หน้า <span>·</span> หลักฐานภาษาไทย</p></section>
    <section className="entry-form"><div className="entry-form-inner"><span className="eyebrow">เริ่มบทสนทนา</span><h2>ยินดีต้อนรับ</h2><p className="muted">ระบุรหัสนักศึกษาเพื่อเก็บประวัติของคุณ<br/>และกลับมาคุยต่อบนเบราว์เซอร์นี้</p>
      <form onSubmit={async e=>{e.preventDefault();setBusy(true);setError('');try{onDone(await api<Session>('/api/session',post({studentCode:code.trim()})));}catch(e){setError((e as Error).message);}finally{setBusy(false);}}}>
        <label htmlFor="student-code">รหัสนักศึกษา</label><input id="student-code" placeholder="เช่น DEMO-001" autoComplete="off" maxLength={100} value={code} onChange={e=>setCode(e.target.value)} autoFocus/>
        <p className="field-hint">ใส่เป็นข้อความได้ ไม่จำกัดจำนวนหลัก</p>{error&&<p role="alert" className="error">{error}</p>}
        <button className="primary entry-submit" disabled={!code.trim()||busy}>{busy?'กำลังเปิดประวัติ…':'เริ่มสนทนา'}<ArrowRight size={18}/></button>
      </form><div className="identity-note"><HistoryIcon size={18}/><p>ประวัติผูกกับรหัสและเบราว์เซอร์นี้<br/><span>เปลี่ยนเครื่องหรือล้างข้อมูลเบราว์เซอร์จะเริ่มประวัติใหม่</span></p></div>
    </div></section>
  </main>;
}
function ChatMessage({onSource}:{onSource:(c:Citation)=>void}) {
  const original=useAuiState(s=>s.message.metadata.custom.original) as Message|undefined;
  if(!original) return null;
  const sources=original.metadata.sources||[];
  const text=original.role==='assistant'?messageMarkdown(original.content,sources):original.content;
  return <MessagePrimitive.Root className={`message ${original.role}`}>
    {original.role==='assistant'&&<div className="assistant-avatar"><Sparkles size={17}/></div>}
    <div className="message-body">{original.role==='assistant'&&<div className="assistant-name">ผู้ช่วยงานวิจัย</div>}
      {original.role==='assistant'&&original.metadata.answer?.diagram&&<AnswerDiagram diagram={original.metadata.answer.diagram}/>}
      <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]} components={{a:({href,children})=>{
        if(href?.startsWith('#source-')) {const n=Number(href.slice(8));return <button className="inline-citation" onClick={()=>sources[n]&&onSource(sources[n])} aria-label={`ดูแหล่งอ้างอิง ${n+1}`}>{children}</button>;}
        return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
      }}}>{text}</ReactMarkdown></div>
      {original.role==='assistant'&&sources.length>0&&<div className="sources"><span className="sources-label"><BookOpen size={13}/>แหล่งอ้างอิง</span>{sources.map((c,i)=><button key={c.chunkId} onClick={()=>onSource(c)}><span>{i+1}</span><span className="source-name">{c.filename.replace(/\.pdf$/i,'')}<small>PDF หน้า {c.pdfPage}</small></span><ChevronRight size={15}/></button>)}</div>}
      {!!original.metadata.citationErrors?.length&&<p className="citation-warning">มีรายการอ้างอิงที่ตรวจสอบไม่ได้ โปรดตรวจหลักฐานประกอบคำตอบ</p>}
    </div>
  </MessagePrimitive.Root>;
}
function ActiveThread({messages,isRunning,status,onSend,onSource}:{messages:Message[];isRunning:boolean;status:string;onSend:(s:string)=>Promise<void>;onSource:(c:Citation)=>void}) {
  const runtime=useExternalStoreRuntime({messages:messages.filter(m=>m.content),isRunning,
    convertMessage:(message:Message):ThreadMessageLike=>({id:message.id,role:message.role,content:[{type:'text',text:message.content}],createdAt:new Date(message.created_at),metadata:{custom:{original:message}}}),
    onNew:async(message:AppendMessage)=>{const text=message.content.filter(p=>p.type==='text').map(p=>p.text).join('\n');if(text.trim()) await onSend(text);},
  });
  const CustomMessage=useCallback(()=> <ChatMessage onSource={onSource}/>,[onSource]);
  return <AssistantRuntimeProvider runtime={runtime}><ThreadPrimitive.Root className="thread">
    <ThreadPrimitive.Viewport className="thread-viewport">
      {!messages.length&&<section className="welcome"><div className="welcome-mark"><Sparkles size={30}/></div><span className="eyebrow">ผู้ช่วยค้นคว้าของคุณ</span><h1>วันนี้อยากเรียนรู้เรื่องอะไร?</h1><p>ถามเกี่ยวกับระเบียบวิธีวิจัย แล้วอ่านคำตอบ<br className="mobile-break"/>พร้อมหลักฐานจากหนังสือ</p><div className="suggestions">{suggestions.map(s=><button key={s} onClick={()=>void onSend(s)} disabled={isRunning}><MessageSquare size={17}/><span>{s}</span><ArrowRight size={16}/></button>)}</div><div className="welcome-note"><BookOpen size={14}/> คำตอบอ้างอิงจากตำราที่เตรียมไว้ 10 หนังสือ</div></section>}
      <div className="messages"><ThreadPrimitive.Messages components={{Message:CustomMessage}}/>{isRunning&&<div role="status" className="thinking"><span className="pulse"/>{status||'กำลังประมวลผลคำถาม'}</div>}</div>
    </ThreadPrimitive.Viewport>
    <div className="composer-area"><ComposerPrimitive.Root className="composer"><ComposerPrimitive.Input placeholder="พิมพ์คำถามเกี่ยวกับงานวิจัย…" aria-label="คำถาม" maxLength={4000} className="composer-input"/><ComposerPrimitive.Send className="send" aria-label="ส่งคำถาม"><Send size={19}/></ComposerPrimitive.Send></ComposerPrimitive.Root><p className="composer-hint">ตรวจแหล่งอ้างอิงประกอบคำตอบเสมอ · Enter เพื่อส่ง / Shift + Enter เพื่อขึ้นบรรทัดใหม่</p></div>
  </ThreadPrimitive.Root></AssistantRuntimeProvider>;
}
export function ChatApp() {
  const [session,setSession]=useState<Session|null>(null),[boot,setBoot]=useState(true),[identity,setIdentity]=useState(false);
  const [conversations,setConversations]=useState<Conversation[]>([]),[active,setActive]=useState<string|null>(null),[messages,setMessages]=useState<Message[]>([]);
  const [sending,setSending]=useState(false),[status,setStatus]=useState(''),[error,setError]=useState(''),[source,setSource]=useState<Citation|null>(null),[drawer,setDrawer]=useState(false);
  const [failed,setFailed]=useState<{message:string;requestId:string;conversationId:string}|null>(null);
  const epoch=useRef(0),activeRef=useRef<string|null>(null),busyRef=useRef(false);
  useEffect(()=>{
    if(!source)return;
    const previous=document.activeElement as HTMLElement|null;
    const panel=document.querySelector<HTMLElement>('.source-sheet');
    const handle=(event:KeyboardEvent)=>{
      if(event.key==='Escape'){setSource(null);return;}
      if(event.key==='Tab'&&panel){const targets=panel.querySelectorAll<HTMLElement>('button,a[href],input,textarea,[tabindex="0"]');const first=targets[0],last=targets[targets.length-1];if(event.shiftKey&&document.activeElement===first){event.preventDefault();last?.focus();}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first?.focus();}}
    };
    document.addEventListener('keydown',handle);return()=>{document.removeEventListener('keydown',handle);previous?.focus();};
  },[source]);
  const loadList=useCallback(async()=>{const data=await api<Conversation[]>('/api/conversations');setConversations(data);return data;},[]);
  const openConversation=useCallback(async(id:string)=>{
    const generation=++epoch.current;setError('');setFailed(null);setSource(null);setDrawer(false);activeRef.current=id;setActive(id);setMessages([]);
    try{const rows=await api<Message[]>(`/api/conversations/${id}/messages`);if(epoch.current===generation){setMessages(rows);const last=rows.at(-1);const user=rows.find(m=>m.request_id===last?.request_id&&m.role==='user');if(last?.status==='failed'&&user)setFailed({conversationId:id,requestId:last.request_id,message:user.content});}}
    catch(e){if(epoch.current===generation)setError((e as Error).message);}
  },[]);
  const enter=useCallback(async(s:Session)=>{setSession(s);setIdentity(false);setMessages([]);setActive(null);activeRef.current=null;setFailed(null);setError('');const list=await loadList();if(list[0])await openConversation(list[0].id);},[loadList,openConversation]);
  useEffect(()=>{let mounted=true;(async()=>{try{const s=await api<Session>('/api/session');if(mounted){setSession(s);if(s.studentCode) await enter(s);}}catch(e){if(mounted)setError((e as Error).message);}finally{if(mounted)setBoot(false);}})();return()=>{mounted=false;};},[enter]);
  useEffect(()=>{
    if(sending||!active||!messages.some(m=>m.status==='pending'))return;
    const id=active,gen=epoch.current;const timer=setInterval(async()=>{try{const rows=await api<Message[]>(`/api/conversations/${id}/messages`);if(epoch.current===gen){setMessages(rows);const last=rows.at(-1),user=rows.find(m=>m.request_id===last?.request_id&&m.role==='user');if(last?.status==='failed'&&user)setFailed({conversationId:id,requestId:last.request_id,message:user.content});}}catch(e){setError((e as Error).message);}},3000);
    return()=>clearInterval(timer);
  },[active,messages,sending]);
  const newChat=async()=>{if(busyRef.current)return;try{const c=await api<Conversation>('/api/conversations',post({}));await loadList();await openConversation(c.id);}catch(e){setError((e as Error).message);}};
  const send=async(message:string,retry?:{requestId:string;conversationId:string})=>{
    if(busyRef.current)return;busyRef.current=true;setSending(true);setError('');setFailed(null);setStatus('กำลังเปิดบทสนทนา');
    let id=retry?.conversationId||activeRef.current;const requestId=retry?.requestId||crypto.randomUUID();
    try {
      if(!id){const c=await api<Conversation>('/api/conversations',post({}));id=c.id;activeRef.current=id;setActive(id);await loadList();}
      const generation=epoch.current;
      setMessages(rows=>[...rows.filter(m=>m.request_id!==requestId),{id:requestId+'-optimistic',request_id:requestId,turn_index:0,role:'user',content:message,status:'pending',metadata:{},created_at:new Date().toISOString()}]);
      const response=await fetch('/api/chat',post({conversationId:id,message,requestId}));
      if(!response.ok){const data=await response.json();throw new Error(data.error||'ไม่สามารถส่งคำถามได้');}
      if(!response.body)throw new Error('ไม่สามารถอ่านคำตอบได้');
      const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',complete=false;
      const handle=(line:string)=>{if(!line.trim())return;const event=JSON.parse(line) as {type:string;message?:string;error?:string;result?:AnswerResult};if(event.type==='status'&&epoch.current===generation)setStatus(event.message||'');if(event.type==='error')throw new Error(event.error);if(event.type==='result')complete=true;};
      while(true){const {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let newline;while((newline=buffer.indexOf('\n'))>=0){const line=buffer.slice(0,newline);buffer=buffer.slice(newline+1);handle(line);}}
      buffer+=decoder.decode();if(buffer.trim())handle(buffer);if(!complete)throw new Error('การเชื่อมต่อขาดหาย กรุณาลองใหม่เพื่อตรวจคำตอบเดิม');
    }catch(e){setError((e as Error).message);if(id)setFailed({message,conversationId:id,requestId});}
    finally{
      if(id)try{setMessages(await api<Message[]>(`/api/conversations/${id}/messages`));await loadList();}catch(e){setError((e as Error).message);}
      setSending(false);busyRef.current=false;setStatus('');
    }
  };
  const showSource=useCallback((c:Citation)=>setSource(c),[]);
  if(boot)return <div className="boot"><Logo/><p>กำลังเปิดผู้ช่วยงานวิจัย…</p></div>;
  if(!session?.studentCode||identity)return <Identity current={session?.studentCode||null} error={error} onDone={s=>void enter(s).catch(e=>setError(e.message))}/>;
  const running=sending||messages.some(m=>m.status==='pending');
  return <main className="app-shell">
    {drawer&&<button className="drawer-backdrop" aria-label="ปิดรายการสนทนา" onClick={()=>setDrawer(false)}/>}
    <aside className={`sidebar ${drawer?'open':''}`}><div className="sidebar-brand"><Logo small/><span>ผู้ช่วยงานวิจัย<small>TEXTBOOK CHAT</small></span><button className="mobile-only icon-button" aria-label="ปิดเมนู" onClick={()=>setDrawer(false)}><X size={19}/></button></div>
      <button className="new-chat" onClick={()=>void newChat()} disabled={running}><Plus size={18}/>บทสนทนาใหม่</button><div className="sidebar-label">ประวัติการสนทนา</div>
      <nav aria-label="บทสนทนา" className="conversation-list">{!conversations.length&&<p className="empty-history">บทสนทนาของคุณจะอยู่ที่นี่</p>}{conversations.map(c=><button className={c.id===active?'selected':''} key={c.id} onClick={()=>void openConversation(c.id)} disabled={running}><MessageSquare size={16}/><span>{c.title}</span></button>)}</nav>
      <div className="library-note"><BookOpen size={17}/><div>คลังตำรางานวิจัย<small>10 หนังสือ · 294 หน้า</small></div><span className="library-dot"/></div>
      <div className="student-panel"><div className="student-avatar"><UserRound size={18}/></div><div><small>รหัสนักศึกษา</small><strong>{session.studentCode}</strong></div><button className="icon-button" aria-label="เปลี่ยนรหัสนักศึกษา" disabled={running} onClick={()=>{setIdentity(true);setDrawer(false);setError('');}}><ArrowRight size={18}/></button></div>
    </aside>
    <section className="main-panel"><header className="topbar"><button className="mobile-only icon-button" aria-label="เปิดเมนู" onClick={()=>setDrawer(true)}><Menu size={21}/></button><div><strong>สนทนากับตำรา</strong><span>ค้นคำตอบ พร้อมอ่านหลักฐาน</span></div><div className="corpus-badge"><span/>หนังสือ 10 เล่ม</div></header>
      {session.mode==='fixture'&&<div className="fixture-banner">โหมดทดสอบหน้าจอ · คำตอบตัวอย่าง ไม่ได้เรียก OpenRouter</div>}
      {error&&<div className="error-banner" role="alert"><span>{error}</span>{failed&&<button disabled={running} onClick={()=>void send(failed.message,failed)}>ลองใหม่</button>}</div>}
      <ActiveThread key={active||'new'} messages={messages} isRunning={running} status={status} onSend={s=>send(s)} onSource={showSource}/>
      {failed&&!error&&<div className="retry-footer"><button disabled={running} onClick={()=>void send(failed.message,failed)}>ลองคำถามล่าสุดอีกครั้ง</button></div>}
    </section>
    {source&&<div className="source-overlay" role="dialog" aria-modal="true" aria-labelledby="source-title" onClick={()=>setSource(null)}><section className="source-sheet" onClick={e=>e.stopPropagation()}><div className="source-heading"><span className="eyebrow"><BookOpen size={15}/>หลักฐานจากหนังสือ</span><button autoFocus className="icon-button" aria-label="ปิดแหล่งอ้างอิง" onClick={()=>setSource(null)}><X size={21}/></button></div><h2 id="source-title">{source.filename}</h2><div className="page-chip">PDF หน้า {source.pdfPage}{source.printedPage?` · หน้าพิมพ์ ${source.printedPage}`:''}</div><div className="source-excerpt"><ReactMarkdown remarkPlugins={[remarkGfm,remarkMath]} rehypePlugins={[rehypeKatex]}>{source.excerpt}</ReactMarkdown></div><p className="source-footnote">ข้อความจาก corpus ที่เตรียมไว้ · ตรวจเทียบกับหน้าหนังสือเมื่อต้องใช้อ้างอิงทางวิชาการ</p></section></div>}
  </main>;
}

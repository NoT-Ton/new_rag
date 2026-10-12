import type { Citation } from './types';

// Format stored answers too: a legacy answer may contain an unverified source ID.
export function messageMarkdown(content:string,sources:Citation[]) {
  const index=new Map(sources.map((source,i)=>[source.chunkId,i]));
  return content
    .replace(/\\\((.*?)\\\)/gs,'$$$1$')
    .replace(/\\\[([\s\S]*?)\\\]/g,'$$$$$1$$$$')
    .replace(/\[([^\[\]\s]+\.c\d+)\]/g,(_match,id:string)=>{
      const i=index.get(id);
      return i===undefined?'':`[${i+1}](#source-${i})`;
    })
    .replace(/\[t(\d+):(user|assistant)\]/g,(_match,turn:string,role:string)=>
      `(${role==='user'?'ข้อมูลที่คุณระบุ':'บริบทบทสนทนา'} · เทิร์น ${turn})`);
}

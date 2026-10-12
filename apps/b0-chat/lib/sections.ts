import { readFileSync } from 'node:fs';
import path from 'node:path';
export type Section = {id:string;documentId:string;filename:string;title:string;chunkIds:string[]};
type SectionIndex = {corpusHash:string;version:string;sections:Section[];corpusChunkIds:string[]};
let index:SectionIndex|undefined;
export const retrievalVersion='web-context-sections-v1';
export function sectionIndex() {
  index ||= JSON.parse(readFileSync(path.join(process.cwd(),'assets/sections.json'),'utf8')) as SectionIndex;
  if(process.env.B0_CORPUS_HASH && index.corpusHash!==process.env.B0_CORPUS_HASH)throw new Error('Section index corpus mismatch');
  return index;
}
const normalized=(s:string)=>s.normalize('NFKC').toLowerCase().replace(/[\s\p{P}\p{S}\u200b]+/gu,'');
export function findSections(question:string, source=sectionIndex().sections, embedded=false) {
  const book=question.match(/(?:หนังสือ|เล่ม)(?:ที่)?\s*(\d+)/)?.[1];
  let q=question.replace(/(?:ใน|จาก)?(?:หนังสือ|เล่ม)(?:ที่)?\s*\d+/g,'').trim();
  q=q.replace(/^(?:ช่วย)?(?:อธิบาย|บอก|สรุป)(?:เรื่อง|หัวข้อ)?\s*/,'').replace(/(?:คืออะไร|หมายถึงอะไร|มีอะไรบ้าง|ให้หน่อย|ครับ|ค่ะ|คะ|หน่อย|\?)+\s*$/g,'');
  return source.filter(s=>{
    if(book && !new RegExp(`^${book}(?:\\s|\\.)`).test(s.filename))return false;
    const aliases=[s.title,s.title.replace(/ทั่วไป/g,''),s.title.replace(/\([^)]*\)/g,'').trim(),...Array.from(s.title.matchAll(/\(([^)]+)\)/g),m=>m[1])];
    return aliases.some(a=>normalized(a).length>=4&&(normalized(a)===normalized(q)||(embedded&&normalized(a).length>=10&&normalized(q).includes(normalized(a)))));
  });
}

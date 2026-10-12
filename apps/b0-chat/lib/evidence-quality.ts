import type {Chunk} from './types';

// A textbook's example research question is evidence that a term is mentioned,
// not a definition of that term. Keep this narrow: do not reject explanatory
// prose merely because it also contains a question or lacks a literal keyword.
export function definitionMentionOnly(question:string,chunks:Chunk[]) {
  const term=question.trim().match(/^([a-z][a-z0-9 ()/\-]{1,79})\s*(?:คืออะไร|หมายถึงอะไร)[?？]*$/i)?.[1].trim();
  if(!term)return null;
  const normalize=(s:string)=>s.toLowerCase().replace(/\s+/g,'');
  const mentions=chunks.filter(c=>normalize(c.text).includes(normalize(term)));
  const exampleOnly=(text:string)=>text.length<600&&/อย่างไร|หรือไม่|เท่าใด|[?？]/.test(text)
    &&!/(?:หมายถึง|นิยาม|คือ|defined as|refers to)/i.test(text);
  return mentions.length&&mentions.every(c=>exampleOnly(c.text))?{term,mentions}:null;
}

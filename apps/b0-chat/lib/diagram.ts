import {z} from 'zod';

export const diagramSchema=z.object({
  title:z.string().trim().min(1).max(140),
  nodes:z.array(z.object({id:z.string().regex(/^[a-zA-Z0-9_-]{1,24}$/),label:z.string().trim().min(1).max(160)}).strict()).min(2).max(6),
  edges:z.array(z.object({from:z.string(),to:z.string(),label:z.string().max(60)}).strict()).max(8),
}).strict();
// Apply text bounds locally; do not constrain multiline generation with maxLength.
export const diagramGenerationSchema=z.object({title:z.string(),nodes:z.array(z.object({id:z.string(),label:z.string()}).strict()).min(2).max(6),edges:z.array(z.object({from:z.string(),to:z.string(),label:z.string()}).strict()).max(8)}).strict();
export type Diagram=z.infer<typeof diagramSchema>;
export function requestsDiagram(question:string) {
  return /แผนภาพ|แผนผัง|ผังงาน|เป็น(?:รูป|ภาพ)|(?:วาด|สร้าง|ทำ)(?:รูป|ภาพ)|\b(?:diagram|flowchart)\b/i.test(question)
    && !/ไม่(?:ต้อง|เอา|ให้)(?:วาด|สร้าง|ทำ)?(?:รูป|ภาพ|แผนภาพ|แผนผัง)/.test(question);
}
export function validDiagram(value:unknown):value is Diagram {
  const parsed=diagramSchema.safeParse(value);if(!parsed.success)return false;
  const {nodes,edges}=parsed.data,ids=new Set(nodes.map(n=>n.id));
  return ids.size===nodes.length&&edges.every(e=>ids.has(e.from)&&ids.has(e.to)&&e.from!==e.to);
}
const escapeXml=(text:string)=>text.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]!));
function lines(text:string,width:number) {
  const chars=[...new Intl.Segmenter('th',{granularity:'grapheme'}).segment(text.replace(/\s+/g,' '))].map(x=>x.segment);
  const result:string[]=[];for(let i=0;i<chars.length;i+=width)result.push(chars.slice(i,i+width).join(''));return result;
}
// Render only our fixed SVG primitives. Model output is escaped text, never SVG/HTML.
export function diagramSvg(diagram:Diagram) {
  if(!validDiagram(diagram))throw new Error('Invalid diagram');
  const title=lines(diagram.title,40),top=50+title.length*27;
  const incoming=new Map(diagram.nodes.map(n=>[n.id,diagram.edges.filter(e=>e.to===n.id).length]));
  const pending=diagram.nodes.filter(n=>incoming.get(n.id)===0),ordered:Diagram['nodes']=[];
  while(pending.length){const node=pending.shift()!;ordered.push(node);for(const edge of diagram.edges.filter(e=>e.from===node.id)){incoming.set(edge.to,incoming.get(edge.to)!-1);if(incoming.get(edge.to)===0)pending.push(diagram.nodes.find(n=>n.id===edge.to)!);}}
  const boxes=(ordered.length===diagram.nodes.length?ordered:diagram.nodes).map(node=>({...node,lines:lines(node.label,35),y:0,height:0}));
  let y=top;for(const box of boxes){box.y=y;box.height=Math.max(76,box.lines.length*27+30);y+=box.height+78;}
  const byId=new Map(boxes.map(b=>[b.id,b]));
  const text=(rows:string[],x:number,start:number,size=20)=>`<text x="${x}" y="${start}" text-anchor="middle" font-size="${size}" fill="#252e50">${rows.map((row,i)=>`<tspan x="${x}" dy="${i?27:0}">${escapeXml(row)}</tspan>`).join('')}</text>`;
  const edges=diagram.edges.map((edge,i)=>{
    const a=byId.get(edge.from)!,b=byId.get(edge.to)!;
    const adjacent=boxes.indexOf(b)===boxes.indexOf(a)+1;
    const lane=25+(i%3)*10;
    const path=adjacent?`M280 ${a.y+a.height} V${b.y-8}`:`M65 ${a.y+a.height/2} H${lane} V${b.y+b.height/2} H57`;
    const labelLines=lines(edge.label,25),labelY=adjacent?a.y+a.height+36:a.y+a.height+30;
    return `<path d="${path}" fill="none" stroke="#747bc8" stroke-width="2" marker-end="url(#arrow)"/>${edge.label?`<rect x="100" y="${labelY-19}" width="360" height="${labelLines.length*27}" fill="#fafbff"/>${text(labelLines,280,labelY,15)}`:''}`;
  }).join('');
  return `<svg xmlns="http://www.w3.org/2000/svg" width="560" height="${y}" viewBox="0 0 560 ${y}" role="img"><title>${escapeXml(diagram.title)}</title><rect width="100%" height="100%" rx="16" fill="#fafbff"/><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#747bc8"/></marker></defs><g font-family="Leelawadee UI,Tahoma,Arial,sans-serif">${text(title,280,36,21)}${edges}${boxes.map(box=>`<rect x="65" y="${box.y}" width="430" height="${box.height}" rx="12" fill="#eef0fc" stroke="#bfc5ec"/>${text(box.lines,280,box.y+(box.height-box.lines.length*27)/2+21)}`).join('')}</g></svg>`;
}

import {describe,it,expect} from 'vitest';
import {diagramSvg,validDiagram,requestsDiagram,type Diagram} from '../lib/diagram';
const diagram:Diagram={title:'ข้อเสนอกรอบแนวคิด',nodes:[{id:'a',label:'การใช้แชตบอต'},{id:'b',label:'ความพึงพอใจ'}],edges:[{from:'a',to:'b',label:'ความสัมพันธ์ที่ศึกษา'}]};
describe('Answer images',()=>{
  it('creates a standalone SVG from bounded structured content',()=>{
    expect(requestsDiagram('จากหัวข้อเดิม ทำเป็นภาพกรอบแนวคิดพร้อมคำอธิบาย')).toBe(true);
    expect(requestsDiagram('สรุปเป็นตาราง')).toBe(false);
    expect(validDiagram(diagram)).toBe(true);
    const svg=diagramSvg(diagram);expect(svg).toContain('<svg');expect(svg).toContain('ความพึงพอใจ');expect(svg).toContain('marker-end');
  });
  it('rejects missing nodes, duplicate IDs, invalid edges and unbounded output',()=>{
    expect(validDiagram({...diagram,nodes:[diagram.nodes[0]]})).toBe(false);
    expect(validDiagram({...diagram,nodes:[diagram.nodes[0],diagram.nodes[0]]})).toBe(false);
    expect(validDiagram({...diagram,edges:[{from:'a',to:'missing',label:''}]})).toBe(false);
    expect(validDiagram({...diagram,title:'x'.repeat(141)})).toBe(false);
  });
  it('escapes model-controlled strings instead of executing SVG or HTML',()=>{
    const svg=diagramSvg({...diagram,title:'<script>alert("x")</script>',nodes:[{id:'a',label:'<image href="https://example.com"/>'},diagram.nodes[1]]});
    expect(svg).not.toContain('<script>');expect(svg).not.toContain('<image');expect(svg).toContain('&lt;script&gt;');
  });
});

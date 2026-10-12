import { describe,it,expect } from 'vitest';
import { messageMarkdown } from '../lib/message-markdown';
import type { Citation } from '../lib/types';

const source:Citation={chunkId:'book.p0017.1.c000',filename:'หนังสือ.pdf',pdfPage:17,printedPage:'15',excerpt:'หลักฐาน'};
describe('Citation display for new and stored answers',()=>{
  it('links verified citations and hides unverified raw IDs from legacy messages',()=>{
    const bad='5a14947d49a5b128.p0021.1.c000';
    const text=messageMarkdown(`ปัญหาการวิจัย [${source.chunkId}] [${bad}] สมมติฐานการวิจัย`,[source]);
    expect(text).toContain('[1](#source-0)');expect(text).toContain('สมมติฐานการวิจัย');
    expect(text).not.toContain(bad);expect(text).not.toContain(source.chunkId);
    expect(messageMarkdown(`ข้อความ [${bad}]`,[])).toBe('ข้อความ ');
  });
  it('preserves Markdown tables and math while giving dialogue references readable labels',()=>{
    const text=messageMarkdown('| ตัวแปร | จำนวน |\n|---|---:|\n| กลุ่มตัวอย่าง | 150 |\n\\(n = 150\\) [t2:user]',[]);
    expect(text).toContain('| กลุ่มตัวอย่าง | 150 |');expect(text).toContain('$n = 150$');
    expect(text).not.toContain('[t2:user]');expect(text).toContain('ข้อมูลที่คุณระบุ');
  });
});

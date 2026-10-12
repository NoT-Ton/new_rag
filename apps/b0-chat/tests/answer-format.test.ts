import {describe,it,expect} from 'vitest';
import {requestsTable,hasMarkdownTable} from '../lib/answer-format';

describe('Requested table output',()=>{
  it('rejects the actual production failure containing only an introduction',()=>{
    const answer='ด้านล่างนี้คือการสรุปวิธีตรวจคุณภาพแบบสอบถามในบริบทการศึกษาความพึงพอใจของนักศึกษาที่ใช้แชตบอตในระดับอุดมศึกษา พร้อมคำอธิบายโดยอ้างอิงจากข้อมูลในหนังสือที่ให้มา:  ';
    expect(requestsTable('สรุปเป็นตาราง พร้อมอธิบายวิธีตรวจคุณภาพแบบสอบถาม')).toBe(true);
    expect(hasMarkdownTable(answer)).toBe(false);
  });
  it('requires a real rendered table rather than prose, fences or escaped newlines',()=>{
    const table='| วิธีตรวจ | รายละเอียด |\n|:---|---:|\n| ความตรง | ให้ผู้เชี่ยวชาญตรวจ |';
    expect(hasMarkdownTable(table)).toBe(true);
    expect(hasMarkdownTable('วิธีตรวจ | รายละเอียด\n--- | ---\nความตรง | ให้ผู้เชี่ยวชาญตรวจ')).toBe(true);
    expect(hasMarkdownTable('```markdown\n'+table+'\n```')).toBe(false);
    expect(hasMarkdownTable(table.replaceAll('\n','\\n'))).toBe(false);
    expect(hasMarkdownTable(table.split('\n').map(line=>'    '+line).join('\n'))).toBe(false);
    expect(hasMarkdownTable('| หัวข้อ | รายละเอียด | อ้างอิง |\n|---|---|---|\n| ปัญหา | ข้อเสนอ | หนังสือ |\n| สมมติฐาน | H₀\nH₁ | หนังสือ |')).toBe(false);
    expect(hasMarkdownTable('| วิธี | รายละเอียด |\n|---|---|')).toBe(false);
    expect(hasMarkdownTable('| วิธี | รายละเอียด |\n|---|---|\nคำอธิบายที่ไม่ใช่แถวตาราง')).toBe(false);
    expect(requestsTable('ไม่ต้องทำตาราง')).toBe(false);
  });
});

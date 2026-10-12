export function requestsTable(question:string) {
  return /ตาราง|\btable\b/i.test(question) && !/ไม่(?:ต้อง|เอา|ใช้|ทำ|แสดง).*ตาราง|\b(?:no|without)\s+(?:a\s+)?table\b/i.test(question);
}

// Check the format the UI actually renders: a GFM header, delimiter and data row,
// outside code fences. An introduction promising a table is not a table.
export function hasMarkdownTable(markdown:string) {
  let fence:{char:string;length:number}|undefined;
  const lines=markdown.split(/\r?\n/).map(line=>{
    const marker=line.match(/^\s{0,3}(`{3,}|~{3,})/);
    if(marker) {
      if(!fence)fence={char:marker[1][0],length:marker[1].length};
      else if(marker[1][0]===fence.char&&marker[1].length>=fence.length)fence=undefined;
      return '';
    }
    return fence||/^(?: {4}|\t)/.test(line)?'':line.trim().replace(/^(?:>\s*)+/, '');
  });
  const cells=(line:string)=>line.replace(/^\|/,'').replace(/(?<!\\)\|$/,'').split(/(?<!\\)\|/).map(cell=>cell.trim());
  for(let i=1;i<lines.length-1;i++) {
    const separator=cells(lines[i]);
    if(separator.length<2||!separator.every(cell=>/^:?-{3,}:?$/.test(cell)))continue;
    const header=cells(lines[i-1]),row=cells(lines[i+1]);
    if(header.length!==separator.length||!header.every(Boolean)||row.length!==header.length||!row.some(Boolean))continue;
    let complete=true;
    for(let j=i+2;j<lines.length&&lines[j].includes('|');j++)if(cells(lines[j]).length!==header.length)complete=false;
    if(complete)return true;
  }
  return false;
}

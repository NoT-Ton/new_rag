"use client";
import {useMemo,useState} from 'react';
import {diagramSvg,validDiagram,type Diagram} from '@/lib/diagram';

export function AnswerDiagram({diagram}:{diagram:Diagram}) {
  const [error,setError]=useState('');
  const src=useMemo(()=>validDiagram(diagram)?'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(diagramSvg(diagram)):'',[diagram]);
  if(!src)return null;
  const download=async()=>{
    try {
      setError('');const image=new Image();image.src=src;await image.decode();
      const canvas=document.createElement('canvas');canvas.width=image.naturalWidth*2;canvas.height=image.naturalHeight*2;
      const context=canvas.getContext('2d');if(!context)throw new Error();context.drawImage(image,0,0,canvas.width,canvas.height);
      const blob=await new Promise<Blob>((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(new Error()),'image/png'));
      const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='research-diagram.png';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }catch{setError('บันทึก PNG ไม่สำเร็จ กรุณาลองอีกครั้ง หรือดาวน์โหลด SVG');}
  };
  return <figure className="answer-diagram"><div className="diagram-scroll"><img src={src} alt={diagram.title}/></div><figcaption>{diagram.title}</figcaption><div className="diagram-actions"><button onClick={()=>void download()}>ดาวน์โหลด PNG</button><a href={src} download="research-diagram.svg">ดาวน์โหลด SVG</a></div>{error&&<p role="alert">{error}</p>}</figure>;
}

import type { Metadata } from "next";
import "./globals.css";
import "katex/dist/katex.min.css";
export const metadata:Metadata={title:'ผู้ช่วยงานวิจัย · B0 Chat',description:'สนทนาและค้นหลักฐานจากตำราระเบียบวิธีวิจัยภาษาไทย'};
export default function Layout({children}:{children:React.ReactNode}) {return <html lang="th"><body>{children}</body></html>;}

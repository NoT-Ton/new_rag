import { NextRequest } from "next/server";
import { z } from "zod";
import { body,browserToken,COOKIE,errorResponse,hashToken,json } from "@/lib/http";
import { dispatch } from "@/lib/store";
import { modelMode } from "@/lib/config";
export const runtime='nodejs';
export async function GET(request:NextRequest) {
  try {
    if(!request.cookies.has(COOKIE)) return json({studentCode:null,mode:modelMode()});
    return json({...await dispatch<{studentCode:string|null}>('session_get',{},hashToken(browserToken(request))),mode:modelMode()});
  } catch(e) {return errorResponse(e);}
}
export async function POST(request:NextRequest) {
  try {
    const input=await body(request,z.object({studentCode:z.string().trim().min(1).max(100)}).strict());
    const token=browserToken(request,true);
    const session=await dispatch<{studentCode:string}>('session_set',input,hashToken(token));
    const response=json({...session,mode:modelMode()});
    response.cookies.set(COOKIE,token,{httpOnly:true,sameSite:'strict',secure:new URL(request.url).protocol==='https:',path:'/',maxAge:180*86400});
    return response;
  } catch(e) {return errorResponse(e);}
}

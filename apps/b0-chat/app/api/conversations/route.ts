import { NextRequest } from "next/server";
import { z } from "zod";
import { body,browserToken,errorResponse,hashToken,json } from "@/lib/http";
import { dispatch } from "@/lib/store";
export const runtime='nodejs';
export async function GET(request:NextRequest) {
  try {return json(await dispatch('conversations',{},hashToken(browserToken(request))));} catch(e) {return errorResponse(e);}
}
export async function POST(request:NextRequest) {
  try {await body(request,z.object({}).strict());return json(await dispatch('conversation_create',{},hashToken(browserToken(request))),201);} catch(e) {return errorResponse(e);}
}

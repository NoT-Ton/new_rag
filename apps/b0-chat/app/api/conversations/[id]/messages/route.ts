import { NextRequest } from "next/server";
import { browserToken,errorResponse,hashToken,json,uuid } from "@/lib/http";
import { dispatch } from "@/lib/store";
export const runtime='nodejs';
export async function GET(request:NextRequest,context:{params:Promise<{id:string}>}) {
  try {const {id}=await context.params;return json(await dispatch('messages',{conversationId:uuid.parse(id)},hashToken(browserToken(request))));} catch(e) {return errorResponse(e);}
}

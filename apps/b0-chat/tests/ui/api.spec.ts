import { test,expect } from "@playwright/test";
import { randomUUID } from "node:crypto";
test('HTTP validation, secure browser cookie and owner-scoped endpoints',async({request,playwright})=>{
  expect((await request.get('/api/conversations')).status()).toBe(401);
  expect((await request.post('/api/session',{data:{studentCode:123}})).status()).toBe(400);
  expect((await request.post('/api/session',{data:{studentCode:'  '}})).status()).toBe(400);
  expect((await request.post('/api/session',{data:{studentCode:'x'},headers:{Origin:'https://foreign.example'}})).status()).toBe(403);
  const entered=await request.post('/api/session',{data:{studentCode:'00123-'+randomUUID()}});expect(entered.status()).toBe(200);expect(entered.headers()['set-cookie']).toContain('HttpOnly');expect(entered.headers()['set-cookie']).toContain('SameSite=strict');
  const c=await (await request.post('/api/conversations',{data:{}})).json();expect((await request.get('/api/conversations/bad-id/messages')).status()).toBe(400);
  expect((await request.post('/api/chat',{data:{conversationId:c.id,requestId:randomUUID(),message:'a'.repeat(4001)}})).status()).toBe(400);
  const other=await playwright.request.newContext({baseURL:'http://127.0.0.1:3100'});await other.post('/api/session',{data:{studentCode:'00123-'+randomUUID()}});expect((await other.get(`/api/conversations/${c.id}/messages`)).status()).toBe(404);expect((await other.post('/api/chat',{data:{conversationId:c.id,requestId:randomUUID(),message:'foreign'}})).status()).toBe(404);await other.dispose();
});

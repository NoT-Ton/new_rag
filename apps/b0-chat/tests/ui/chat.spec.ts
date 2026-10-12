import { test,expect } from "@playwright/test";
test('student entry, real persistence, citations, math, history and browser isolation',async({page,browser},testInfo)=>{
  const code='UI-'+Date.now()+'-'+testInfo.project.name;
  const errors:string[]=[];page.on('pageerror',e=>errors.push(e.message));
  await page.goto('/');await expect(page.getByRole('heading',{name:'ยินดีต้อนรับ'})).toBeVisible();
  await page.getByLabel('รหัสนักศึกษา',{exact:true}).fill(code);await page.getByRole('button',{name:'เริ่มสนทนา',exact:true}).click();
  await expect(page.getByRole('heading',{name:'วันนี้อยากเรียนรู้เรื่องอะไร?'})).toBeVisible();await page.screenshot({path:`test-results/${testInfo.project.name}-welcome.png`,fullPage:true});
  await page.getByRole('textbox',{name:'คำถาม',exact:true}).fill('อธิบายกลุ่มตัวอย่าง');await page.getByRole('button',{name:'ส่งคำถาม',exact:true}).click();
  await expect(page.getByRole('status')).toBeVisible();await expect(page.locator('.message.assistant')).toBeVisible({timeout:45000});
  await expect(page.locator('.message.assistant table')).toBeVisible();await expect(page.locator('.message.assistant .katex').first()).toBeVisible();
  await page.getByRole('button',{name:'ดูแหล่งอ้างอิง 1',exact:true}).first().click();await expect(page.getByRole('dialog')).toBeVisible();await expect(page.locator('.source-excerpt')).not.toBeEmpty();await page.screenshot({path:`test-results/${testInfo.project.name}-source.png`,fullPage:true});await page.getByRole('button',{name:'ปิดแหล่งอ้างอิง',exact:true}).click();
  await page.reload();await expect(page.locator('.message.assistant')).toBeVisible();await page.screenshot({path:`test-results/${testInfo.project.name}-chat.png`,fullPage:true});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBe(true);
  if(testInfo.project.name==='mobile')await page.getByRole('button',{name:'เปิดเมนู'}).click();
  await page.getByRole('button',{name:'เปลี่ยนรหัสนักศึกษา'}).click();await page.getByLabel('รหัสนักศึกษา',{exact:true}).fill(code+'-other');await page.getByRole('button',{name:'เริ่มสนทนา',exact:true}).click();await expect(page.locator('.message.assistant')).toHaveCount(0);
  const fresh=await browser.newContext();const other=await fresh.newPage();await other.goto('/');await other.getByLabel('รหัสนักศึกษา',{exact:true}).fill(code);await other.getByRole('button',{name:'เริ่มสนทนา',exact:true}).click();await expect(other.locator('.message.assistant')).toHaveCount(0);await fresh.close();
  expect(errors).toEqual([]);
});
test('visible failure and retry without duplicate turns',async({page})=>{
  await page.goto('/');await page.getByLabel('รหัสนักศึกษา',{exact:true}).fill('ERROR-'+crypto.randomUUID());await page.getByRole('button',{name:'เริ่มสนทนา',exact:true}).click();await expect(page.getByRole('textbox',{name:'คำถาม',exact:true})).toBeVisible();
  await page.getByRole('textbox',{name:'คำถาม',exact:true}).fill('ทดสอบข้อผิดพลาด');await page.getByRole('button',{name:'ส่งคำถาม',exact:true}).click();await expect(page.locator('.error-banner')).toContainText('ตัวอย่างข้อผิดพลาด');
  await page.getByRole('button',{name:'ลองใหม่',exact:true}).click();await expect(page.locator('.error-banner')).toContainText('ตัวอย่างข้อผิดพลาด');await expect(page.locator('.message.user')).toHaveCount(1);
});

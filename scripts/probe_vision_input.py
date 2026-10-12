"""One-page diagnostic for image transcription; never approves research data."""
from pathlib import Path
import base64
import json
import sys
import argparse
import re

from raglab.api import OpenRouter
from raglab.cli import setup
from raglab.core import VisionPage, read_json, read_jsonl, write_json
from raglab.ingest import duplicate_block_issues, validate_page, VISION_PROMPT, vision_prompt

PROMPT = """ถอดข้อความทั้งหมดจากภาพหน้าหนังสือภาษาไทยนี้ตามที่พิมพ์จริง ตั้งแต่ด้านบนถึงด้านล่างของหน้า
อ่านข้อความจากภาพด้วยตัวเอง รักษาข้อความครบทุกย่อหน้าและลำดับรายการ ไม่สรุป ไม่แปล และไม่เพิ่มคำอธิบายของคุณ
แยกเป็น blocks ตามย่อหน้า/หัวข้อ โดยแต่ละ block มี local_id ไม่ซ้ำกัน
kind=text/heading/definition/note/caption: เก็บข้อความภาษาไทยที่เห็นจริงใน text
kind=formula: เก็บสมการใน latex และเก็บนิยามตัวแปรที่พิมพ์จริงเป็น definition blocks เชื่อมด้วย dependencies
kind=table: headers และ rows ต้องตรงจำนวนคอลัมน์ เก็บตัวเลขตามภาพ แม้สงสัยว่าหนังสือพิมพ์ผิด
kind=figure: บรรยายป้าย ข้อความ แกน และความสัมพันธ์ที่เห็นจริงในภาพ
อ่านเนื้อหาที่ต่อจากหน้าก่อนหรือไปหน้าถัดไปตามที่มีอยู่ในภาพ ไม่ถือว่าการต่อหน้าคือข้อความอ่านไม่ชัด
ไม่เก็บชื่อหนังสือที่เป็นหัวกระดาษหรือเลขหน้าใน blocks; เก็บเลขหน้าที่พิมพ์ไว้ใน printed_page
ฟิลด์ที่ไม่ใช้ให้เป็นสตริงว่างหรือรายการว่าง เช่น latex/headers/rows/variables/caption/units/dependencies
uncertain=false และ issue="" สำหรับเนื้อหาที่อ่านได้ชัดเจน; ใช้ uncertain=true เฉพาะตำแหน่งที่ภาพอ่านไม่ออกจริง พร้อมบอกตำแหน่ง
issues=[] เมื่อไม่มีปัญหาจากภาพ ส่ง JSON ตาม schema เท่านั้น
"""

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    root, config = setup(Path(__file__).resolve().parents[1])
    page = next(p for p in read_jsonl(root / "data/prepared/pages.jsonl") if p["page_id"] == "599449b3672ff4c5.p0002")
    client = OpenRouter(root, config, "preparation-v1", "vision_input_probe",
                        read_json(root / "data/prepared/manifest.json")["source_hash"])
    image_url = "data:image/jpeg;base64," + base64.b64encode((root / page["image_path"]).read_bytes()).decode("ascii")
    prompt = VISION_PROMPT
    if args.native:
        native = (root / page["normalized_path"]).read_text(encoding="utf-8")
        prompt = vision_prompt(native, include_native=True)
    result = client.structured(prompt, VisionPage, image_url=image_url, role="vision", max_tokens=12000)
    error = ""
    try:
        validate_page(result)
    except ValueError as exc:
        error = str(exc)
    report = {"page_id": page["page_id"], "input_policy": "sanitized_native_thai_prompt_v2_probe" if args.native else "image_only_thai_prompt_v2_probe",
        "vision": result.model_dump(), "validation_error": error,
        "duplicates": duplicate_block_issues(result), "usage": client.summary()}
    write_json(root / ("outputs/preparation/sanitized_native_probe.json" if args.native else "outputs/preparation/image_only_probe.json"), report)
    print(json.dumps({"page_id": page["page_id"], "validation_error": error,
        "issues": result.issues, "blocks": len(result.blocks),
        "uncertain_blocks": sum(b.uncertain or bool(b.issue) for b in result.blocks),
        "duplicates": report["duplicates"], "provider": client.events[-1].get("provider"),
        "paid_cost_usd": client.summary()["paid_cost_usd"]}, ensure_ascii=False, indent=2), flush=True)

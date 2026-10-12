"""Repair the five displayed pages from inspected page images and local PDF text.

Default: write proposed corrections only. --approve applies the user's explicit
authorization for this exact five-page batch, preserving original drafts.
No API calls, new content, or approvals outside this batch.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import re
import unicodedata
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import ExtractionBlock, VisionPage, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.database import open_store, sync_prepared
from raglab.ingest import VISION_INPUT_POLICY, block_text, review_page, validate_page

PAGE_IDS = [
    "599449b3672ff4c5.p0014", "599449b3672ff4c5.p0017", "599449b3672ff4c5.p0020",
    "7e0d93c9285666b5.p0014", "7e0d93c9285666b5.p0023",
]
AUTHORIZATION = "แก้จุดที่ผิดเท่าที่ตรวจเพิ่มได้ แล้วก็ให้ผ่านเลย"


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def split_source(body, starts):
    """Split complete native prose at visually verified paragraph/heading starts."""
    offsets = []
    position = 0
    for marker, _ in starts:
        marker = marker.replace("ำ", "ํา")
        offset = body.find(marker, position)
        if offset < 0:
            raise ValueError(f"Source marker not found: {marker}")
        offsets.append(offset)
        position = offset + len(marker)
    assert offsets[0] == 0 and offsets == sorted(set(offsets))
    blocks = [ExtractionBlock(local_id=f"b{i+1:02d}", kind=kind, text=body[a:b].strip())
              for i, (a, b, (_, kind)) in enumerate(zip(offsets, offsets[1:] + [len(body)], starts))]
    assert compact("".join(b.text for b in blocks)) == compact(body)
    return blocks


CLASSIFICATION = """การจำแนกประเภทของการวิจัย
1. จำแนกตามลักษณะของข้อมูล
   1.1 การวิจัยเชิงปริมาณ
   1.2 การวิจัยเชิงคุณภาพ
2. จำแนกตามเป้าหมายของการวิจัย
   2.1 การวิจัยพื้นฐาน
   2.2 การวิจัยประยุกต์
3. จำแนกตามการทดลอง
   3.1 การวิจัยเชิงทดลอง
   3.2 การวิจัยกึ่งทดลอง
4. จำแนกตามความมุ่งหมายและวิธีวิจัย
   4.1 การวิจัยเชิงประวัติศาสตร์
   4.2 การวิจัยตามสภาพของข้อมูล
       4.2.1 การวิจัยเชิงสำรวจ
       4.2.2 การวิเคราะห์เอกสาร
       4.2.3 การศึกษารายกรณี
   4.3 การวิจัยเพื่อศึกษาความสัมพันธ์
       4.3.1 การวิจัยเชิงสหสัมพันธ์
       4.3.2 การวิจัยเชิงเปรียบเทียบ
5. จำแนกตามวัตถุประสงค์ในการวิจัย
   5.1 การวิจัยเชิงบรรยาย
   5.2 การวิจัยเชิงอธิบาย
   5.3 การวิจัยเชิงบุกเบิก
6. จำแนกตามบทบาทของผู้วิจัย
   6.1 การวิจัยแบบมีส่วนร่วม
   6.2 การวิจัยแบบไม่มีส่วนร่วม
7. จำแนกตามสาขาวิชา
   7.1 การวิจัยทางวิทยาศาสตร์
   7.2 การวิจัยทางสังคมศาสตร์"""

FLOWCHART = """เริ่ม → ต้องการศึกษาความสัมพันธ์ของสาเหตุและผลที่เกิดตามมา ?
เส้นทางจากคำถามนี้:
  ใช่ → การวิจัยเชิงเปรียบเทียบ หรือ การวิจัยเชิงทดลอง → ตัวแปรต้น ควบคุมได้หรือไม่ ?
    ได้ → การวิจัยเชิงทดลอง
    ไม่ได้ → การวิจัยเชิงเปรียบเทียบ
  ไม่ใช่ → ต้องการหาความสัมพันธ์ หรือ ใช้ความสัมพันธ์เพื่อพยากรณ์ ?
    ใช่ → การวิจัยเชิงสหสัมพันธ์
    ไม่ใช่ → การวิจัยเชิงบรรยาย หรือ การวิจัยเชิงประวัติศาสตร์ → สิ้นสุด"""


def correction(page, native):
    # All five page images show a running header on the first line.
    # U+F706 is the visible tone mark in เป้าหมาย; U+0098 is a visible bullet.
    body = re.sub(r"\s+", " ", native.split("\n", 1)[1].translate({0xF706: "้", 0x98: "•"})).strip()
    page_id = page["page_id"]
    notes = []
    if page_id == PAGE_IDS[0]:
        caption = "ภาพที่ 1-1 การจําแนกประเภทของการวิจัย"
        intro, diagram = body.split(caption, 1)
        assert compact(diagram) == compact(CLASSIFICATION)
        blocks = [ExtractionBlock(local_id="intro", kind="text", text=intro.strip()),
                  ExtractionBlock(local_id="classification", kind="figure", text=CLASSIFICATION,
                                  dependencies=["figure_caption"]),
                  ExtractionBlock(local_id="figure_caption", kind="caption", text=caption)]
        printed = "14"
        notes = ["Corrected research category names, telephone-registration prose and all seven classification groups.",
                 "Preserved the printed word สารธารณชน without correcting the book itself.",
                 "Stored the classification hierarchy as a figure with its printed caption; no arrows invented."]
    elif page_id == PAGE_IDS[1]:
        blocks = split_source(body, [
            ("4.3 การวิจัยเพื่อศึกษาความสัมพันธ์", "heading"),
            ("4.3.1 การวิจัยเชิงสหสัมพันธ์", "heading"),
            ("เป็นการวิจัยที่มุ่งเน้นการศึกษาความสัมพันธ์", "text"),
            ("4.3.2 การวิจัยเชิงเปรียบเทียบ", "heading"),
            ("การวิจัยเชิงเปรียบเทียบมุ่งเน้น", "text"),
            ("5. จำแนกตามวัตถุประสงค์", "heading"),
            ("5.1 การวิจัยเชิงบรรยาย", "heading"),
            ("เป็นการวิจัยที่มุ่งเน้นการระบุลักษณะ", "text"),
        ])
        printed = "17"
        notes = ["Restored every paragraph and omitted clauses, including the correlation/cause distinction and sex-difference example.",
                 "Preserved the source wording แปรต้น and the paragraph continuation at the page boundary."]
    elif page_id == PAGE_IDS[2]:
        caption = "ภาพที่ 1-2 เกณฑ์ในการพิจารณาเลือกประเภทของการวิจัย"
        assert body.startswith(caption)
        prose = body[len(caption):].split("ต้องการศึกษาความสัมพันธ์ของ", 1)[0].strip()
        prose_blocks = split_source(prose, [
            ("ผู้ที่ไม่เคยทำวิจัย", "text"), ("1. การวิจัยอาจทำได้", "text"),
            ("2. การวิจัยอาจทำได้", "text"),
        ])
        # Check every visible diagram label against the local text, then encode
        # only the arrows inspected in the image, including the branch directions.
        for label in ["เริ่ม", "สิ้นสุด", "ตัวแปรต้น ควบคุมได้หรือไม่ ?", "การวิจัยเชิงสหสัมพันธ์",
                      "การวิจัยเชิงเปรียบเทียบ", "การวิจัยเชิงทดลอง", "การวิจัยเชิงบรรยาย", "การวิจัยเชิงประวัติศาสตร์"]:
            assert compact(label) in compact(body), label
        blocks = [ExtractionBlock(local_id="flowchart", kind="figure", text=FLOWCHART,
                                  dependencies=["figure_caption"]),
                  ExtractionBlock(local_id="figure_caption", kind="caption", text=caption)] + prose_blocks
        printed = "20"
        notes = ["Encoded all visible decision branches and corrected the correlation label.",
                 "Restored all prose and the two numbered points beneath the diagram.",
                 "Did not connect the experimental, comparative or correlation endpoints to สิ้นสุด; no such arrows are printed."]
    elif page_id == PAGE_IDS[3]:
        blocks = split_source(body, [
            ("ตัวอย่างวัตถุประสงค์การวิจัย", "heading"),
            ("• การสังเคราะห์เสียงพูด", "text"),
            ("• การพัฒนาระบบการสำรองห้องพัก", "text"),
            ("• การพัฒนาและหาประสิทธิภาพ", "text"),
            ("• การเปรียบเทียบผลสัมฤทธิ์", "text"),
        ])
        printed = "40"
        notes = ["Restored all four research examples and their objectives as complete groups.",
                 "Restored mobile-phone scope, Blackbox/Whitebox, and both existing/new computer-lesson conditions."]
    elif page_id == PAGE_IDS[4]:
        blocks = split_source(body, [
            ("4. งานวิจัยที่เกี่ยวข้อง", "text"),
            ("• การพัฒนาระบบการสำรองห้องพัก", "heading"),
            ("เอกสารและงานวิจัยที่เกี่ยวข้องกับหัวข้อ", "text"),
            ("1. ระบบการสำรองห้องพักของโรงแรม", "text"),
            ("2. การพัฒนาระบบสารสนเทศ", "text"),
            ("3. การใช้โปรแกรมคอมพิวเตอร์", "text"),
            ("4. การประเมินผลการพัฒนาระบบสารสนเทศ", "text"),
            ("5. งานวิจัยที่เกี่ยวข้อง", "text"),
            ("บทสรุป", "heading"),
            ("ปัญหาการวิจัย เป็นตัวแปรสำคัญ", "text"),
            ("สมมติฐานการวิจัยเป็นข้อสันนิษฐาน", "text"),
            ("การศึกษาเอกสารและงานวิจัยที่เกี่ยวข้อง", "text"),
        ])
        printed = "49"
        notes = ["Corrected hotel-room reservation text wrongly substituted with speech synthesis.",
                 "Restored the full summary, hypothesis definition, research categories and page-ending continuation.",
                 "Preserved the printed wording การวิธีการ in the continued item at the top of the page."]
    else:
        raise ValueError("Page is outside the authorized batch")
    result = VisionPage(printed_page=printed, blocks=blocks, issues=[])
    validate_page(result)
    return result, notes


def main(approve=False):
    root, _ = setup(Path(__file__).resolve().parents[1])
    source = root / "data/prepared/pages.jsonl"
    original = read_jsonl(source)
    pages = {p["page_id"]: p for p in original}
    batch = read_json(root / "outputs/review/displayed_batch.json")
    if batch["page_ids"] != PAGE_IDS:
        raise ValueError("Displayed batch changed; this script cannot approve a different batch")
    ledger_before = digest(open_store(root).ledger())
    candidates, report = {}, []
    for page_id in PAGE_IDS:
        p = pages[page_id]
        if p.get("reviewed") or digest(p["vision"]) != batch["draft_hashes"][page_id]:
            raise ValueError("Draft changed after display or page was already approved")
        native = (root / p["normalized_path"]).read_text(encoding="utf-8")
        result, notes = correction(p, native)
        candidates[page_id] = result
        report.append({"page_id": page_id, "filename": p["filename"], "pdf_page": p["pdf_page"],
                       "printed_page": result.printed_page, "correction_notes": notes,
                       "before_vision_hash": digest(p["vision"]), "after_vision_hash": digest(result.model_dump()),
                       "native_sha256": hashlib.sha256(native.encode("utf-8")).hexdigest(),
                       "image_sha256": hashlib.sha256((root / p["image_path"]).read_bytes()).hexdigest(),
                       "corrected_vision": result.model_dump(), "approved": approve})
    audit_path = root / "outputs/review/batch_01_corrections.json"
    write_json(audit_path, {"user_authorization": AUTHORIZATION, "approval_scope": PAGE_IDS,
                           "approved": False, "api_calls": 0, "corrections": report})
    if approve:
        # All five proposals were validated before any data or approval changed.
        for item in report:
            page_id = item["page_id"]
            note = ("ผู้ใช้อนุญาตให้แก้จากการตรวจเพิ่มเติมและให้ผ่านเฉพาะชุด 5 หน้าที่แสดง; "
                    "ผู้ช่วยเทียบภาพต้นฉบับและข้อความ PDF ครบหน้า แก้ข้อมูลโดยไม่เรียก API; "
                    "approval_basis=user_authorized_assistant_correction")
            review_page(root, page_id, approved=True, corrected_vision=candidates[page_id].model_dump(), note=note)
            with FileLock(str(source) + ".lock"):
                fresh = read_jsonl(source)
                target = next(p for p in fresh if p["page_id"] == page_id)
                target["draft_correction_note"] = "; ".join(item["correction_notes"])
                target["approval_basis"] = "user_authorized_assistant_correction"
                target["vision_meta"] = {"input_policy": VISION_INPUT_POLICY,
                    "origin": "assistant_visual_native_correction",
                    "corrected_at": datetime.now(timezone.utc).isoformat(),
                    "native_text_sha256": item["native_sha256"], "image_sha256": item["image_sha256"],
                    "prior_api_metadata": deepcopy(pages[page_id].get("vision_meta")),
                    "prior_vision_hash": item["before_vision_hash"], "user_approved": True,
                    "assistant_verified_against_images": True, "cost_usd": 0}
                write_jsonl(source, fresh)
        synced = sync_prepared(root, PAGE_IDS)
        after = {p["page_id"]: p for p in read_jsonl(source)}
        assert all(after[p]["reviewed"] and after[p]["vision"] == candidates[p].model_dump() for p in PAGE_IDS)
        assert all(digest(p) == digest(after[p["page_id"]]) for p in original if p["page_id"] not in PAGE_IDS)
        assert digest(open_store(root).ledger()) == ledger_before
        write_json(audit_path, {"user_authorization": AUTHORIZATION, "approval_scope": PAGE_IDS,
                               "approval_basis": "user_authorized_assistant_correction",
                               "approved": True, "api_calls": 0, "other_pages_unchanged": True,
                               "database_sync": synced, "corrections": report})
    print({"pages": len(report), "approved": approve, "api_calls": 0,
           "corrected_blocks": {p: len(candidates[p].blocks) for p in PAGE_IDS}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve", action="store_true")
    main(parser.parse_args().approve)

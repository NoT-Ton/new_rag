"""Correct and accept only the five pages currently displayed in Notebook 01.

Uses inspected source images and local PDF text. No external model calls.
Default writes proposals; --approve records the user's batch authorization.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import re
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import ExtractionBlock, VisionPage, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.database import connect, open_store, sync_prepared
from raglab.ingest import VISION_INPUT_POLICY, review_page, validate_page
from repair_reviewed_batch import compact, split_source

PAGE_IDS = [f"c44385afad3ccc02.p{n:04d}" for n in (4, 6, 10, 12, 13)]
AUTHORIZATION = "ผ่านไปละกันไม่มีเวลาทำละ"

PROBABILITY_FIGURE = """Populations → Samples
ภาพประกอบ 4 วิธี: แต่ละกรอบประชากรมีลูกศรลงไปยังกรอบตัวอย่างของวิธีเดียวกัน
Simple Random Sampling
  Populations: ตัวอักษร A–Z กระจายในกรอบ
  ↓
  Samples: X Z / V U / D C
Stratified Random Sampling
  Populations: แบ่งกรอบเป็น 3 ชั้น
    ชั้นบน: A B C D E F — 25%
    ชั้นกลาง: G H I J K L M / N O P Q R S — 50%
    ชั้นล่าง: T U V W X Y — 25%
  ↓
  Samples: แบ่งกรอบเป็น 3 ชั้น
    ชั้นบน: A B — 25%
    ชั้นกลาง: H O I — 50%
    ชั้นล่าง: V X — 25%
Cluster Random Sampling
  Populations: กลุ่มในวงกลม 6 กลุ่ม มีข้อความ YES, JYR, HIY, ABU, OG, XZT
  ↓
  Samples: กลุ่มในวงกลม 2 กลุ่ม มีข้อความ OG, HIY
Systematic Random Sampling
  Populations: A B C D E F / G H I J K L / M N O P Q R / S T U V W X
    ตัวอักษรที่มีวงกลมล้อม: B, H, N, T
  ↓
  Samples: B H / N T"""

NONPROBABILITY_FIGURE = """Populations → Samples
ภาพประกอบ 4 วิธี: แต่ละกรอบประชากรมีลูกศรลงไปยังกรอบตัวอย่างของวิธีเดียวกัน
Quota Sampling
  Populations: แบ่งกรอบเป็น 3 ชั้น
    ชั้นบน: A B C D E F
    ชั้นกลาง: G H I J K L M / N O P Q R S
    ชั้นล่าง: T U V W X Y
  ↓
  Samples: แบ่งกรอบเป็น 3 ชั้น
    ชั้นบน: A B
    ชั้นกลาง: H O I
    ชั้นล่าง: V X
Volunteer Sampling
  Populations: ตัวอักษร A–Z กระจายในกรอบ
  ↓
  Samples: X Z / V U / D C
Purposive Sampling
  Populations: ตัวอักษร A–Z กระจายในกรอบ; วงกลมล้อม Q, A, O, D
  ↓
  Samples: Q A / D O
Accidental Sampling
  Populations: ตัวอักษร A–Z กระจายในกรอบ
    วงกลมใหญ่กลางกรอบครอบตัวอักษร W, I, N, U, T
  ↓
  Samples: W I N / U T"""


def correction(page, native):
    body = re.sub(r"\s+", " ", native.split("\n", 1)[1].translate(
        {0xF70D: "๋", 0xF703: "ึ", 0x98: "•"})).strip()
    page_id = page["page_id"]
    if page_id == PAGE_IDS[0]:
        blocks = split_source(body, [
            ("การสุ่มกลุ่มตัวอย่างโดยอาศัยความน่าจะเป็น", "heading"),
            ("การสุ่มตัวอย่างโดยอาศัยความน่าจะเป็น แบ่งออกเป็น", "text"),
            ("1. การสุ่มตัวอย่างแบบง่าย", "heading"),
            ("การสุ่มตัวอย่างแบบง่าย (Simple Random Sampling) เป็นการคัดเลือก", "text"),
            ("1.1 การจับฉลาก", "text"), ("1.2 การใช้ตารางเลขสุ่ม", "text"),
            ("1.2.1 กำหนดตัวเลขรหัส", "text"), ("1.2.2 กำหนดจุดเริ่มต้น", "text"),
            ("ตัวอย่างการใช้ตารางเลขสุ่มในการคัดเลือกกลุ่มตัวอย่าง", "text"),
        ])
        printed = "54"
        notes = ["Restored complete simple-random sampling prose, drawing conditions and random-number instructions.",
                 "Restored the complete printed example: 00–49, starting position 46, 0363/03, 0692/06 and rejected 9527/95.",
                 "Transcribed U+F70D from the image as the tone mark in ลูกเต๋า; retained the source page continuation."]
    elif page_id == PAGE_IDS[1]:
        caption = "ภาพที่ 3-1 การสุ่มตัวอย่างโดยอาศัยความน่าจะเป็น"
        before, after = body.split(caption, 1)
        after = after.split("Populations", 1)[0].strip()
        intro = split_source(before.strip(), [("2.2 การสุ่มตัวอย่างแบบแบ่งชั้นชนิดสัดส่วน", "text")])
        tail = split_source(after, [("ตัวอย่างการสุ่มตัวอย่างแบบแบ่งชั้น", "heading"),
            ("• การเปรียบเทียบผลสัมฤทธิ์", "text"), ("ประชากรและการคัดเลือกกลุ่มตัวอย่าง :", "heading")])
        for b in tail:
            b.local_id = "tail_" + b.local_id
        blocks = intro + [ExtractionBlock(local_id="sampling_figure", kind="figure", text=PROBABILITY_FIGURE,
            dependencies=["figure_caption"]), ExtractionBlock(local_id="figure_caption", kind="caption", text=caption)] + tail
        printed = "56"
        notes = ["Restored the full proportional-stratification paragraph: Linux training, 400/300/200 people, 4:3:2.",
                 "Transcribed U+F703 as ฝึก and the visible bullet as •; preserved all prose below the figure.",
                 "Encoded all four Figure 3-1 panels, arrows, populations/samples, circled groups and printed 25/50/25 percentages.",
                 "Did not reuse the scrambled PDF text order as the spatial figure description."]
    elif page_id == PAGE_IDS[2]:
        caption = "ภาพที่ 3-2 การสุ่มตัวอย่างโดยไม่อาศัยความน่าจะเป็น"
        before, after = body.split(caption, 1)
        intro = split_source(before.strip(), [("4. การสุ่มตัวอย่างแบบบังเอิญ", "heading"),
            ("การสุ่มตัวอย่างแบบบังเอิญ (Accidental Sampling) เป็นวิธีการ", "text")])
        tail = split_source(after.split("Populations", 1)[0].strip(), [
            ("ขนาดของกลุ่มตัวอย่าง", "heading"), ("ในกระบวนการวิจัย", "text")])
        for b in tail:
            b.local_id = "tail_" + b.local_id
        blocks = intro + [ExtractionBlock(local_id="sampling_figure", kind="figure", text=NONPROBABILITY_FIGURE,
            dependencies=["figure_caption"]), ExtractionBlock(local_id="figure_caption", kind="caption", text=caption)] + tail
        printed = "60"
        notes = ["Restored the complete accidental-sampling and sample-size paragraphs, including สำรวจประชามติ.",
                 "Encoded the four Figure 3-2 panels, arrows, sample letters and selection circles.",
                 "Did not invent percentages for quota sampling or use PDF extraction order as spatial order."]
    elif page_id == PAGE_IDS[3]:
        prose = body.split("()( )", 1)[0].strip()
        prose_blocks = split_source(prose, [
            ("ตัวอย่างเช่น ประชากร", "text"), ("จำนวนกลุ่มตัวอย่างที่คำนวณได้", "text"),
            ("1.2 สูตรของ Krejcie and Morgan", "heading"), ("เมื่อ", "definition"),
            ("1.3 สูตรของ Cochan", "heading"), ("เมื่อ", "definition"),
            ("นอกจากสูตรคำนวณขนาดของกลุ่มตัวอย่าง", "text"),
            ("2. การใช้ตารางสำเร็จรูป", "heading"), ("2.1 ตารางสำเร็จรูปของ Taro Yamane", "text"),
        ])
        # The image confirms a superscript in the definition as well as the equation.
        prose_blocks[5].text = prose_blocks[5].text.replace("Z 2 =", "Z² =")
        assert "Z² =" in prose_blocks[5].text
        formulas = {
            0: ExtractionBlock(local_id="yamane_example_formula", kind="formula", text="ตัวอย่างการใช้สูตรของ Taro Yamane",
                latex=r"n=\frac{235}{1+235\times .05^2}=\frac{235}{1.5875}=148.03", dependencies=["b01", "b02"]),
            2: ExtractionBlock(local_id="krejcie_morgan_formula", kind="formula", text="สูตรของ Krejcie and Morgan ตามที่พิมพ์ในหน้า 62",
                latex=r"N=\left(\frac{Z}{e}\right)^2(p)(1-p)", dependencies=["b03", "b04"]),
            4: ExtractionBlock(local_id="cochan_formula", kind="formula", text="สูตรของ Cochan ตามที่พิมพ์ในหน้า 62",
                latex=r"n=\frac{Z^2pq}{e^2}", dependencies=["b05", "b06"]),
        }
        blocks = []
        for i, b in enumerate(prose_blocks):
            blocks.append(b)
            if i in formulas:
                blocks.append(formulas[i])
        printed = "62"
        notes = ["Reconstructed all three displayed equations as formula blocks with complete linked variable definitions.",
                 "Read the denominator exponent in the Cochan formula from the image as e squared.",
                 "Preserved printed source anomalies: Cochan spelling, Z=2.58 at 95%, and p defined as จำนวนประชากร; did not silently revise the textbook.",
                 "Retained all remaining prose, 148.03/149/150 example and Olejnik/Roscoe references."]
    elif page_id == PAGE_IDS[4]:
        rows = [line.split() for line in native.splitlines() if re.match(r"^\s*(?:[\d,]+|∞)\s+(?:[\d,*]+)\s", line)]
        assert len(rows) == 21 and all(len(row) == 7 for row in rows)
        assert rows[-2] == ["100,000", "9,091", "2,439", "1,099", "621", "398", "100"]
        assert [r[5] for r in rows[-6:]] == ["390", "392", "394", "397", "398", "400"]
        caption = "ตารางที่ 3-2 ตารางหาขนาดของกลุ่มตัวอย่างของ Taro Yamane"
        assert compact(caption) in compact(native)
        blocks = [ExtractionBlock(local_id="yamane_sample_size_table", kind="table",
            text="จำนวนตัวอย่าง (n) ที่ระดับความคลาดเคลื่อน (e)",
            headers=["จำนวนประชากร (N)"] + [f"จำนวนตัวอย่าง (n) / e +/- {n}%" for n in (1,2,3,4,5,10)],
            rows=rows, dependencies=["table_caption"]),
            ExtractionBlock(local_id="table_caption", kind="caption", text=caption)]
        printed = "63"
        notes = ["Transcribed all 21 table rows and seven columns, retaining stars, infinity and multilevel header meaning.",
                 "Corrected the 5% sample counts for N=15,000/20,000/25,000/50,000/100,000 to 390/392/394/397/398.",
                 "Corrected N=100,000 at 3% to 1,099; verified values against image and native text.",
                 "Removed duplicated text serialization of table values; did not infer an absent footnote explaining *."]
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
        raise ValueError("Displayed batch changed; cannot approve a different batch")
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
    audit_path = root / "outputs/review/batch_02_corrections.json"
    write_json(audit_path, {"user_authorization": AUTHORIZATION, "prior_correction_authorization":
        "แก้จุดที่ผิดเท่าที่ตรวจเพิ่มได้ แล้วก็ให้ผ่านเลย", "approval_scope": PAGE_IDS,
        "approved": False, "api_calls": 0, "corrections": report})
    if not approve:
        print({"pages": len(report), "approved": False, "api_calls": 0})
        return
    for item in report:
        page_id = item["page_id"]
        review_page(root, page_id, approved=True, corrected_vision=candidates[page_id].model_dump(),
            note="ผู้ใช้ให้ผ่านเฉพาะชุด 5 หน้าที่แสดงและอนุญาตให้ผู้ช่วยแก้จากการตรวจเพิ่มเติม; "
                 "ผู้ช่วยเทียบภาพต้นฉบับและข้อความ PDF แก้โดยไม่เรียก API; "
                 "approval_basis=user_authorized_assistant_correction")
        with FileLock(str(source) + ".lock"):
            fresh = read_jsonl(source)
            target = next(p for p in fresh if p["page_id"] == page_id)
            target["draft_correction_note"] = "; ".join(item["correction_notes"])
            target["approval_basis"] = "user_authorized_assistant_correction"
            target["vision_meta"] = {"input_policy": VISION_INPUT_POLICY,
                "origin": "assistant_visual_native_correction", "corrected_at": datetime.now(timezone.utc).isoformat(),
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
    with connect() as db:
        stored = dict(db.execute("SELECT page_id,payload FROM raglab.prepared_pages WHERE page_id=ANY(%s)", (PAGE_IDS,)).fetchall())
    assert all(stored[p] == after[p] for p in PAGE_IDS)
    verification = {"verified_at": datetime.now(timezone.utc).isoformat(), "approved_page_ids": PAGE_IDS,
        "postgres_payloads_match": True, "other_289_pages_unchanged": True,
        "native_text_and_images_unchanged": all(
            hashlib.sha256((root / after[r["page_id"]]["normalized_path"]).read_text(encoding="utf-8").encode("utf-8")).hexdigest() == r["native_sha256"]
            and hashlib.sha256((root / after[r["page_id"]]["image_path"]).read_bytes()).hexdigest() == r["image_sha256"] for r in report),
        "api_ledger_unchanged": True, "api_calls": 0,
        "approved_pages_total": sum(bool(p.get("reviewed")) for p in after.values()),
        "formula_blocks": 3, "formula_definitions_linked": True, "table_rows": 21, "table_columns": 7}
    assert verification["native_text_and_images_unchanged"]
    write_json(root / "outputs/review/batch_02_verification.json", verification)
    write_json(audit_path, {"user_authorization": AUTHORIZATION, "approval_scope": PAGE_IDS,
        "approval_basis": "user_authorized_assistant_correction", "approved": True, "api_calls": 0,
        "other_pages_unchanged": True, "database_sync": synced, "corrections": report})
    print(verification)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve", action="store_true")
    main(parser.parse_args().approve)

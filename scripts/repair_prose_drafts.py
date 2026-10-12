"""Two visually checked prose drafts after truncated API output.

Use complete local PDF text with only page-specific glyph substitutions verified
against page.jpg. Preserve the prior draft and leave human approval pending.
This script makes no API calls and is deliberately limited to these two pages.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import re
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import ExtractionBlock, VisionPage, read_jsonl, write_jsonl, write_json
from raglab.database import sync_prepared
from raglab.ingest import VISION_INPUT_POLICY, review_page, validate_page


SPECS = {
    "599449b3672ff4c5.p0002": {
        "printed_page": "2", "glyphs": {0xF701: "ิ"},
        "starts": [
            ("ดำเนินไปตามกฎเกณฑ์", "text"),
            ("ความหมายของสถิติ", "heading"),
            ("สถิติ (Statistic)", "text"),
            ("วิจัย (Research)", "heading"),
            ("พจนานุกรมฉบับราชบัณฑิตยสถาน", "text"),
            ("ดร.เจตนา", "text"),
            ("นายแพทย์จรัส", "text"),
            ("รศ.ดร.ปาริชาต", "text"),
        ],
    },
    "599449b3672ff4c5.p0018": {
        "printed_page": "18", "glyphs": {0xF706: "้"},
        "starts": [
            ("เชิงบรรยายมักเก็บรวบรวม", "text"),
            ("5.2 การวิจัยเชิงอธิบาย", "heading"),
            ("เป็นการวิจัยที่มุ่งเน้นการค้นหาสาเหตุต่าง", "text"),
            ("5.3 การวิจัยเชิงบุกเบิก", "heading"),
            ("เป็นการวิจัยที่มุ่งเน้นการศึกษาเชิงลึก", "text"),
            ("6. จำแนกตามบทบาท", "heading"),
            ("6.1 การวิจัยแบบมีส่วนร่วม", "heading"),
            ("เป็นการวิจัยที่ผู้วิจัยได้เข้าไปมีส่วนร่วม", "text"),
            ("6.2 การวิจัยแบบไม่มีส่วนร่วม", "heading"),
            ("เป็นการวิจัยที่ผู้วิจัยไม่ได้เข้ามีส่วนร่วม", "text"),
            ("7. จำแนกตามลักษณะวิชา", "heading"),
            ("7.1 การวิจัยทางวิทยาศาสตร์", "heading"),
            ("เป็นการวิจัย ที่มุ่งเน้นเกี่ยวกับการศึกษา", "text"),
            ("7.2 การวิจัยทางสังคมศาสตร์", "heading"),
            ("เป็นการวิจัยที่มุ่งเน้นเกี่ยวกับการศึกษาสภาพแวดล้อม", "text"),
        ],
    },
    "67c26679709c8b65.p0002": {
        "printed_page": "78", "glyphs": {},
        "starts": [
            ("ประเภทของการวิจัยเชิงบรรยาย", "heading"),
            ("การวิจัยเชิงบรรยาย แบ่งตามลักษณะ", "text"),
            ("การวิจัยเชิงสำรวจ (Survey Research) การวิจัยเชิงสำรวจ", "heading"),
            ("การวิจัยเชิงสำรวจ (Survey Research หรือ Exploratory Studies) เป็นการวิจัย", "text"),
            ("การวิจัยเชิงสำรวจ (Survey Research) จำแนก", "text"),
            ("1. การสำรวจองค์กร (Organization Survey) การสำรวจองค์กร", "heading"),
            ("การสำรวจองค์กร (Organization Survey) เป็นการวิจัย", "text"),
        ],
    },
    "cd4fb43fed1f8e34.p0005": {
        "printed_page": "109", "glyphs": {0xF703: "ึ"},
        "starts": [
            ("2. การสัมภาษณ์อย่างไม่มีแบบแผน", "text"),
            ("2.1 การสัมภาษณ์แบบไม่จำกัดคำตอบ", "text"),
            ("2.2 การสัมภาษณ์แบบมีจุดสนใจ", "text"),
            ("2.3 การสัมภาษณ์เชิงลึก", "text"),
            ("ขั้นตอนการสัมภาษณ์ มีดังนี้", "heading"),
            ("1. สร้างแบบสัมภาษณ์ไว้ล่วงหน้า", "text"),
            ("2. ออกแบบวิธีการบันทึกข้อมูล", "text"),
            ("3. ดำเนินการสัมภาษณ์", "text"),
            ("3.1 สร้างคู่มือคำแนะนำ", "text"),
            ("3.2 ฝึกอบรมผู้สัมภาษณ์", "text"),
            ("3.3 ซ้อมการสัมภาษณ์", "text"),
            ("การใช้แบบสอบถาม (Questionnaire)", "heading"),
            ("แบบสอบถาม (Questionnaire) เป็นชุด", "text"),
        ],
    },
    "5a14947d49a5b128.p0004": {
        "printed_page": "220", "glyphs": {0xF702: "ี", 0x98: "•"},
        "starts": [
            ("หัวข้อ เช่น ประชากร", "text"),
            ("1. เนื้อหาสาระ (Content)", "text"),
            ("2. กรอบพื้นที่ (Area)", "text"),
            ("3. ช่วงเวลา (Time)", "text"),
            ("ตัวอย่างการเขียนขอบเขตของการวิจัย", "heading"),
            ("• การวิจัยครั้งนี้เป็นการวิจัย", "text"),
        ],
    },
}


def compact(text):
    return re.sub(r"\s+", "", text)


def repaired_prose(native, spec):
    # First line is the running header, verified in both page images.
    body = native.split("\n", 1)[1].translate(spec["glyphs"])
    body = re.sub(r"\s+", " ", body).strip()
    # PDF uses decomposed sara-am. Match either representation without changing
    # the source transcription itself.
    def locate(marker):
        marker = marker.replace("ำ", "ํา")
        assert body.count(marker) == 1, marker
        return body.index(marker)
    offsets = [locate(marker) for marker, _ in spec["starts"]]
    assert offsets == sorted(offsets) and offsets[0] == 0
    blocks = [ExtractionBlock(local_id=f"b{i+1:02d}", kind=kind,
                             text=body[a:b].strip())
              for i, (a, b, (_, kind)) in enumerate(zip(
                  offsets, offsets[1:] + [len(body)], spec["starts"]))]
    assert compact("".join(b.text for b in blocks)) == compact(body)
    result = VisionPage(printed_page=spec["printed_page"], blocks=blocks,
        issues=["Assistant corrected the complete prose from local PDF text and visually checked glyphs after API truncation; human confirmation pending."])
    validate_page(result)
    return result


def main(page_ids=None):
    root, _ = setup(Path(__file__).resolve().parents[1])
    path = root / "data/prepared/pages.jsonl"
    changes = []
    selected = {k:v for k,v in SPECS.items() if page_ids is None or k in page_ids}
    if page_ids and set(selected) != set(page_ids):
        raise ValueError("Unknown page")
    for page_id, spec in selected.items():
        page = next(p for p in read_jsonl(path) if p["page_id"] == page_id)
        if page.get("reviewed"):
            raise ValueError("Do not alter a human-reviewed page")
        native = (root / page["normalized_path"]).read_text(encoding="utf-8")
        result = repaired_prose(native, spec)
        note = "Local source-preserving prose correction; visually verified page-specific legacy glyph; no API call; human approval pending."
        review_page(root, page_id, approved=False, corrected_vision=result.model_dump(), note=note)
        with FileLock(str(path) + ".lock"):
            pages = read_jsonl(path)
            current = next(p for p in pages if p["page_id"] == page_id)
            current.update(validation_error="", draft_correction_note=note)
            current["vision_meta"] = {
                "input_policy": VISION_INPUT_POLICY, "origin": "assistant_visual_native_correction",
                "native_text_sha256": hashlib.sha256(native.encode("utf-8")).hexdigest(),
                "image_sha256": hashlib.sha256((root / page["image_path"]).read_bytes()).hexdigest(),
                "corrected_at": datetime.now(timezone.utc).isoformat(),
                "prior_api_metadata": page.get("vision_meta"),
                "cost_usd": 0, "human_reviewed": False,
            }
            write_jsonl(path, pages)
        changes.append({"page_id": page_id, "blocks": len(result.blocks),
                        "all_source_characters_preserved": True, "human_reviewed": False})
    sync_prepared(root, list(selected))
    write_json(root / "outputs/preparation" / ("prose_repairs_" + "_".join(k for k in selected) + ".json"), changes)
    print(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+")
    main(parser.parse_args().pages)

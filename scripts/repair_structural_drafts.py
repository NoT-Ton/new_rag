"""Page-specific corrections checked against original images; no API calls.

Keep all drafts unapproved. Positional table headings added for serialization
are identified explicitly, and values printed inconsistently remain unchanged.
"""
from copy import deepcopy
import argparse
from datetime import datetime, timezone
import hashlib
import re
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import ExtractionBlock, VisionPage, digest, read_jsonl, write_json, write_jsonl
from raglab.database import sync_prepared
from raglab.ingest import VISION_INPUT_POLICY, review_page, validate_page


PAGE_IDS = ["1664d88f6c3001ca.p0003", "1664d88f6c3001ca.p0032",
            "7e0d93c9285666b5.p0017", "c44385afad3ccc02.p0005", "c44385afad3ccc02.p0001",
            "cd4fb43fed1f8e34.p0014", "cd4fb43fed1f8e34.p0017", "cd4fb43fed1f8e34.p0024", "6c83478dab12b317.p0017"]


def main(page_ids=None):
    root, _ = setup(Path(__file__).resolve().parents[1])
    path = root / "data/prepared/pages.jsonl"
    results = []
    selected = page_ids or PAGE_IDS
    if set(selected) - set(PAGE_IDS):
        raise ValueError("Unknown page")
    for page_id in selected:
        page = next(p for p in read_jsonl(path) if p["page_id"] == page_id)
        if page.get("reviewed"):
            raise ValueError("Do not change approved evidence")
        vision = deepcopy(page.get("vision") or {"printed_page": None, "blocks": [], "issues": []})
        blocks = {b["local_id"]:b for b in vision["blocks"]}
        native = (root / page["normalized_path"]).read_text(encoding="utf-8")
        if page_id == "6c83478dab12b317.p0017":
            blocks["block_1"].update(kind="figure", caption="ภาพที่ 8-4 ขั้นตอนของ ADDIE Model",
                text="ภาพมีกรอบ A : Analysis อยู่ด้านบน, I : Implementation ด้านซ้าย, E : Evaluation ตรงกลาง, D : Design ด้านขวา และ D : Development ด้านล่าง ลูกศรเส้นทึบจาก A : Analysis ไป D : Design, จาก D : Design ไป D : Development, จาก D : Development ไป I : Implementation และจาก I : Implementation ไป E : Evaluation ลูกศรเส้นประจาก I : Implementation ไป A : Analysis และจาก E : Evaluation ไป A : Analysis, D : Design, D : Development และ I : Implementation")
            blocks["block_8"].update(kind="figure", headers=[], rows=[],
                text="ภาพแสดงกล่องเรียงเหลื่อมลงไปทางขวา ด้านบนมี Assess Needs and Analyze Content และ Set Objectives อยู่ติดกัน ระดับถัดลงมาคือ Construct Prototype (Design), ถัดลงมาคือ Utilize Prototype (Research) และด้านล่างคือ Install and Maintenance System ไม่มีลูกศรในภาพนี้",
                dependencies=["block_2","block_3","block_4","block_5","block_6","block_7"])
        elif page_id == "cd4fb43fed1f8e34.p0014":
            blocks["4"].update(headers=["วัตถุประสงค์/เนื้อหา", "แบบทดสอบหรือแบบสอบถาม", "ระดับของการพิจารณา / +1", "ระดับของการพิจารณา / 0", "ระดับของการพิจารณา / -1"],
                rows=[["1.","1.1","","",""],["1.","1.2","","",""],["1.","1.3","","",""],["2.","2.1","","",""],["2.","2.2","","",""]])
            blocks["5"].update(headers=["วัตถุประสงค์", "แบบทดสอบ"] + [f"คะแนนความคิดเห็นของผู้เชี่ยวชาญ / คนที่ {i}" for i in range(1,6)] + ["รวม", "ค่า IOC", "สรุปผล"],
                rows=[["1","1.1","+1","+1","+1","0","+1","4",".80","ใช้ได้"],
                      ["1","1.2","0","+1","+1","0","+1","3",".60","ใช้ได้"],
                      ["1","1.3","+1","+1","-1","+1","+1","3",".60","ใช้ได้"],
                      ["2","2.1","0","-1","-1","-1","+1","-2","-.40","ใช้ไม่ได้"],
                      ["2","2.2","+1","-1","0","+1","-1","0","0","ใช้ไม่ได้"]])
        elif page_id == "cd4fb43fed1f8e34.p0017":
            blocks["table_1"].update(text="", headers=["", "ก่อนเรียน", "หลังเรียน"],
                rows=[["สอบไม่ผ่าน","16","5"],["สอบผ่าน","3","14"]])
        elif page_id == "cd4fb43fed1f8e34.p0024":
            blocks["3"].update(rows=[line.split() for line in """1 7 6 8 9 5 6 4 6 7 8 66 4356
2 7 5 7 6 6 4 7 6 5 3 56 3136
3 4 8 6 3 2 7 4 2 8 6 50 2500
4 3 6 3 7 4 9 6 3 6 5 52 2704
5 6 5 4 5 6 3 5 2 7 4 47 2209
6 8 4 2 4 5 5 4 1 5 6 44 1936
7 2 3 5 3 3 4 3 6 4 3 36 1296
8 3 2 4 5 1 7 7 5 3 5 42 1764
9 2 4 6 4 2 6 6 4 2 4 40 1600
10 4 6 3 3 1 3 3 3 4 3 33 1089
11 1 1 2 2 2 4 2 4 3 1 22 484
12 5 2 1 2 5 2 2 2 1 2 24 576""".splitlines()] + [
                ["ΣX","52","52","51","53","42","60","53","44","55","50","ΣX = 512","23650"],
                ["ΣX²","282","272","269","283","186","346","269","196","303","250","","ΣX²"],
                ["Sᵢ²","4.72","3.89","4.35","4.08","3.25","3.83","2.91","2.86","4.24","3.47","",""]])
            blocks["1"]["text"] = re.sub(r"\s+", " ", native.split("\n",1)[1].split("ตัวอย่างที่ 5-5",1)[0]).strip()
            blocks["2"]["text"] = "ตัวอย่างที่ 5-5\nแบบทดสอบแบบอัตนัยจำนวน 10 ข้อ เมื่อนำไปทดลองใช้กับกลุ่มตัวอย่างจำนวน 12 คน ปรากฏผลดังตารางข้างล่าง จงหาความเชื่อมั่นของแบบทดสอบโดยวิธีการหาสัมประสิทธิ์แอลฟา"
            blocks["5"]["dependencies"] = ["3"]
            blocks["7"].update(text="", latex=r"\sigma_t^2=\frac{N\sum X^2-(\sum X)^2}{N^2}", dependencies=["3", "6"])
        elif page_id == "1664d88f6c3001ca.p0003":
            b = blocks["4"]
            b.update(kind="text", headers=[], rows=[],
                text="มาตราการวัดอัตราส่วน มีคะแนนเท่ากับ 15 32 38 17\nแปลงเป็นมาตราการวัดเรียงลำดับได้ว่า 1 3 4 2")
        elif page_id == "1664d88f6c3001ca.p0032":
            b = blocks["2"]
            b.update(headers=["วิชาชีพทางคอมพิวเตอร์", "Student / Female", "Student / Male", "Mean", "SD"],
                rows=[["1. Operating System","110","113","3.78","1.961"],
                      ["2. Data Structure and Algorithm","104","102","4.55","1.118"],
                      ["3. System Analysis and Design","212","220","3.45","1.238"],
                      ["4. Database Management","185","153","5.68","2.025"],
                      ["5. Computer Programming","154","222","4.50","1.986"],
                      ["6. Computer Architecture","180","255","4.44","2.128"],
                      ["7. Data Networking","150","289","5.10","1.899"]])
            blocks["9"].update(headers=["", "กลุ่มทดลอง (E) / Pretest", "กลุ่มทดลอง (E) / Exercise", "กลุ่มทดลอง (E) / Posttest",
                "กลุ่มควบคุม (C) / Pretest", "กลุ่มควบคุม (C) / Exercise", "กลุ่มควบคุม (C) / Posttest"],
                rows=[["Mean","78.5","82","82","78.5","82","82"],
                      ["SD","1.286",".978",".978","1.286",".978",".978"]])
        elif page_id == "7e0d93c9285666b5.p0017":
            # Full native prose matches the image; symbols are transcribed below.
            text = re.sub(r"\s+", " ", native.split("\n",1)[1]).strip()
            def between(a,b):
                return text.split(a,1)[1].split(b,1)[0].strip()
            blocks["2"]["text"] = "2. " + between("2. ", "ตัวอย่างการกําหนดสมมติฐาน")
            blocks["3"]["text"] = "รายงานทางคอมพิวเตอร์" + between("รายงานทางคอมพิวเตอร์", "H 0 :")
            blocks["7"]["text"] = "ผู้เรียนกลุ่มหนึ่ง" + between("ผู้เรียนกลุ่มหนึ่ง", "H 0 : µ1")
            blocks["6"].update(kind="definition", text="เมื่อ μ = ค่าเฉลี่ยของคะแนนวิชาโครงสร้างข้อมูลและอัลกอริทึม")
            blocks["10"].update(kind="definition", variables=[],
                text="เมื่อ μ₁ = ค่าเฉลี่ยของผลสัมฤทธิ์ทางการเรียนโดยใช้บทเรียนคอมพิวเตอร์\nและ μ₂ = ค่าเฉลี่ยของผลสัมฤทธิ์ทางการเรียนโดยใช้วิธีการสอนปกติในชั้นเรียน")
            for key in ("4","5","8","9"):
                blocks[key]["variables"] = []  # remove explanations absent from the printed page
                blocks[key]["dependencies"] = ["6","3"] if key in ("4","5") else ["10","7"]
            blocks["12"]["text"] = "สมมติฐานการวิจัยมีความสําคัญ" + between("สมมติฐานการวิจัยมีความสําคัญ", "1. สมมติฐานการวิจัยที่ดี")
            blocks["13"]["text"] = "1. สมมติฐานการวิจัยที่ดี" + between("1. สมมติฐานการวิจัยที่ดี", "1.1 สอดคล้อง")
            vision["blocks"].insert(2, ExtractionBlock(local_id="example_heading", kind="heading", text="ตัวอย่างการกำหนดสมมติฐาน").model_dump())
        elif page_id == "c44385afad3ccc02.p0005":
            table = blocks["3"]
            table.update(text="Table of Random Numbers", headers=[f"ตำแหน่งคอลัมน์ {i}" for i in range(1,9)],
                rows=[line.split() for line in """3941 1132 2271 6394 2438 1713 9548 5896
8915 2155 3784 4481 2688 1355 5590 6505
3962 6179 1507 3429 1272 7027 6268 8060
5449 4219 6262 2850 3516 6536 8036 8426
1342 2102 0902 5347 6769 3745 4938 0033
3594 1295 7766 0363 4732 6404 7003 4242
8876 7784 6445 0692 8029 5724 3604 6483
6445 0933 0887 9527 2189 8361 5930 4306
2167 3139 0986 2788 1920 5657 2932 5317
4581 7409 1191 1600 7184 6254 1835 4708
1849 3920 9947 3851 5875 6967 0823 0488
2408 6779 0796 7244 1625 8894 6075 8806
5688 4251 0268 2522 5905 8829 2734 0393
4518 6006 0008 9625 5584 1192 7824 7179""".splitlines()])
            body = re.sub(r"\s+", " ", native.split("\n",1)[1]).strip()
            blocks["1"]["text"] = body.split("1.3 ",1)[0].strip()
            blocks["2"]["text"] = "1.3 " + body.split("1.3 ",1)[1].split("ตารางที่ 3-1",1)[0].strip()
            # Preserve the repeated heading once, then the complete paragraph.
            blocks["4"]["text"] = "2. การสุ่มตัวอย่าง" + body.split("2. การสุ่มตัวอย่าง",1)[1].split("2.1 ",1)[0].strip()
            blocks["5"]["text"] = "2.1 " + body.split("2.1 ",1)[1].split("Table of Random Numbers",1)[0].strip()
            vision["issues"].append("Positional column headings were added for rectangular serialization; the original random-number grid has no printed column headings. Only 14 visible rows are included; native PDF text also contains a clipped invisible extra row.")
        elif page_id == "c44385afad3ccc02.p0001":
            body = native.split("\n3 \n",1)[0].translate({0xF702:"ี"})
            text = re.sub(r"\s+", " ", body).strip()
            text = text.removeprefix("บทนํา").strip()
            first, second = text.split("ตัวอย่างเช่น",1)
            vision = VisionPage(printed_page=None, blocks=[
                ExtractionBlock(local_id="b01", kind="heading", text="3 ประชากรและการคัดเลือกกลุ่มตัวอย่าง\nPopulations and Sampling"),
                ExtractionBlock(local_id="b02", kind="heading", text="บทนำ"),
                ExtractionBlock(local_id="b03", kind="text", text=first.strip()),
                ExtractionBlock(local_id="b04", kind="text", text="ตัวอย่างเช่น" + second),
            ]).model_dump()
        vision["issues"] = [issue for issue in vision["issues"] if not issue.startswith("Structural validation failed:")]
        vision["issues"].append("Assistant corrected this draft against the original image; human confirmation pending. No additional API call.")
        result = VisionPage.model_validate(vision)
        validate_page(result)
        note = "Page-specific structural/prose correction checked against the original image; human approval pending."
        review_page(root, page_id, approved=False, corrected_vision=result.model_dump(), note=note)
        with FileLock(str(path) + ".lock"):
            pages = read_jsonl(path)
            current = next(p for p in pages if p["page_id"] == page_id)
            current.update(draft_correction_note=note,
                vision_meta={"input_policy": VISION_INPUT_POLICY, "origin": "assistant_visual_correction",
                    "native_text_sha256": hashlib.sha256(native.encode("utf-8")).hexdigest(),
                    "image_sha256": hashlib.sha256((root / page["image_path"]).read_bytes()).hexdigest(),
                    "prior_api_metadata": page.get("vision_meta"), "cost_usd": 0,
                    "corrected_at": datetime.now(timezone.utc).isoformat(), "human_reviewed": False})
            write_jsonl(path, pages)
        results.append({"page_id": page_id, "draft_sha256": digest(result.model_dump()), "human_reviewed": False})
    sync_prepared(root, selected)
    write_json(root / "outputs/preparation" / ("structural_repairs_" + digest(selected)[:12] + ".json"), results)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+")
    main(parser.parse_args().pages)

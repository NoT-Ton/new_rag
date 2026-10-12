"""Visually transcribed drafts for selected truncated math pages; no API calls.

The original image is authoritative, including an arithmetic typo on printed
page 261. These corrected drafts remain unapproved and keep source history.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import re
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import ExtractionBlock as B, VisionPage, digest, read_jsonl, write_json, write_jsonl
from raglab.database import sync_prepared
from raglab.ingest import VISION_INPUT_POLICY, review_page, validate_page


def drafts(root):
    weighted = r"\bar{X}_T=\frac{N_1\bar{X}_1+N_2\bar{X}_2+N_3\bar{X}_3+\cdots+N_k\bar{X}_k}{N_1+N_2+N_3+\cdots+N_k}"
    result = {
        "1664d88f6c3001ca.p0010": VisionPage(printed_page="256", blocks=[
            B(local_id="b01", kind="table", text="", headers=["X", "f", "fX"],
              rows=[[str(x), str(f), str(f*x)] for x,f in [(10,2),(12,2),(14,3),(15,4),(17,1),(18,2),(19,3),(20,4),(22,2),(24,1),(25,1)]]
                   + [["", "Σf = 25", "ΣfX = 389"]]),
            B(local_id="b02", kind="text", text="แทนค่าในสูตร"),
            B(local_id="b03", kind="formula", text="", latex=r"\bar{X}=\frac{\sum X}{N}", dependencies=["b01"]),
            B(local_id="b04", kind="formula", text="", latex=r"\bar{X}=\frac{389}{25}=15.56", dependencies=["b01", "b03"]),
            B(local_id="b05", kind="text", text="ถ้ามีจำนวนข้อมูลทั้งหมด k ชุด แต่ละชุดมีจำนวนข้อมูลเป็น N₁, N₂, N₃…. Nₖ และมีค่าเฉลี่ยเป็น X̄₁, X̄₂, X̄₃,… X̄ₖ ตามลำดับ ค่าเฉลี่ยของทุกจำนวนจะมีค่าดังนี้"),
            B(local_id="b06", kind="formula", text="", latex=weighted, dependencies=["b05"]),
            B(local_id="b07", kind="heading", text="ตัวอย่างที่ 10-4"),
            B(local_id="b08", kind="text", text="ในการสอบวิชาโครงสร้างข้อมูลของนักศึกษาจำนวน 3 ห้อง แต่ละห้องมีจำนวน 30, 35 และ 40 คน ปรากฏว่าได้ค่าเฉลี่ยของแต่ละห้องเท่ากับ 65.5, 72 และ 71.5 ตามลำดับ ถ้าต้องการหาค่าเฉลี่ยรวมทั้งหมด สามารถหาได้จาก"),
            B(local_id="b09", kind="formula", text="", latex=weighted, dependencies=["b08", "b05"]),
            B(local_id="b10", kind="formula", text="", latex=r"\bar{X}_T=\frac{(30\times65.5)+(35\times72)+(40\times71.5)}{30+35+40}", dependencies=["b08", "b09"]),
            B(local_id="b11", kind="formula", text="", latex=r"\bar{X}_T=\frac{7345}{105}=69.952", dependencies=["b10"]),
            B(local_id="b12", kind="text", text="ดังนั้น ค่าเฉลี่ยของนักศึกษาทั้งหมดในการสอบมีค่าเท่ากับ 69.952"),
        ], issues=["Assistant visually transcribed this page after API truncation; human confirmation pending. The weighted-mean formula occurs twice in the original image."]),
        "1664d88f6c3001ca.p0015": VisionPage(printed_page="261", blocks=[
            B(local_id="b01", kind="table", text="", headers=["อันตรภาคชั้น", "ความถี่", "ความถี่สะสม"], rows=[
                ["45 – 49","6","40"],["40 – 44","2","34"],["35 – 39","4","32"],
                ["30 – 34","3","28"],["25 – 29","3","25"],["20 – 24","4","22"],
                ["15 – 19","3","18"],["10 – 14","5","15"],["5 – 9","6","10"],["0 - 4","4","4"],["","40",""]]),
            B(local_id="b02", kind="heading", text="ขั้นตอนการหาค่ามัธยฐาน มีดังนี้"),
            B(local_id="b03", kind="text", text="1. ขั้นแรก หาความถี่สะสมของคะแนนที่แจกแจงความถี่"),
            B(local_id="b04", kind="text", text="2. ขั้นที่สอง หาตำแหน่งมัธยฐาน โดยใช้สูตร N/2 ในที่นี้จะได้เท่ากับ 40/2 = 20"),
            B(local_id="b05", kind="text", text="3. ขั้นที่สาม พิจารณาในช่องความถี่สะสมที่ชั้นที่ 20 จะพบว่าอยู่ในชั้น 20 - 24 ซึ่งมีขอบเขตที่แท้จริงเป็น 19.5 - 24.5"),
            B(local_id="b06", kind="text", text="4. ขั้นที่สี่ ภายในชั้นที่มีหมายเลขที่ 20 อยู่นั้นมีความถี่สะสมเป็น 22 ซึ่งต้องทราบค่าตรงความถี่ที่ 20 ซึ่งเกิดมาจาก 4+6+5+3+2 = 20 จะพบว่ามีค่าอยู่ระหว่าง 19.5 - 24.5 เป็นค่าที่มีจำนวน 19 หมายเลขอยู่ตั้งแต่ค่านี้ลงไป และมีอยู่ 2 หมายเลขที่อยู่เหนือค่านี้ สัดส่วนของช่วงคะแนนที่ได้ก็คือ 2/3 แล้วคูณด้วยความกว้างของอันตรภาคชั้น ซึ่งเท่ากับ (2/3) x 5 = 3.33 เมื่อบวกกับค่าที่ได้เพิ่มเข้าไปกับขีดจำกัดล่างแท้จริง จะได้ค่ามัธยฐานเท่ากับ 19.5 + 4.76 = 22.83 เพื่อให้ง่ายต่อการเข้าใจ จึงมีสูตรดังนี้"),
            B(local_id="b07", kind="formula", text="", latex=r"Mdn=L+\left[\frac{N/2-F}{f_m}\right]I", dependencies=["b08"]),
            B(local_id="b08", kind="definition", text="เมื่อ\nL = ขีดจำกัดล่างที่แท้จริง\nF = ความถี่สะสมของชั้นที่ต่ำกว่าชั้นที่มัธยฐานอยู่\nf_m = ความถี่ที่ชั้นมัธยฐานอยู่\nN = จำนวนข้อมูลทั้งหมด\nI = ความกว้างของอันตรภาคชั้น"),
        ], issues=["Assistant visually transcribed this page after API truncation; human confirmation pending.",
                   "Original printed page contains inconsistent arithmetic (19.5 + 4.76 = 22.83) and prose ratios/frequency counts; values are preserved as printed, not silently corrected."]),
    }
    def body(page_id):
        native = (root / "data/prepared/pages" / page_id / "normalized.txt").read_text(encoding="utf-8")
        return re.sub(r"\s+", " ", native.split("\n", 1)[1]).strip()
    def separate(text, starts):
        positions = []
        for index, marker in enumerate(starts):
            marker = marker.replace("ำ", "ํา")
            if index == 0:
                assert text.startswith(marker)
                positions.append(0)
            else:
                assert text.count(marker) == 1, marker
                positions.append(text.index(marker))
        assert positions == sorted(positions) and positions[0] == 0
        return [text[a:b].strip() for a,b in zip(positions, positions[1:] + [len(text)])]

    page_id = "140739e95d1afa6e.p0007"
    text = body(page_id).replace("\uf701", "ิ")
    source_parts = separate(text, ["การแจกแจงแบบ t (t-Distribution)",
        "การแจกแจงแบบ t (t-Distribution) หรือ", "ในการแจกแจงแบบปกตินั้น",
        "ลักษณะของการแจกแจงแบบ t มีดังนี้", "1. เป็นรูประฆัง", "2. มีค่าเฉลี่ย", "3. ลักษณะความลาดชัน", "4. ที่มาของการแจกแจง"])
    # Source PDF places equation glyphs out of order at the end. For this last
    # section only, use visual transcription instead of the broken native text.
    result[page_id] = VisionPage(printed_page="285", blocks=[
        *[B(local_id=f"b{i+1:02d}", kind="heading" if i in (0,3) else "text", text=part)
          for i,part in enumerate(source_parts[:-1])],
        B(local_id="b08", kind="text", text="4. ที่มาของการแจกแจงแบบ t เกิดจากการสุ่มกลุ่มตัวอย่างจำนวน n จากประชากรที่มีการแจกแจงปกติที่มีค่าเฉลี่ย μ และค่าความแปรปรวน σ² เมื่อสุ่มหลาย ๆ ครั้งและหาค่าเฉลี่ย จะได้ค่าเฉลี่ยหลายค่า หลังจากนั้นหาส่วนเบี่ยงเบนมาตรฐานของค่าเฉลี่ยดังกล่าวและเขียนแทนด้วย X̄ และเมื่อจะหาค่า Z ของ S X̄ แต่ละตัว จะใช้สูตรดังนี้"),
        B(local_id="b09", kind="formula", text="", latex=r"z=\frac{\bar{X}-\mu}{\sigma\bar{X}}", dependencies=["b08", "b10"]),
        B(local_id="b10", kind="text", text="ค่า z จะมีการแจกแจงปกติ โดยมีค่าเฉลี่ยเป็น 0 และส่วนเบี่ยงเบนมาตรฐานเป็น 1 ในทางปฏิบัติจะไม่ทราบค่าของ σ X̄ จึงใช้ค่าของ S X̄ แทน เมื่อนำไปแทนค่า จะได้อัตราส่วน t ดังนี้"),
    ], issues=["Assistant corrected this draft against the page image after API truncation; human confirmation pending.",
               "Printed mathematical notation in the last paragraph/denominator is preserved as it appears; verify notation and the continuation on the next page before approval."])

    page_id = "140739e95d1afa6e.p0015"
    parts = separate(body(page_id), ["ในการแจกแจงแบบ z", "ประเภทของการทดสอบสมมติฐานทางการวิจัย",
        "การทดสอบสมมติฐานทางการวิจัย จําแนก", "1. การทดสอบสมมติฐานแบบหางเดียว",
        "2. การทดสอบสมมติฐานแบบสองหาง", "การทดสอบสมมติฐานแบบหางเดียวกับแบบสองหาง",
        "การทดสอบสมมติฐานแบบหางเดียว (One-Tailed Test) การทดสอบ",
        "จากตัวอย่าง พบว่ามีเพียงประเด็นเดียว"])
    heading, example = parts[6].split("การทดสอบสมมติฐานแบบหางเดียว (One-Tailed Test)",2)[1:]
    assert not heading.strip()
    intro = example.split("\x98 H",1)[0].strip()
    # The native prose above and below the symbol list is kept complete; formula
    # and definition lines in that list are transcribed from the image.
    result[page_id] = VisionPage(printed_page="293", blocks=[
        *[B(local_id=f"b{i+1:02d}", kind="heading" if i == 1 else "text", text=p) for i,p in enumerate(parts[:6])],
        B(local_id="b07", kind="heading", text="การทดสอบสมมติฐานแบบหางเดียว (One-Tailed Test)"),
        B(local_id="b08", kind="text", text="การทดสอบสมมติฐานแบบหางเดียว (One-Tailed Test) " + intro),
        B(local_id="b09", kind="formula", text="สมมติฐานเป็นกลาง", latex=r"H_0:\mu_1=\mu_2", dependencies=["b11", "b08"]),
        B(local_id="b10", kind="formula", text="สมมติฐานตรงข้ามแบบมีทิศทาง", latex=r"H_1:\mu_1>\mu_2\quad\text{หรือ}\quad H_1:\mu_1<\mu_2", dependencies=["b11", "b08"]),
        B(local_id="b11", kind="definition", text="เมื่อ\nμ₁ = ค่าเฉลี่ยผลคะแนนของผู้เรียนที่เรียนด้วยสื่ออิเล็กทรอนิกส์แบบ A\nμ₂ = ค่าเฉลี่ยผลคะแนนของผู้เรียนที่เรียนด้วยสื่ออิเล็กทรอนิกส์แบบ B"),
        B(local_id="b12", kind="text", text=parts[7]),
    ], issues=["Assistant corrected this draft against the page image after API truncation; human confirmation pending.",
               "The original prints 'Negative Two-Tailed' inside the paragraph on a left one-tailed test. This wording is preserved; check source inconsistency during human review."])
    return result


def main(page_ids=None):
    root, _ = setup(Path(__file__).resolve().parents[1])
    path = root / "data/prepared/pages.jsonl"
    changes = []
    selected = {k:v for k,v in drafts(root).items() if page_ids is None or k in page_ids}
    if page_ids and set(page_ids) != set(selected):
        raise ValueError("Unknown page requested")
    for page_id, result in selected.items():
        validate_page(result)
        current = next(p for p in read_jsonl(path) if p["page_id"] == page_id)
        if current.get("reviewed"):
            raise ValueError("Do not alter human-reviewed source")
        note = "Assistant visual transcription after API truncation; original numbers preserved; human confirmation pending; no additional API call."
        review_page(root, page_id, approved=False, corrected_vision=result.model_dump(), note=note)
        with FileLock(str(path) + ".lock"):
            pages = read_jsonl(path)
            page = next(p for p in pages if p["page_id"] == page_id)
            page.update(validation_error="", draft_correction_note=note,
                vision_meta={"input_policy": VISION_INPUT_POLICY, "origin": "assistant_visual_transcription",
                    "image_sha256": hashlib.sha256((root / page["image_path"]).read_bytes()).hexdigest(),
                    "native_text_sha256": hashlib.sha256((root / page["normalized_path"]).read_bytes()).hexdigest(),
                    "corrected_at": datetime.now(timezone.utc).isoformat(), "cost_usd": 0,
                    "prior_api_metadata": current.get("vision_meta"), "human_reviewed": False})
            write_jsonl(path, pages)
        write_json(root / "data/prepared/pages" / page_id / "manual_draft.json", result.model_dump())
        changes.append({"page_id": page_id, "draft_sha256": digest(result.model_dump()),
                        "blocks": len(result.blocks), "human_reviewed": False})
    sync_prepared(root, list(selected))
    write_json(root / "outputs/preparation" / ("math_repairs_" + digest(list(selected))[:12] + ".json"), changes)
    print(changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+")
    main(parser.parse_args().pages)

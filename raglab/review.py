"""Notebook review views. Rendering saved evidence makes no API requests."""
from __future__ import annotations

import html
import re
from pathlib import Path

from .core import read_jsonl


def definition_lines(block):
    names = [v.split("=", 1)[0].strip() for v in block.get("variables", [])]
    names = [name for name in names if name]
    if block["kind"] != "definition" or not names:
        return [block.get("text", "")]
    pattern = r"(?<![A-Za-z0-9_])(?=(?:" + "|".join(re.escape(name) for name in names) + r")\s*=)"
    return [line.strip() for line in re.split(pattern, block.get("text", "")) if line.strip()]


def display_page(root: Path, page_id: str, *, width=650, show_native=False):
    from IPython.display import Image, Markdown, display
    import pandas as pd

    page = next(p for p in read_jsonl(root / "data/prepared/pages.jsonl") if p["page_id"] == page_id)
    vision = page.get("vision")
    printed = (vision or {}).get("printed_page") or "ไม่ระบุ"
    display(Markdown(f"### {html.escape(page['filename'])} — PDF {page['pdf_page']} / หนังสือ {html.escape(str(printed))}\n"
                     f"page_id: `{page_id}` · ตรวจแล้ว: **{page['reviewed']}**"))
    display(Image(filename=str(root / page["image_path"]), width=width))
    if show_native:
        native = (root / page["normalized_path"]).read_text(encoding="utf-8")
        print(f"ข้อความที่สกัดจาก PDF ครบทั้งหน้า: {len(native):,} อักขระ\n{native}")
    if not vision:
        print("ยังไม่มี OCR draft ของหน้านี้")
        return
    parts = ["#### ข้อมูลที่อ่านได้ — ครบทุก block"]
    issues = list(vision.get("issues", []))
    if page.get("validation_error"):
        issues.append(page["validation_error"])
    if issues:
        parts += ["**ประเด็นที่ต้องตรวจ:**", "\n".join("- " + html.escape(issue) for issue in issues)]
    for block in vision["blocks"]:
        parts.append(f"**{html.escape(block['local_id'])} ({block['kind']})**")
        if block["kind"] == "figure" and "\n" in block.get("text", ""):
            # Keep inspected hierarchy and branch indentation visible in Notebook.
            parts.append('<pre style="white-space:pre-wrap">' + html.escape(block["text"]) + '</pre>')
        else:
            parts.extend(html.escape(line) for line in definition_lines(block) if line)
        if block["kind"] == "formula":
            parts.append("$$" + block["latex"] + "$$")
        if block["kind"] == "table":
            if block["headers"] and all(len(row) == len(block["headers"]) for row in block["rows"]):
                table = pd.DataFrame(block["rows"], columns=block["headers"])
            else:
                parts.append("**ต้องแก้โครงสร้างตาราง:** จำนวนช่องในแถวกับหัวตารางไม่ตรงกัน แสดงข้อมูลดิบครบทุกช่องเพื่อเทียบภาพ")
                parts.append("หัวตารางที่อ่านได้: " + html.escape(" | ".join(block["headers"])))
                table = pd.DataFrame(block["rows"])
            parts.append(table.to_html(index=False, escape=True))
        if block.get("caption"):
            parts.append(html.escape(block["caption"]))
        if block.get("units"):
            parts.append("หน่วย: " + html.escape(block["units"]))
        if block.get("dependencies"):
            parts.append("บริบทที่เชื่อมไว้: " + ", ".join(f"`{html.escape(dep)}`" for dep in block["dependencies"]))
        if block.get("uncertain") or block.get("issue"):
            parts.append("**ต้องตรวจ:** " + html.escape(block.get("issue") or "อ่านไม่ชัด"))
    # One output per page avoids Jupyter's 'Show more outputs' hiding definitions.
    display(Markdown("\n\n".join(parts)))


def flagged_review_pages(root: Path):
    """Unapproved pages with saved warnings; warnings are not OCR accuracy scores."""
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    flagged = [p for p in pages if not p.get("reviewed", False) and (
        p.get("validation_error") or (p.get("vision") or {}).get("issues") or
        any(b.get("uncertain") or b.get("issue") for b in (p.get("vision") or {}).get("blocks", [])))]
    def order(page):
        match = re.match(r"\d+", page["filename"])
        return (int(match[0]) if match else 999, page["filename"], page["pdf_page"])
    return sorted(flagged, key=order)


def saved_native_coverage(page):
    """Read the saved omission heuristic, without treating it as confidence."""
    for issue in (page.get("vision") or {}).get("issues", []):
        match = re.search(r"Native-text coverage warning: ([\d.]+)%", issue)
        if match:
            return float(match[1])
    return None

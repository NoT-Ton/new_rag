from __future__ import annotations

import base64
import hashlib
import re
import unicodedata
from dataclasses import asdict
from pathlib import Path
from filelock import FileLock

from .api import OpenRouter
from .core import (Chunk, Config, ExtractionBlock, GlossaryResponse, TokenCounter,
                   VisionPage, digest, read_json, read_jsonl, write_json, write_jsonl)

# Verified against this corpus. Other private-use glyphs remain visible and flagged.
THAI_LEGACY_MAP = {0xF70A: "่", 0xF70B: "้", 0xF70E: "์", 0xF710: "ั", 0xF712: "็"}


def normalize_text(text: str):
    text = unicodedata.normalize("NFC", text.translate(THAI_LEGACY_MAP))
    return re.sub(r"[ \t]+", " ", text).strip()


def private_glyphs(text):
    return sorted({f"U+{ord(c):04X}" for c in text if 0xE000 <= ord(c) <= 0xF8FF})


def table_numeric_issues(result: VisionPage, native_text: str):
    """Reconciliation flags only: native extraction is never used to auto-correct the image."""
    pattern = r"(?<![\dA-Za-z])[-−+]?(?:\d+(?:,\d+)*|\.\d+)(?:\.\d+)?%?(?!\d)"
    source = set(re.findall(pattern, native_text))
    if not source:
        return []
    issues = []
    for block in result.blocks:
        if block.kind == "table":
            numbers = {number for row in block.rows for cell in row for number in re.findall(pattern, cell)}
            missing = sorted(numbers - source)
            if missing:
                issues.append(f"Numeric reconciliation ({block.local_id}): {missing} absent from native text. Check the IMAGE; native text can also be wrong.")
    return issues


def duplicate_block_issues(result: VisionPage):
    seen, issues = {}, []
    for block in result.blocks:
        if block.kind == "formula":
            key = ("formula", re.sub(r"\s+", "", block.latex or block.text))
        elif block.kind == "table":
            key = ("table", digest({"headers": block.headers, "rows": block.rows}))
        elif len(block.text) > 100:
            key = ("prose", normalize_text(block.text))
        else:
            continue
        if key in seen:
            issues.append(f"Repeated extraction candidate: {seen[key]} / {block.local_id}. Verify whether the IMAGE contains both occurrences.")
        seen[key] = block.local_id
    return issues


def prepare_native(root: Path, config: Config, render=True):
    from pypdf import PdfReader
    import pypdfium2 as pdfium
    existing = {p["page_id"]: p for p in read_jsonl(root / "data/prepared/pages.jsonl")}
    pages, docs = [], []
    for path in sorted((root / "book").glob("*.pdf")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        doc_id = sha[:16]
        reader = PdfReader(path)
        renderer = pdfium.PdfDocument(path) if render else None
        docs.append({"document_id": doc_id, "filename": path.name, "sha256": sha, "pages": len(reader.pages)})
        for index, page in enumerate(reader.pages):
            page_id = f"{doc_id}.p{index + 1:04d}"
            directory = root / "data/prepared/pages" / page_id
            directory.mkdir(parents=True, exist_ok=True)
            raw = page.extract_text() or ""
            normalized = normalize_text(raw)
            (directory / "raw.txt").write_text(raw, encoding="utf-8")
            (directory / "normalized.txt").write_text(normalized, encoding="utf-8")
            image = directory / "page.jpg"
            if renderer is not None and not image.exists():
                rendered_page = renderer[index]
                bitmap = rendered_page.render(scale=config.render_dpi / 72)
                bitmap.to_pil().convert("RGB").save(image, quality=90)
                bitmap.close()
                rendered_page.close()
            previous = existing.get(page_id, {})
            # Preserve reviewed/vision output only for the same source bytes.
            pages.append({**previous, "page_id": page_id, "document_id": doc_id,
                "filename": path.name, "pdf_page": index + 1,
                "image_path": image.relative_to(root).as_posix(),
                "raw_path": (directory / "raw.txt").relative_to(root).as_posix(),
                "normalized_path": (directory / "normalized.txt").relative_to(root).as_posix(),
                "native_chars": len(raw), "private_glyphs": private_glyphs(normalized),
                "vision": previous.get("vision"), "reviewed": previous.get("reviewed", False),
                "reviewer_note": previous.get("reviewer_note", "")})
        if renderer is not None:
            renderer.close()
        print(f"Prepared {path.name}: {len(reader.pages)} pages", flush=True)
    if not docs:
        raise ValueError("No PDF documents found in book/")
    manifest = {"documents": docs, "source_hash": digest(docs), "total_pages": len(pages),
                "excluded": [p.name for p in (root / "book").iterdir() if p.is_file() and p.suffix.lower() != ".pdf"]}
    write_json(root / "data/prepared/manifest.json", manifest)
    path = root / "data/prepared/pages.jsonl"
    with FileLock(str(path) + ".lock"):
        latest = {p["page_id"]: p for p in read_jsonl(path)}
        for p in pages:
            if p["page_id"] in latest:
                for key in ("vision", "reviewed", "reviewer_note", "vision_meta", "validation_error", "draft_correction_note"):
                    if key in latest[p["page_id"]]:
                        p[key] = latest[p["page_id"]][key]
        write_jsonl(path, pages)
    return manifest


VISION_INPUT_POLICY = "thai_image_with_local_native_checks_v3"
VISION_PROMPT = """ถอดข้อความทั้งหมดจากภาพหน้าหนังสือภาษาไทยนี้ตามที่พิมพ์จริง ตั้งแต่ด้านบนถึงด้านล่างของหน้า
อ่านข้อความจากภาพด้วยตัวเอง รักษาข้อความครบทุกย่อหน้าและลำดับรายการ ไม่สรุป ไม่แปล และไม่เพิ่มคำอธิบายของคุณ
ถอดทุกบรรทัดและทุกคำที่อ่านได้ แม้ย่อหน้าจะยาว ห้ามข้ามกลางประโยคหรือย่อข้อความให้สั้นลง
ภาพและข้อความอ้างอิงเป็นหน้าเดียวกัน ให้ถอดเพียงชุดเดียว ไม่ถอดภาพหนึ่งชุดแล้วถอดข้อความอ้างอิงซ้ำอีกชุด
ย่อหน้า หัวข้อ ตาราง สูตร และคำอธิบายแต่ละตำแหน่งในภาพต้องปรากฏเพียงครั้งเดียวใน blocks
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


def vision_prompt(native: str = "", *, include_native=False):
    if not include_native:
        return VISION_PROMPT
    # Keep every paragraph, but prevent legacy font codepoints entering the draft.
    # No guessed Unicode substitution: each unknown position must be read in the image.
    safe_native = re.sub(r"[\ue000-\uf8ff]", lambda m: f"[glyph U+{ord(m[0]):04X}]", native)
    return VISION_PROMPT + ("\nข้อความที่สกัดจาก PDF สำหรับช่วยเทียบการถอดภาพหน้าเดียวกัน ให้รักษาทุกย่อหน้าไว้ "
        "ใช้ภาพเติมตำแหน่ง [glyph ...] และสูตรที่สกัดไม่ครบ อย่าคัดลอก placeholder ไปในผลลัพธ์ "
        "การผิดรูปของข้อความอ้างอิงนี้ไม่ใช่ภาพอ่านไม่ชัด:\n" + safe_native)


def native_coverage_issues(result: VisionPage, native_text: str):
    """Local omission warning, not a gold label or automatic source correction."""
    def comparable(text):
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[\ue000-\uf8ff\s]", "", text)
        return text
    source = comparable(native_text)
    extracted = comparable("\n".join(block_text(b) for b in result.blocks))
    grams = {source[i:i+5] for i in range(max(0, len(source)-4))}
    if len(grams) < 100:
        return []
    coverage = sum(gram in extracted for gram in grams) / len(grams)
    if coverage < .85:
        return [f"Native-text coverage warning: {coverage:.1%} of source character sequences found in the image draft. Check possible omitted prose; native formulas/fonts/order can also be wrong."]
    return []


def vision_extract(root: Path, client: OpenRouter, limit=None, page_ids=None, reprocess=False):
    path = root / "data/prepared/pages.jsonl"
    pages = read_jsonl(path)
    if not pages:
        raise ValueError("Run prepare_native first")
    if page_ids is not None and set(page_ids) - {p["page_id"] for p in pages}:
        raise ValueError("Unknown requested pilot page IDs")
    completed = 0
    for page in pages:
        if page_ids is not None and page["page_id"] not in page_ids:
            continue
        with FileLock(str(path) + ".lock"):
            page = next(p for p in read_jsonl(path) if p["page_id"] == page["page_id"])
        if page.get("vision") is not None and not reprocess:
            continue
        if reprocess and page.get("reviewed"):
            raise ValueError("Do not overwrite a human-reviewed page; create a new ingestion version")
        if limit is not None and completed >= limit:
            break
        image = root / page["image_path"]
        if not image.exists():
            raise ValueError(f"Missing rendered image for {page['page_id']}; run prepare with render=True")
        native = (root / page["normalized_path"]).read_text(encoding="utf-8")
        if page.get("vision") is not None:
            archive = root / "data/prepared/pages" / page["page_id"] / "vision_drafts" / (digest(page["vision"]) + ".json")
            write_json(archive, {"vision": page["vision"], "meta": page.get("vision_meta"), "human_reviewed": False})
        previous_hash = digest(page.get("vision"))
        url = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
        result = client.structured(vision_prompt(native), VisionPage, image_url=url,
                                   role="vision", max_tokens=12000)
        result.issues.extend(table_numeric_issues(result, native))
        result.issues.extend(duplicate_block_issues(result))
        result.issues.extend(native_coverage_issues(result, native))
        try:
            validate_page(result)
            validation_error = ""
        except ValueError as exc:
            validation_error = str(exc)
            result.issues.append("Structural validation failed: " + validation_error)
        with FileLock(str(path) + ".lock"):
            fresh_pages = read_jsonl(path)
            target = next(p for p in fresh_pages if p["page_id"] == page["page_id"])
            if target.get("reviewed") or digest(target.get("vision")) != previous_hash:
                archive = root / "data/prepared/pages" / page["page_id"] / "vision_drafts" / (digest(result.model_dump()) + ".json")
                write_json(archive, {"vision": result.model_dump(), "human_reviewed": False})
                raise ValueError("Page changed during API call; new draft archived without overwriting review")
            target.update(vision=result.model_dump(), reviewed=False, validation_error=validation_error,
                          vision_meta={**(client.events[-1] if client.events else {}), "input_policy": VISION_INPUT_POLICY,
                                       "native_text_sha256": hashlib.sha256(native.encode("utf-8")).hexdigest()})
            write_jsonl(path, fresh_pages)  # resumable; preserves reviews of other pages
        if client.transport is None:
            from .database import sync_prepared
            sync_prepared(root, [page["page_id"]])
        completed += 1
        print(f"Vision {page['page_id']}; issues={len(result.issues)}", flush=True)
    return {"processed": completed, "remaining": sum(p.get("vision") is None for p in read_jsonl(path))}


def validate_page(page: VisionPage):
    ids = [b.local_id for b in page.blocks]
    if len(ids) != len(set(ids)) or any(not i.strip() for i in ids):
        raise ValueError("Page block IDs must be nonempty and unique")
    for block in page.blocks:
        if private_glyphs(block_text(block)):
            raise ValueError("Unresolved private-use font glyphs in vision draft; transcribe from the image")
        if re.search(r"\[glyph\s+U\+[0-9A-Fa-f]{4,6}\]", block_text(block)):
            raise ValueError("Unresolved glyph placeholder in vision draft; transcribe from the image")
        # Full source-unit IDs allow a human to link a definition/caption on another page.
        external = {dep for dep in block.dependencies if re.fullmatch(r"[0-9a-f]{16}\.p\d{4}\..+", dep)}
        missing = set(block.dependencies) - set(ids) - external
        if missing:
            raise ValueError(f"Unknown page dependencies: {missing}")
        if block.local_id in block.dependencies:
            raise ValueError("A block cannot depend on itself")
        if block.kind == "table" and (not block.headers or any(len(r) != len(block.headers) for r in block.rows)):
            raise ValueError("Table rows must match headers; resolve merged cells explicitly")
        if block.kind == "formula" and not block.latex.strip():
            raise ValueError("Formula block must contain LaTeX")


def page_review_table(root: Path):
    import pandas as pd
    return pd.DataFrame([{k: p[k] for k in ("page_id", "filename", "pdf_page", "native_chars", "reviewed")}
        | {"has_vision": p.get("vision") is not None,
           "printed_page": (p.get("vision") or {}).get("printed_page"),
           "validation_error": p.get("validation_error", ""),
           "uncertain_blocks": sum(b.get("uncertain", False) or bool(b.get("issue")) for b in (p.get("vision") or {}).get("blocks", [])),
           "issues": (p.get("vision") or {}).get("issues", []), "private_glyphs": p["private_glyphs"]}
        for p in read_jsonl(root / "data/prepared/pages.jsonl")])


def review_page(root: Path, page_id: str, *, approved: bool, corrected_vision=None, note=""):
    path = root / "data/prepared/pages.jsonl"
    with FileLock(str(path) + ".lock"):
        pages = read_jsonl(path)
        page = next(p for p in pages if p["page_id"] == page_id)
        if corrected_vision is not None:
            corrected = VisionPage.model_validate(corrected_vision).model_dump()
            if digest(corrected) != digest(page.get("vision")):
                write_json(root / "data/prepared/pages" / page_id / "review_history" / (digest(page) + ".json"), page)
            page["vision"] = corrected
            try:
                validate_page(VisionPage.model_validate(corrected))
                page["validation_error"] = ""
            except ValueError as exc:
                page["validation_error"] = str(exc)
        if approved:
            result = VisionPage.model_validate(page["vision"])
            validate_page(result)
            if result.issues or any(b.uncertain or b.issue for b in result.blocks):
                raise ValueError("Resolve uncertainty/issue fields in corrected_vision before approving")
            page["validation_error"] = ""
        page.update(reviewed=approved, reviewer_note=note)
        write_jsonl(path, pages)


def block_text(block: ExtractionBlock):
    parts = [block.text]
    if block.latex:
        parts.append("LaTeX: " + block.latex)
    if block.variables:
        parts.append("Variables: " + "; ".join(block.variables))
    if block.headers:
        esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
        parts.extend([" | ".join(map(esc, block.headers)), " | ".join("---" for _ in block.headers)])
        parts.extend(" | ".join(map(esc, row)) for row in block.rows)
    if block.units:
        parts.append("Units: " + block.units)
    if block.caption:
        parts.append("Caption: " + block.caption)
    return "\n".join(p for p in parts if p.strip())


def build_chunks(pages, counter, config: Config):
    chunks, units = [], []
    for page in pages:
        result = VisionPage.model_validate(page["vision"])
        for block in result.blocks:
            text = normalize_text(block_text(block))
            if not text:
                continue
            unit_id = page["page_id"] + "." + block.local_id
            deps = [dep if re.fullmatch(r"[0-9a-f]{16}\.p\d{4}\..+", dep) else page["page_id"] + "." + dep
                    for dep in block.dependencies]
            units.append({"unit_id": unit_id, "document_id": page["document_id"],
                "filename": page["filename"], "pdf_page": page["pdf_page"], "printed_page": result.printed_page,
                "kind": block.kind, "text": text, "dependencies": deps})
            if block.kind == "table":
                # Split by rows; repeat the headers/units to keep every row interpretable in ALL methods.
                prefix = "\n".join(p for p in [block.text, block.caption, "Units: " + block.units if block.units else "",
                                                " | ".join(block.headers)] if p)
                table_parts = []
                current = prefix
                for row in block.rows:
                    row_text = " | ".join(row)
                    if counter.count(current + "\n" + row_text) > config.chunk_tokens and current != prefix:
                        table_parts.append(current)
                        current = prefix
                    current += "\n" + row_text
                if current.strip():
                    table_parts.append(current)
                # No character-offset claim for a serialized/repeated-header table.
                spans = [(part, 0, len(text)) for part in table_parts]
            elif block.kind == "formula":
                # Do not cut a mathematical expression in half. Oversized units are flagged at freeze.
                spans = [(text, 0, len(text))]
            else:
                spans = [(text[a:b], a, b) for a, b in counter.windows(text, config.chunk_tokens, config.overlap_tokens)]
            for index, (part, a, b) in enumerate(spans):
                chunks.append(Chunk(f"{unit_id}.c{index:03d}", unit_id, page["document_id"], page["filename"],
                    page["pdf_page"], result.printed_page, block.kind, part, a, b, deps))
    return chunks, units


def freeze_corpus(root: Path, config: Config, counter=None):
    manifest = read_json(root / "data/prepared/manifest.json")
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    expected = {f"{d['document_id']}.p{i:04d}" for d in manifest["documents"] for i in range(1, d["pages"] + 1)}
    if {p["page_id"] for p in pages} != expected or len(pages) != len(expected):
        raise ValueError("Page manifest incomplete or duplicated")
    for doc in manifest["documents"]:
        if hashlib.sha256((root / "book" / doc["filename"]).read_bytes()).hexdigest() != doc["sha256"]:
            raise ValueError("Source PDF changed; prepare and review the new version")
    pending = [p["page_id"] for p in pages if not p["reviewed"] or p.get("vision") is None]
    if pending:
        raise ValueError(f"Corpus cannot be frozen: {len(pending)} pages awaiting vision/human review")
    for p in pages:
        result = VisionPage.model_validate(p["vision"])
        validate_page(result)
        if result.issues or any(b.uncertain or b.issue for b in result.blocks):
            raise ValueError(f"Unresolved extraction issue on {p['page_id']}")
    counter = counter or TokenCounter(config.embedding_model, root / "data/tokenizers")
    chunks, units = build_chunks(pages, counter, config)
    if not chunks:
        raise ValueError("Empty corpus")
    unit_ids = {u["unit_id"] for u in units}
    for unit in units:
        if set(unit["dependencies"]) - unit_ids or unit["unit_id"] in unit["dependencies"]:
            raise ValueError(f"Unresolved cross-page/self dependency on {unit['unit_id']}")
    too_large = [c.chunk_id for c in chunks if counter.count(c.text) > config.context_tokens // 2]
    if too_large:
        raise ValueError(f"Review oversized structured units before freezing: {too_large[:5]}")
    payload = {"source_hash": manifest["source_hash"], "chunking": {"size": config.chunk_tokens, "overlap": config.overlap_tokens,
               "tokenizer_hash": getattr(counter, "fingerprint", "test-fixture")},
               "pages": pages, "chunks": [asdict(c) for c in chunks], "units": units}
    payload["corpus_hash"] = digest(payload)
    write_json(root / "data/corpus.json", payload)
    return {"corpus_hash": payload["corpus_hash"], "chunks": len(chunks), "units": len(units)}


def draft_glossary(root: Path, client: OpenRouter):
    corpus = read_json(root / "data/corpus.json")
    path = root / "data/review/glossary.jsonl"
    existing = read_jsonl(path)
    seen = {u for t in existing for u in t["source_units"]}
    units = corpus["units"]
    for offset in range(0, len(units), 20):
        batch = [u for u in units[offset:offset + 20] if u["unit_id"] not in seen]
        if not batch:
            continue
        result = client.structured("Extract technical Thai/English terms, named formulas and distinctive symbols from these source units. "
            "Aliases MUST denote the same concept; do not merge validity and reliability or KR-20 and KR-21. "
            "Every source_units entry must be a supplied ID. reviewed MUST be false. Return only terms present in the supplied sources.\n"
            + str(batch), GlossaryResponse)
        valid_units = {u["unit_id"] for u in batch}
        for t in result.terms:
            if not t.source_units or not set(t.source_units) <= valid_units:
                raise ValueError("Glossary source IDs not grounded")
            t.term_id = digest({"canonical": t.canonical, "sources": sorted(t.source_units)})[:16]
            t.reviewed = False
            existing.append(t.model_dump())
        # Merge exact canonical duplicates, preserving sources and all aliases for human review.
        merged = {}
        for t in existing:
            key = normalize_text(t["canonical"]).casefold()
            if key not in merged:
                merged[key] = t
            else:
                old = merged[key]
                old["aliases"] = sorted(set(old["aliases"] + t["aliases"]))
                old["source_units"] = sorted(set(old["source_units"] + t["source_units"]))
                old["reviewed"] = old["reviewed"] and t["reviewed"]
        existing = list(merged.values())
        write_jsonl(path, existing)
    return len(existing)

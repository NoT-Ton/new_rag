"""Build a reviewed Git archive without changing local research originals.

Uses the standard library. Run from the repository root. JSONL parts preserve
the exact source bytes; manifests record hashes for reconstruction checks.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "research_artifacts"
PART_SIZE = 24 * 1024 * 1024
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def copy_file(source: Path, target: Path, entries: list[dict]) -> None:
    data = source.read_bytes()
    original_hash = sha256(data)
    privacy_changed = False
    if source.is_relative_to(ROOT / "b0-chat") and source.suffix in {".md", ".tsx"}:
        text = data.decode("utf-8")
        cleaned = re.sub(r"(?<![\w.])65\d{11}(?![\w.])", "DEMO-001", text)
        privacy_changed = cleaned != text
        data = cleaned.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    entry = {"source": source.relative_to(ROOT).as_posix(),
                    "path": target.relative_to(ROOT).as_posix(),
                    "bytes": len(data), "sha256": sha256(data)}
    if privacy_changed:
        entry.update(source_sha256=original_hash, privacy_changes=["student-code-example-replaced"])
    entries.append(entry)


def split_jsonl(source: Path, target: Path, entries: list[dict]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    combined_hash = hashlib.sha256()
    parts, buffer, rows = [], bytearray(), 0

    def flush() -> None:
        if not buffer:
            return
        data = bytes(buffer)
        part = target / f"part-{len(parts) + 1:03d}.jsonl"
        part.write_bytes(data)
        combined_hash.update(part.read_bytes())
        parts.append({"file": part.name, "bytes": len(data), "sha256": sha256(data)})
        buffer.clear()

    with source.open("rb") as stream:
        for line in stream:
            json.loads(line)
            if buffer and len(buffer) + len(line) > PART_SIZE:
                flush()
            source_hash.update(line)
            buffer.extend(line)
            rows += 1
    flush()
    if combined_hash.digest() != source_hash.digest():
        raise RuntimeError("JSONL reconstruction hash mismatch")
    manifest = {"source": source.relative_to(ROOT).as_posix(), "rows": rows,
                "source_sha256": source_hash.hexdigest(), "parts": parts,
                "reconstruction": "Concatenate part files in listed order as raw bytes."}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    entries.append({"source": manifest["source"], "path": target.relative_to(ROOT).as_posix(),
                    "sha256": manifest["source_sha256"], "rows": rows, "parts": len(parts)})


def anonymize_docx(source: Path, target: Path, manuscript: bool, entries: list[dict]) -> None:
    """Change document privacy fields and the manuscript author block only."""
    target.parent.mkdir(parents=True, exist_ok=True)
    changed_members = []
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as output:
        for info in original.infolist():
            data = original.read(info.filename)
            before = data
            if info.filename == "docProps/core.xml":
                text = data.decode("utf-8")
                for tag in ("dc:creator", "cp:lastModifiedBy"):
                    text = re.sub(rf"(<{tag}(?:\s[^>]*)?>).*?(</{tag}>)", r"\1Research archive\2", text, flags=re.S)
                data = text.encode("utf-8")
            elif info.filename == "docProps/app.xml":
                text = data.decode("utf-8")
                for tag in ("Company", "Manager"):
                    text = re.sub(rf"(<{tag}(?:\s[^>]*)?>).*?(</{tag}>)", r"\1\2", text, flags=re.S)
                data = text.encode("utf-8")
            elif manuscript and info.filename == "word/document.xml":
                text = data.decode("utf-8")
                paragraphs = list(re.finditer(r"<w:p(?:\s[^>]*)?>.*?</w:p>", text, re.S))
                first = ET.fromstring(original.read(info.filename))
                body_paragraphs = first.findall(f"./{{{W}}}body/{{{W}}}p")
                author_block = ["".join(p.itertext()).strip() for p in body_paragraphs[1:12]]
                if not any(EMAIL.search(value) for value in author_block):
                    raise RuntimeError("Expected manuscript author block not found")
                # Work backwards so XML positions and every later paragraph stay unchanged.
                for match in reversed(paragraphs[1:12]):
                    paragraph = match.group()
                    replacement = "[Author information omitted]"
                    count = 0

                    def replace_run(run: re.Match) -> str:
                        nonlocal count
                        count += 1
                        return run.group(1) + (replacement if count == 1 else "") + run.group(3)

                    paragraph = re.sub(r"(<w:t(?:\s[^>]*)?>)(.*?)(</w:t>)", replace_run, paragraph, flags=re.S)
                    text = text[:match.start()] + paragraph + text[match.end():]
                # Remove contact data from any remaining fields or text.
                text = EMAIL.sub("[Contact omitted]", text)
                data = text.encode("utf-8")
                edited = ET.fromstring(data)
                edited_paragraphs = edited.findall(f"./{{{W}}}body/{{{W}}}p")
                if len(edited_paragraphs) != len(body_paragraphs):
                    raise RuntimeError("Manuscript paragraph structure changed")
                for old, new in zip(body_paragraphs[13:], edited_paragraphs[13:]):
                    if ET.tostring(old) != ET.tostring(new):
                        raise RuntimeError("Research content changed during anonymization")
            if data != before:
                changed_members.append(info.filename)
            output.writestr(info, data)
    entries.append({"source": "local-manuscript-latest" if manuscript else source.relative_to(ROOT).as_posix(),
                    "path": target.relative_to(ROOT).as_posix(), "sha256": sha256(target.read_bytes()),
                    "privacy_changes": changed_members,
                    "research_content_unchanged": True})


def main() -> None:
    entries: list[dict] = []
    ARCHIVE.mkdir(exist_ok=True)
    app = ROOT / "b0-chat"
    paths = subprocess.check_output(["git", "-C", str(app), "-c", f"safe.directory={app.as_posix()}",
                                     "ls-files", "-z"]).decode().split("\0")
    paths.append("scripts/export_conversations.sql")
    for relative in sorted(set(filter(None, paths))):
        path = app / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("App source is missing or is a symlink")
        if path.name.startswith(".env") and not path.name.endswith(".example"):
            raise RuntimeError("Private environment file appeared in app source")
        copy_file(path, ROOT / "apps" / "b0-chat" / relative, entries)

    for version in ("study_v1", "study_v2"):
        source_dir = ROOT / "outputs" / version
        destination = ARCHIVE / "experiments" / version
        for source in sorted(source_dir.iterdir()):
            if source.is_file() and source.suffix in {".csv", ".json", ".md", ".png"}:
                if (source.name.startswith(("excel_", "pdf_", "raw_", "live_progress", "execution_concurrency"))
                        or source.name in {"grading_changes.json", "grader_smoke.json"}):
                    continue
                copy_file(source, destination / source.name, entries)
        for name in ("questions.jsonl", "results.jsonl"):
            split_jsonl(source_dir / name, destination / (name + ".parts"), entries)
        data_dir = ROOT / "data" / version
        for name in ("snapshot.json", "run_lock.json", "test_lock.json", "source_partition.json",
                     "glossary.jsonl", "glossary_manifest.json", "final_selection.json",
                     "final_protocol_metadata.json", "final_protocol_metadata_v2.json",
                     "new_questions.jsonl", "new_questions_manifest.json"):
            if (data_dir / name).is_file():
                copy_file(data_dir / name, destination / "protocol" / name, entries)
        if version == "study_v2":
            projection = source_dir / "final_projection"
            split_jsonl(projection / "results.jsonl", destination / "final_projection" / "results.jsonl.parts", entries)
            for source in sorted(projection.glob("*.json")):
                copy_file(source, destination / "final_projection" / source.name, entries)

    original_summary = ROOT / "outputs" / "01a100ad-bcd6-7540-8734-1b1dfa58e045"
    for source in original_summary.glob("*.xlsx"):
        copy_file(source, ARCHIVE / "review_workbooks" / source.name, entries)
    reports = [
        original_summary / "research_summary/Thai_Textbook_RAG_B0_M1_M3_Research_Summary_v2.docx",
        original_summary / "research_summary/thai/Thai_Textbook_RAG_B0_M1_M3_Thai_English_Terms_v2.docx",
        original_summary / "research_summary/thai/Thai_Textbook_RAG_B0_M1_M3_Thai_v2.docx",
        original_summary / "research_summary/thai/Thai_Textbook_RAG_Results_Reading_Guide_TH_EN.docx",
        ROOT / "outputs/chapter2_20261009/Chapter_2_Thai_Textbook_RAG_English.docx",
        ROOT / "outputs/chapter2_20261009/Chapter_2_Thai_Textbook_RAG_Thai.docx",
        ROOT / "outputs/chapter3_4_20261010/compact/Chapter_3_4_Thai_Textbook_RAG_English_6_Pages.docx",
        ROOT / "outputs/chapter3_4_20261010/thai/Chapter_3_4_Thai_Textbook_RAG_Thai_6_Pages.docx",
    ]
    for source in reports:
        anonymize_docx(source, ARCHIVE / "documents" / source.name, False, entries)
    manuscripts = (ROOT / "outputs/aiccc_revision_20261010").glob("*.docx")
    latest = max(manuscripts, key=lambda path: path.stat().st_mtime)
    anonymize_docx(latest, ARCHIVE / "documents/manuscript-latest-anonymized.docx", True, entries)
    manifest = {"scope": "Selected research evidence; excludes live conversations and raw caches",
                "app_source": "Current local b0-chat files; independent Git history is not imported",
                "files": entries}
    (ARCHIVE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archived_entries": len(entries), "documents": len(reports) + 1,
                      "jsonl_parts_verified": True}))


if __name__ == "__main__":
    main()

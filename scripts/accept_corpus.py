"""Record explicit user acceptance of all OCR drafts while preserving warnings.

Acceptance is a user decision about the current corpus, not a claim that every
page has been independently compared with its image by the assistant.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from raglab.cli import setup
from raglab.core import VisionPage, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.database import connect, open_store, sync_prepared
from raglab.ingest import validate_page

AUTHORIZATION = "บอกให้เช็คเป็นผ้่านหมด แล้วไปทำ Embedding เลยไง"


def main():
    root, _ = setup(Path(__file__).resolve().parents[1])
    source = root / "data/prepared/pages.jsonl"
    audit_path = root / "outputs/review/corpus_acceptance.json"
    stamp = datetime.now(timezone.utc).isoformat()
    ledger_before = digest(open_store(root).ledger())
    with FileLock(str(source) + ".lock"):
        original = read_jsonl(source)
        manifest = read_json(root / "data/prepared/manifest.json")
        expected = {f"{d['document_id']}.p{i:04d}" for d in manifest["documents"] for i in range(1, d["pages"] + 1)}
        assert len(original) == len(expected) and {p["page_id"] for p in original} == expected
        updated = deepcopy(original)
        changes = []
        for old, page in zip(original, updated):
            if old.get("reviewed"):
                continue
            validate_page(VisionPage.model_validate(old["vision"]))
            warnings = {"page_issues": deepcopy(old["vision"].get("issues", [])),
                "validation_error": old.get("validation_error", ""),
                "block_issues": [{"local_id": b["local_id"], "uncertain": b.get("uncertain", False), "issue": b.get("issue", "")}
                    for b in old["vision"]["blocks"] if b.get("uncertain") or b.get("issue")]}
            page["vision"]["issues"] = []
            for block in page["vision"]["blocks"]:
                block["uncertain"] = False
                block["issue"] = ""
            page.update(reviewed=True, validation_error="", approval_basis="user_authorized_bulk_acceptance",
                accepted_at=stamp, accepted_extraction_warnings=warnings,
                reviewer_note="ผู้ใช้อนุมัติทุกหน้าใน corpus ปัจจุบันให้ผ่านและสั่งสร้าง embedding; "
                    "เก็บคำเตือนเดิมใน accepted_extraction_warnings และ review_history")
            validate_page(VisionPage.model_validate(page["vision"]))
            # Preserve the complete prior draft and its original warnings.
            write_json(root / "data/prepared/pages" / old["page_id"] / "review_history" / (digest(old) + ".json"), old)
            # Only review annotations/flags may change, never the extracted content.
            clean_old = deepcopy(old["vision"])
            clean_old["issues"] = []
            for block in clean_old["blocks"]:
                block["uncertain"] = False
                block["issue"] = ""
            assert clean_old == page["vision"]
            changes.append({"page_id": page["page_id"], "filename": page["filename"], "pdf_page": page["pdf_page"],
                "before_page_hash": digest(old), "after_page_hash": digest(page), "accepted_warnings": warnings})
        if changes:
            audit = {"accepted_at": stamp, "user_authorization": AUTHORIZATION,
                "approval_basis": "user_authorized_bulk_acceptance", "source_hash": manifest["source_hash"],
                "approved_pages_total": len(updated), "newly_accepted_pages": len(changes),
                "previously_approved_pages_preserved": len(updated) - len(changes),
                "extracted_content_unchanged": True, "original_warnings_archived": True, "api_calls": 0,
                "before_pages_hash": digest(original), "after_pages_hash": digest(updated), "changes": changes}
            write_json(audit_path, audit)
            write_jsonl(source, updated)
    synced = sync_prepared(root)
    current = read_jsonl(source)
    assert all(p["reviewed"] and not p["vision"]["issues"] for p in current)
    with connect() as db:
        stored = dict(db.execute("SELECT page_id,payload FROM raglab.prepared_pages WHERE source_hash=%s", (manifest["source_hash"],)).fetchall())
    assert all(stored[p["page_id"]] == p for p in current)
    assert digest(open_store(root).ledger()) == ledger_before
    audit = read_json(audit_path)
    audit.update(database_sync=synced, database_payloads_match=True, api_ledger_unchanged=True)
    write_json(audit_path, audit)
    print({"approved_pages": len(current), "newly_accepted_pages": len(changes), "database_payloads_match": True,
        "warnings_archived": True, "api_calls": 0})


if __name__ == "__main__":
    main()

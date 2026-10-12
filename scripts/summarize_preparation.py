"""Refresh local preparation evidence and review queue without paid API calls."""
from collections import Counter
from datetime import datetime, timezone
import csv
from pathlib import Path

from raglab.cli import readiness, setup
from raglab.core import VisionPage, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.database import PostgresStore
from raglab.ingest import validate_page
from run_vision_batch import review_rows


def approval_basis(page):
    """Keep direct review distinct from delegated correction and bulk acceptance."""
    if not page.get("reviewed"):
        return "not_approved"
    return page.get("approval_basis") or "direct_user_review"


def preparation_stage(summary, progress):
    ready = summary["readiness"]
    if summary["missing_draft_page_ids"] or summary["structural_error_page_ids"]:
        if progress.get("status") in ("running", "stopping"):
            return "running", "Complete the current OCR batch and repair any missing or invalid drafts."
        return "needs_repair", "Repair missing or structurally invalid drafts before accepting the corpus."
    if not summary["approval_complete"]:
        return "awaiting_human_review", "Review or explicitly accept the remaining page drafts before corpus freeze."
    if ready["index_ready"] and ready["corpus_frozen"]:
        return "index_ready", "Prepare and review the glossary and reference questions for the comparison study."
    if ready["corpus_frozen"]:
        return "corpus_frozen", "Build the shared 4096-dimensional embedding index from the frozen corpus."
    return "corpus_accepted", "Freeze the accepted shared corpus, then build its embedding index."


def main():
    root, config = setup(Path(__file__).resolve().parents[1])
    out = root / "outputs/preparation"
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    ledger = PostgresStore(root).ledger("preparation-v1")
    progress = read_json(out / "vision_progress.json")
    audit = []
    for p in pages:
        vision = p.get("vision") or {}
        error = ""
        if vision:
            try:
                validate_page(VisionPage.model_validate(vision))
            except ValueError as exc:
                error = str(exc)
        formulas = [b for b in vision.get("blocks", []) if b["kind"] == "formula"]
        audit.append({"page_id": p["page_id"], "filename": p["filename"], "pdf_page": p["pdf_page"],
            "printed_page": vision.get("printed_page"), "has_draft": bool(vision),
            "accepted": bool(p.get("reviewed")), "approval_basis": approval_basis(p),
            "human_reviewed": approval_basis(p) == "direct_user_review", "structural_error": error,
            "formula_blocks": len(formulas), "formula_without_link_ids": [b["local_id"] for b in formulas if not b.get("dependencies")],
            "draft_sha256": digest(vision) if vision else None,
            "draft_origin": p.get("vision_meta",{}).get("origin", "model"),
            "input_policy": p.get("vision_meta",{}).get("input_policy", "pilot"),
            "issue_count": len(vision.get("issues", [])) + sum(bool(b.get("uncertain") or b.get("issue")) for b in vision.get("blocks", []))})
    by_id = {row["page_id"]: row for row in audit}
    failures = [{**f, "current_draft_available": by_id[f["page_id"]]["has_draft"],
                 "current_structurally_valid": by_id[f["page_id"]]["has_draft"] and not by_id[f["page_id"]]["structural_error"],
                 "current_draft_origin": by_id[f["page_id"]]["draft_origin"]}
                for f in progress.get("failures", [])]
    queue = review_rows(pages)
    write_jsonl(out / "review_queue.jsonl", queue)
    with (out / "review_queue.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(queue[0]) if queue else ["page_id"])
        writer.writeheader()
        writer.writerows({**r, "issues": " | ".join(r["issues"])} for r in queue)
    write_jsonl(out / "page_audit.jsonl", audit)
    summary = {"checked_at": datetime.now(timezone.utc).isoformat(),
        "batch": "preparation-v1", "batch_cap_usd": config.max_batch_usd,
        "batch_job_status": progress["status"], "readiness": readiness(root),
        "current_draft_set_hash": digest(audit),
        "approval_complete": bool(pages) and all(p.get("reviewed") for p in pages),
        "human_review_complete": bool(pages) and all(approval_basis(p) == "direct_user_review" for p in pages),
        "accepted_pages": sum(bool(p.get("reviewed")) for p in pages),
        "approval_basis_counts": dict(Counter(approval_basis(p) for p in pages)),
        "approval_label": "Accepted pages; direct review, delegated correction, and bulk acceptance are recorded separately.",
        "missing_draft_page_ids": [r["page_id"] for r in audit if not r["has_draft"]],
        "structural_error_page_ids": [r["page_id"] for r in audit if r["structural_error"]],
        "flagged_pages": sum(bool(r["issue_count"] or r["structural_error"]) for r in audit),
        "draft_origin_counts": dict(Counter(r["draft_origin"] for r in audit if r["has_draft"])),
        "input_policy_counts": dict(Counter(r["input_policy"] for r in audit if r["has_draft"])),
        "confirmed_billed_cost_usd": sum(r["cost"] for r in ledger if r["status"] == "ok" and not r["estimated"]),
        "estimated_success_cost_usd": sum(r["cost"] for r in ledger if r["status"] == "ok" and r["estimated"]),
        "retained_or_active_reservations_usd": sum(r["cost"] for r in ledger if r["status"] != "ok"),
        "spend_and_reservations_usd": sum(r["cost"] for r in ledger),
        "api_call_status_counts": dict(Counter(r["status"] for r in ledger)),
        "failure_recovery": failures, "research_comparison_results_available": any((root / "outputs/runs").glob("*/results.jsonl"))}
    summary["status"], summary["next_step"] = preparation_stage(summary, progress)
    write_json(out / "summary.json", summary)
    print({k:summary[k] for k in ["status", "accepted_pages", "flagged_pages", "confirmed_billed_cost_usd", "retained_or_active_reservations_usd", "missing_draft_page_ids", "structural_error_page_ids"]})


if __name__ == "__main__":
    main()

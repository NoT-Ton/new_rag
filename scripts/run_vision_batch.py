"""Resume page OCR after human acceptance of the pilot, under its existing cap.

Independent API clients process different pages. PostgreSQL serializes spend
reservations; ingestion merges page changes under its existing file lock.
This script never approves unseen pages or freezes the research corpus.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock

from raglab.api import APIError, BudgetExceeded, OpenRouter
from raglab.cli import setup
from raglab.core import read_json, read_jsonl, write_json, write_jsonl
from raglab.database import PostgresStore
from raglab.ingest import VISION_INPUT_POLICY, vision_extract


def safe_error(exc):
    message = str(exc)
    for name in ("OPENROUTER_API_KEY", "DATABASE_URL"):
        secret = os.environ.get(name)
        if secret:
            message = message.replace(secret, "[redacted]")
    return {"error_type": type(exc).__name__, "error": message[:500]}


def review_rows(pages):
    rows = []
    for page in pages:
        if page.get("reviewed"):
            continue
        vision = page.get("vision") or {}
        issues = list(vision.get("issues", []))
        issues.extend(f"{b['local_id']}: {b.get('issue') or 'uncertain'}"
                      for b in vision.get("blocks", []) if b.get("uncertain") or b.get("issue"))
        rows.append({"page_id": page["page_id"], "filename": page["filename"],
            "pdf_page": page["pdf_page"], "printed_page": vision.get("printed_page"),
            "has_vision": bool(page.get("vision")), "validation_error": page.get("validation_error", ""),
            "issue_count": len(issues), "issues": issues,
            "image_path": page["image_path"],
            "review_priority": "missing_draft" if not vision else
                "structural_error" if page.get("validation_error") else "flagged" if issues else "standard"})
    priority = {"missing_draft": 0, "structural_error": 1, "flagged": 2, "standard": 3}
    return sorted(rows, key=lambda r: (priority[r["review_priority"]], r["filename"], r["pdf_page"]))


def run(root, config, *, workers=6, limit=None, batch="preparation-v1", repair_drafts=False):
    directory = root / "outputs/preparation"
    directory.mkdir(parents=True, exist_ok=True)
    pilot = read_json(root / "outputs/pilot/vision.json")
    if not pilot.get("human_review_complete"):
        raise ValueError("Human acceptance of the three-page pilot is required before the full OCR batch")
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    pending = [p for p in pages if p.get("vision") is None or
               repair_drafts and not p.get("reviewed") and
               p.get("vision_meta", {}).get("input_policy") != VISION_INPUT_POLICY]
    if limit is not None:
        pending = pending[:limit]
    namespace = read_json(root / "data/prepared/manifest.json")["source_hash"]
    store = PostgresStore(root)
    before = store.ledger(batch)
    spent = sum(r["cost"] for r in before)
    pilot_costs = [p.get("vision_meta", {}).get("cost_usd", 0) for p in pages if p["page_id"] in pilot["pages"]]
    largest_pilot_cost = max(pilot_costs, default=0)
    plan = {"planned_pages": len(pending), "workers": workers, "batch": batch,
        "model": config.vision_model, "input_policy": VISION_INPUT_POLICY,
        "vision_provider_routing": os.environ.get("OPENROUTER_VISION_PROVIDERS", ""),
        "repair_drafts": repair_drafts, "batch_cap_usd": config.max_batch_usd,
        "existing_spend_and_reservations_usd": spent,
        "pilot_max_cost_per_page_usd": largest_pilot_cost,
        "pilot_based_projection_usd": len(pending) * largest_pilot_cost,
        "projection_is_not_a_price_guarantee": True,
        "corpus_hash": namespace, "human_review_complete": False,
        "started_at": datetime.now(timezone.utc).isoformat()}
    write_json(directory / "vision_plan.json", plan)
    print(f"Plan {len(pending)} pages; {workers} workers; pilot projection "
          f"${plan['pilot_based_projection_usd']:.3f}; existing spend/reservations ${spent:.4f}; "
          f"cap ${config.max_batch_usd:.2f}", flush=True)
    failures, finished, stopping = [], 0, None
    quality_flags = []
    started = time.monotonic()
    stop_path = directory / "STOP_VISION_BATCH"

    def worker(page):
        client = OpenRouter(root, config, batch, "vision", namespace)
        try:
            result = vision_extract(root, client, limit=1, page_ids=[page["page_id"]],
                                    reprocess=page.get("vision") is not None)
            current = next(p for p in read_jsonl(root / "data/prepared/pages.jsonl") if p["page_id"] == page["page_id"])
            vision = current.get("vision") or {}
            flagged = bool(current.get("validation_error") or vision.get("issues") or
                           any(b.get("uncertain") or b.get("issue") for b in vision.get("blocks", [])))
            return {"page_id": page["page_id"], "status": "ok", "result": result, "flagged": flagged}
        except Exception as exc:
            stop = isinstance(exc, BudgetExceeded) or isinstance(exc, APIError) and any(
                code in str(exc) for code in ("HTTP 401", "HTTP 402"))
            return {"page_id": page["page_id"], "status": "failed", "stop_batch": stop, **safe_error(exc)}

    def snapshot(state, active=()):
        current = read_jsonl(root / "data/prepared/pages.jsonl")
        ledger = store.ledger(batch)
        review = review_rows(current)
        result = {**plan, "status": state, "updated_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "finished_this_run": finished, "active_page_ids": list(active),
            "prepared_pages": len(current), "vision_pages": sum(bool(p.get("vision")) for p in current),
            "remaining_pages": sum(p.get("vision") is None for p in current),
            "human_reviewed_pages": sum(p.get("reviewed", False) for p in current),
            "flagged_pages": sum(r["issue_count"] > 0 or bool(r["validation_error"]) for r in review),
            "paid_cost_usd": sum(r["cost"] for r in ledger if r["status"] == "ok"),
            "spend_and_reservations_usd": sum(r["cost"] for r in ledger),
            "successful_api_calls": sum(r["status"] == "ok" for r in ledger),
            "failed_or_reserved_calls": sum(r["status"] != "ok" for r in ledger),
            "failures": failures, "stop_reason": stopping}
        write_json(directory / "vision_progress.json", result)
        write_jsonl(directory / "review_queue.jsonl", review)
        with (directory / "review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            fields = list(review[0]) if review else ["page_id", "filename", "pdf_page", "printed_page", "has_vision", "validation_error", "issue_count", "issues", "image_path", "review_priority"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in review:
                writer.writerow({**row, "issues": " | ".join(row["issues"])})
        return result

    snapshot("running")
    todo = iter(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}

        def submit_next():
            nonlocal stopping
            if stop_path.exists():
                stopping = "Graceful stop requested via STOP_VISION_BATCH"
            if stopping:
                return
            page = next(todo, None)
            if page is not None:
                active[pool.submit(worker, page)] = page["page_id"]

        for _ in range(workers):
            submit_next()
        last_snapshot = time.monotonic()
        while active:
            if stop_path.exists():
                stopping = "Graceful stop requested via STOP_VISION_BATCH"
            done, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future)
                outcome = future.result()
                finished += 1
                if outcome["status"] != "ok":
                    failures.append(outcome)
                    print(f"Failed {outcome['page_id']}: {outcome['error_type']}: {outcome['error']}", flush=True)
                    if outcome.get("stop_batch"):
                        stopping = outcome["error_type"]
                else:
                    quality_flags.append(outcome["flagged"])
                    if len(quality_flags) >= 12 and sum(quality_flags) / len(quality_flags) >= .9:
                        stopping = "Input-quality gate: at least 90% of the first 12+ drafts are flagged; inspect before further API calls"
                submit_next()
            if done or time.monotonic() - last_snapshot >= 20:
                current = snapshot("stopping" if stopping else "running", active.values())
                print(f"Progress {current['vision_pages']}/{current['prepared_pages']}; "
                      f"flagged={current['flagged_pages']}; paid=${current['paid_cost_usd']:.4f}; "
                      f"reserved-inclusive=${current['spend_and_reservations_usd']:.4f}; active={len(active)}", flush=True)
                last_snapshot = time.monotonic()
    final = snapshot("stopped" if stopping else "needs_repair" if failures else "awaiting_human_review")
    print(f"Finished: {final['status']}; vision={final['vision_pages']}; "
          f"remaining={final['remaining_pages']}; flagged={final['flagged_pages']}; "
          f"paid=${final['paid_cost_usd']:.4f}", flush=True)
    return final


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", default="preparation-v1")
    parser.add_argument("--repair-drafts", action="store_true",
                        help="Re-read only unapproved drafts produced by the earlier input policy")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or args.limit is not None and args.limit < 1:
        parser.error("workers must be 1..12; limit must be positive")
    root, config = setup(Path(__file__).resolve().parents[1])
    with FileLock(str(root / "data/vision_batch.lock"), timeout=0):
        final = run(root, config, workers=args.workers, limit=args.limit, batch=args.batch,
                    repair_drafts=args.repair_drafts)
    raise SystemExit(0 if final["remaining_pages"] == 0 else 1)

"""Authorized, resumable v2 study. Retains preparation-v1 US$30 cumulative ledger."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import write_json
from raglab.study import budget_status, credits
from raglab.study_v2.base import paths, protect_original
from raglab.study_v2.experiment import (reuse_original, run_stage, regrade, seal_development,
                                       freeze_questions, forecast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight", "audit", "resolve", "reuse", "pilot", "pilot-grade", "forecast", "dev",
                        "ablations", "history-off", "lock", "questions", "freeze", "test", "new50", "grade", "report", "all"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root, config = setup(Path(__file__).resolve().parents[1])
    _, out = paths(root)
    protect_original(root)
    try:
        write_json(out / "checkpoint_status.json", {"status": "running", "stage": args.stage})
        print(json.dumps(budget_status(root, config)), flush=True)
        if args.stage == "preflight":
            print(json.dumps(credits()), flush=True)
            write_json(out / "checkpoint_status.json", {"status": "complete", "stage": args.stage})
            return
        if args.stage in {"audit", "all"}:
            from raglab.study_v2.audit import audit_gold
            print("Audited", len(audit_gold(root, config, args.workers)), flush=True)
        if args.stage in {"resolve", "all"}:
            from raglab.study_v2.audit import resolve_audit_cases
            print("Resolved overlay", len(resolve_audit_cases(root, config, workers=args.workers)), flush=True)
        if args.stage in {"reuse", "all"}:
            reuse_original(root, config, args.workers)
        if args.stage in {"pilot", "all"}:
            run_stage(root, config, "pilot", args.workers)
        if args.stage in {"pilot-grade", "all"}:
            regrade(root, config, args.workers, pilot_only=True)
        if args.stage in {"forecast", "all", "dev", "ablations", "history-off", "questions", "test", "new50", "grade"}:
            estimate = forecast(root, config, args.workers)
            print(json.dumps(estimate), flush=True)
            if not estimate["within_cap"] or not estimate["enough_credit"]:
                write_json(out / "checkpoint_status.json", {"status": "budget_or_credit_checkpoint", "stage": args.stage, "forecast": estimate})
                return
        for stage in ("dev", "ablations", "history-off"):
            if args.stage in {stage, "all"}:
                run_stage(root, config, stage, args.workers)
        if args.stage in {"lock", "all"}:
            seal_development(root, config, args.workers)
        if args.stage in {"questions", "all"}:
            from raglab.study_v2.questions import build_new_questions
            print("New questions", len(build_new_questions(root, config, args.workers)), flush=True)
        if args.stage in {"freeze", "all"}:
            freeze_questions(root, config, args.workers)
        for stage in ("test", "new50"):
            if args.stage in {stage, "all"}:
                run_stage(root, config, stage, args.workers)
        if args.stage in {"grade", "all"}:
            regrade(root, config, args.workers)
        if args.stage in {"report", "all"}:
            from raglab.study_v2.report import summarize
            print(json.dumps(summarize(root), ensure_ascii=False), flush=True)
        write_json(out / "checkpoint_status.json", {"status": "complete", "stage": args.stage})
    except Exception as exc:
        write_json(out / "checkpoint_status.json", {"status": "checkpointed_error", "stage": args.stage,
            "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()

"""Run the authorized study. All calls retain preparation-v1 ledger and configured cap."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import write_json
from raglab.study_data import build_glossary, create_questions, paths
from raglab.study import run_stage, forecast, budget_status
from raglab.study_report import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["glossary", "questions", "pilot", "dev", "ablations", "history-off", "test", "forecast", "report", "all"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root, config = setup(Path(__file__).resolve().parents[1])
    data, out = paths(root)
    try:
        write_json(out / "checkpoint_status.json", {"status": "running", "stage": args.stage})
        print(json.dumps(budget_status(root, config)), flush=True)
        if args.stage in {"glossary", "all"}:
            print("Glossary entries:", len(build_glossary(root, config, args.workers)), flush=True)
        if args.stage in {"questions", "all"}:
            print("Verified questions:", len(create_questions(root, config, args.workers)), flush=True)
        if args.stage in {"pilot", "all"}:
            run_stage(root, config, "pilot", args.workers)
        if args.stage in {"forecast", "all", "dev", "ablations", "history-off", "test"}:
            estimate = forecast(root, config)
            print(json.dumps(estimate, ensure_ascii=False, indent=2), flush=True)
            if not estimate["within_cap"] or not estimate["enough_credit"]:
                write_json(out / "checkpoint_status.json", {"status": "budget_or_credit_checkpoint", "forecast": estimate})
                return 2
        for stage in ["dev", "ablations", "history-off", "test"]:
            if args.stage in {stage, "all"}:
                run_stage(root, config, stage, args.workers)
        if args.stage in {"report", "all"}:
            print(json.dumps(summarize(root), ensure_ascii=False, indent=2), flush=True)
        write_json(out / "checkpoint_status.json", {"status": "completed_requested_stage", "stage": args.stage,
            "budget": budget_status(root, config)})
        return 0
    except Exception as exc:
        write_json(out / "checkpoint_status.json", {"status": "stopped_preserving_checkpoints", "stage": args.stage,
            "error_type": type(exc).__name__, "message": str(exc), "budget": budget_status(root, config)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())

"""Resume an unchanged paid stage only after a transient transport failure.

No model, provider, prompt, answer, cache namespace, question or budget changes.
Each child stage performs its own frozen-protocol and shared-budget checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raglab.core import read_json, read_jsonl, write_json


def command(kind):
    common = [sys.executable, "-X", "utf8"]
    if kind == "new50":
        identity = read_json(ROOT / "data/study_v2/fresh_baselines/active_repeat.json")
        manifest = read_json(ROOT / "data/study_v2/fresh_baselines" / identity["repeat_run_id"] / "manifest.json")
        return common + ["scripts/run_fresh_baselines_v2.py", "new50", "--workers", str(manifest["workers"])]
    if kind == "m3-test":
        lock = read_json(ROOT / "data/study_v2/run_lock.json")
        return common + ["scripts/run_study_v2.py", "test", "--workers", str(lock["workers"])]
    return common + ["scripts/regrade_legacy_study_v2.py"]


def completed(kind):
    if kind == "new50":
        identity = read_json(ROOT / "data/study_v2/fresh_baselines/active_repeat.json")
        manifest = read_json(ROOT / "outputs/study_v2/fresh_baselines" / identity["repeat_run_id"] / "manifest.json")
        stage = manifest.get("stage_counts", {}).get("new50", {})
        return stage.get("complete") is True and stage.get("raw") == 200 and stage.get("graded") == 200
    rows = read_jsonl(ROOT / "outputs/study_v2/results.jsonl")
    if kind == "legacy-grade":
        rows = [r for r in rows if r.get("generation_source") == "reused_v1"]
        return len(rows) == 624 and len({(r["method"], r["question_id"]) for r in rows}) == 624
    rows = [r for r in rows if r["method"] == "M3" and r["split"] == "test"]
    return len(rows) == 120 and len({r["question_id"] for r in rows}) == 120


def transient(output):
    return bool(re.search(r"(?:APIError: OpenRouter HTTP (?:429|500|502|503|504|520|529);|TimeoutError:|URLError:.*(?:timed out|temporar|connection))", output, re.I))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["new50", "m3-test", "legacy-grade"])
    parser.add_argument("--max-attempts", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.max_attempts <= 8:
        parser.error("Use 1–8 attempts; the shared US$30 cap always remains enforced")
    out = ROOT / "outputs/study_v2/execution_logs" / args.kind
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, args.max_attempts + 1):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = out / f"{stamp}-attempt-{attempt}.txt"
        chunks = []
        cmd = command(args.kind)
        print(f"Resume {args.kind} attempt {attempt}: same frozen stage and own checkpoints", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
            assert process.stdout is not None
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                chunks.append(line)
                print(line, end="", flush=True)
            result = process.wait()
        proof = completed(args.kind)
        state = {"kind": args.kind, "attempt": attempt, "child_exit_code": result,
                 "complete": proof, "log": log.relative_to(ROOT).as_posix(),
                 "frozen_stage_unchanged": True, "retained_unknown_reservations": True,
                 "updated_at": datetime.now(timezone.utc).isoformat()}
        write_json(out / "resume_status.json", state)
        if result == 0:
            if not proof:
                raise RuntimeError("Stage stopped at a budget/credit or incomplete checkpoint; no automatic override")
            return
        if not transient("".join(chunks)):
            raise RuntimeError("Non-transport failure; preserved checkpoint for inspection")
        if attempt < args.max_attempts:
            time.sleep(min(15 * attempt, 60))
    raise RuntimeError("Transport retry limit reached; checkpoints and cost reservations retained")


if __name__ == "__main__":
    main()

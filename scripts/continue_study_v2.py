"""Resumable authorized v2 stages, preserving failed judge diagnostics.

A failed semantic calibration is a reporting limitation, never a reason to
replace grades or tune against held-out scores. Main answer generation still
completes; report.py gates all quality/target conclusions on those diagnostics.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STAGES = ("reuse", "pilot", "pilot-grade", "forecast", "dev", "ablations", "history-off", "lock",
          "questions", "freeze", "test", "new50", "grade")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--start-stage", choices=STAGES, default=STAGES[0])
args = parser.parse_args()
for stage in STAGES[STAGES.index(args.start_stage):]:
    print("BEGIN " + stage, flush=True)
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/run_study_v2.py"), stage],
                   cwd=ROOT, check=True)
    from raglab.core import read_json
    checkpoint = read_json(ROOT / "outputs/study_v2/checkpoint_status.json")
    if checkpoint.get("status") != "complete":
        raise RuntimeError("Checkpoint requires attention: " + str(checkpoint))
    print("END " + stage, flush=True)

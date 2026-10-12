"""Read three real pages: prose, sample-size table, and KR-20/KR-21 formulas."""
from pathlib import Path
import json
import sys

from raglab.api import OpenRouter, APIError
from raglab.cli import setup
from raglab.core import read_json, read_jsonl, write_json
from raglab.ingest import vision_extract

sys.stdout.reconfigure(encoding="utf-8")
ROOT, config = setup(Path(__file__).resolve().parents[1])
pages = read_jsonl(ROOT / "data/prepared/pages.jsonl")
selected = [pages[0]["page_id"],
            next(p["page_id"] for p in pages if p["filename"].startswith("3 ") and p["pdf_page"] == 14),
            next(p["page_id"] for p in pages if p["filename"].startswith("5 ") and p["pdf_page"] == 21)]
client = OpenRouter(ROOT, config, "preparation-v1", "vision", read_json(ROOT / "data/prepared/manifest.json")["source_hash"])
planned = [p for p in pages if p["page_id"] in selected and (p.get("vision") is None or p.get("validation_error"))]
estimate = sum(client.estimate("vision", 32768 + len((ROOT / p["normalized_path"]).read_bytes()) + 5000, 12000) for p in planned)
print(f"Pilot planning estimate ${estimate:.3f}; persistent batch cap ${config.max_batch_usd:.2f}", flush=True)
try:
    result = vision_extract(ROOT, client, page_ids=selected)
    current = read_jsonl(ROOT / "data/prepared/pages.jsonl")
    failed = [p["page_id"] for p in current if p["page_id"] in selected and p.get("validation_error")]
    if failed:
        result["reprocessed"] = vision_extract(ROOT, client, page_ids=failed, reprocess=True)
except APIError as exc:
    write_json(ROOT / "outputs/pilot/vision.json", {"status": "api_error", "error": str(exc),
        "pages": selected, "human_review_complete": False, "usage": client.summary()})
    raise
summary = {"pages": selected, "result": result, "usage": client.summary(), "human_review_complete": False}
write_json(ROOT / "outputs/pilot/vision.json", summary)
print(json.dumps({k:v for k,v in summary.items() if k != "usage"} | {"usage": {k:v for k,v in summary["usage"].items() if k != "events"}}, ensure_ascii=False, indent=2))

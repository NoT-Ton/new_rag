"""Small paid connectivity probes; these are setup checks, never research comparisons."""
from pathlib import Path
import json
import sys
import numpy as np

from raglab.api import OpenRouter
from raglab.cli import setup
from raglab.core import FacetPlan, read_json, write_json
from raglab.retrieval import decompose

sys.stdout.reconfigure(encoding="utf-8")
ROOT, config = setup(Path(__file__).resolve().parents[1])
client = OpenRouter(ROOT, config, "preparation-v1", "model_probe",
                    read_json(ROOT / "data/prepared/manifest.json")["source_hash"])
query = "KR-20 และ KR-21 มีเงื่อนไขการใช้ต่างกันอย่างไร"
vectors = client.embed([query], query=True)
facets = decompose(query, client, config)
report = {"setup_check_only": True, "embedding_model": config.embedding_model,
    "dimensions": int(vectors.shape[1]), "norm": float(np.linalg.norm(vectors[0])),
    "answer_model": config.answer_model, "facets": facets, "usage": client.summary()}
write_json(ROOT / "outputs/pilot/models.json", report)
print(json.dumps({k:v for k,v in report.items() if k != "usage"} | {"usage": {k:v for k,v in report["usage"].items() if k != "events"}}, ensure_ascii=False, indent=2))

"""Read OpenRouter credit balance without exposing the API key or charging tokens."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.request

from raglab.cli import setup
from raglab.core import write_json


if __name__ == "__main__":
    root, _ = setup(Path(__file__).resolve().parents[1])
    request = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={
        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)["data"]
    result = {"checked_at": datetime.now(timezone.utc).isoformat(),
              "total_credits_usd": data["total_credits"], "total_usage_usd": data["total_usage"],
              "remaining_credits_usd": data["total_credits"]-data["total_usage"],
              "source": "OpenRouter credits API; read-only"}
    write_json(root / "outputs/preparation/credit_status.json", result)
    print(result)

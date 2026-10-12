"""Record only this project's dependency closure, excluding unrelated bundled tools."""
from pathlib import Path
import importlib.metadata as metadata
import json
import tomllib
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
requirements = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
pending = [Requirement(r) for r in requirements]
visited, packages = set(), {}
while pending:
    req = pending.pop()
    key = canonicalize_name(req.name)
    extras = tuple(sorted(req.extras))
    if (key, extras) in visited:
        continue
    visited.add((key, extras))
    dist = metadata.distribution(req.name)
    packages[key] = dist.version
    for child in dist.requires or []:
        dep = Requirement(child)
        if dep.marker is None or any(dep.marker.evaluate({"extra": extra}) for extra in ("", *extras)):
            pending.append(dep)
text = "# Resolved on Windows, Python 3.12; project dependencies only.\n"
text += "\n".join(f"{name}=={version}" for name, version in sorted(packages.items())) + "\n"
(ROOT / "requirements-lock.txt").write_text(text, encoding="utf-8")
runtime = ROOT / "data/runtime/postgres/conda-meta"
records = []
for path in sorted(runtime.glob("*.json")):
    record = json.loads(path.read_text(encoding="utf-8"))
    records.append({k: record.get(k) for k in ("name", "version", "build", "url", "sha256", "md5")})
(ROOT / "data/runtime/postgres-packages.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
print(f"Recorded {len(packages)} Python packages and {len(records)} PostgreSQL runtime packages")

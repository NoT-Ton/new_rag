"""Audit the exact staged blobs. Never display secret values or private text."""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ENV = {".env.example", ".env.vercel.example"}
FORBIDDEN_PARTS = {".git", ".venv", "node_modules", ".next", ".tmp", ".tools",
                   "__pycache__", ".npm-cache", "postgres", "jupyter-runtime",
                   ".vercel", ".playwright-browsers", ".ipynb_checkpoints"}
PATTERNS = {
    "provider-token": re.compile(r"sk-or-v1-[A-Fa-f0-9]{32,}|github_pat_[A-Za-z0-9_]{40,}|gh[pousr]_[A-Za-z0-9]{30,}"),
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "bearer-jwt": re.compile(r"eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}"),
    "personal-email": re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|hotmail|outlook|yahoo|live|kmutnb|kmitl|ku)\.(?:com|ac\.th|co\.th)", re.I),
    "local-user-path": re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+(?!Public[\\/]|USER[\\/]|<)[^\\/\s\"']+", re.I),
    "student-code-example": re.compile(r"(?<![\w.])65\d{11}(?![\w.])"),
}


def local_secrets() -> set[str]:
    values = set()
    for path in (ROOT / ".env", ROOT / "b0-chat/.env", ROOT / "b0-chat/.env.local"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            match = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
            if not match or not any(word in match[1] for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "DATABASE_URL")):
                continue
            value = match[2].strip().strip("\"'")
            if not value or "CHANGE_ME" in value or "YOUR-PASSWORD" in value or value == "fixture-key":
                continue
            if len(value) >= 8:
                values.add(value)
            if "DATABASE_URL" in match[1]:
                password = unquote(urlparse(value).password or "")
                if len(password) >= 8:
                    values.add(password)
    return values


def texts(data: bytes, path: str):
    if Path(path).suffix in {".docx", ".xlsx"}:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Corrupt Office archive")
            for member in archive.namelist():
                if member.endswith((".xml", ".rels")):
                    yield member, archive.read(member).decode("utf-8", errors="replace")
    else:
        yield "", data.decode("utf-8", errors="replace")


def main() -> None:
    secrets = local_secrets()
    files = [path for path in subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0") if path]
    findings, byte_count = [], 0
    for path in files:
        parts = Path(path).parts
        if any(part in FORBIDDEN_PARTS for part in parts) or (Path(path).name.startswith(".env") and Path(path).name not in ALLOWED_ENV):
            findings.append({"path": path, "reason": "excluded-file-in-index"})
        if parts[0] in {"data", "outputs", "output", "book", "b0-chat"}:
            findings.append({"path": path, "reason": "unreviewed-source-directory"})
        data = subprocess.check_output(["git", "show", ":" + path], cwd=ROOT)
        byte_count += len(data)
        if len(data) >= 50 * 1024 * 1024:
            findings.append({"path": path, "reason": "large-file-needs-splitting"})
        for member, text in texts(data, path):
            location = path + ("::" + member if member else "")
            if any(secret in text for secret in secrets):
                findings.append({"path": location, "reason": "exact-local-secret"})
            for reason, pattern in PATTERNS.items():
                if pattern.search(text):
                    findings.append({"path": location, "reason": reason})
            if path.startswith("research_artifacts/") and Path(path).suffix in {".json", ".jsonl", ".csv"}:
                if re.search(r'"(?:student_code|participant_id|browser_id|session_token)"\s*:\s*"[^"\s]+"', text):
                    findings.append({"path": location, "reason": "live-participant-data"})
                if re.search(r'"conversation_id"\s*:\s*"[a-fA-F0-9]{8}-[a-fA-F0-9-]{27,}"', text):
                    findings.append({"path": location, "reason": "live-conversation-uuid"})
        if Path(path).suffix == ".ipynb":
            notebook = json.loads(data)
            if any(cell.get("outputs") or cell.get("execution_count") is not None for cell in notebook.get("cells", [])):
                findings.append({"path": path, "reason": "notebook-output-or-execution-metadata"})

    verified_parts = 0
    for manifest in (ROOT / "research_artifacts").rglob("*.jsonl.parts/manifest.json"):
        info = json.loads(manifest.read_text(encoding="utf-8"))
        combined = hashlib.sha256()
        for part in info["parts"]:
            relative = (manifest.parent / part["file"]).relative_to(ROOT).as_posix()
            data = subprocess.check_output(["git", "show", ":" + relative], cwd=ROOT)
            if hashlib.sha256(data).hexdigest() != part["sha256"]:
                findings.append({"path": relative, "reason": "part-hash-mismatch"})
            combined.update(data)
            verified_parts += 1
        if combined.hexdigest() != info["source_sha256"]:
            findings.append({"path": manifest.relative_to(ROOT).as_posix(), "reason": "reconstruction-hash-mismatch"})
    report = {"files_checked": len(files), "mib": round(byte_count / 1048576, 2),
              "jsonl_parts_verified": verified_parts, "findings": findings,
              "status": "passed" if not findings else "failed"}
    (ROOT / ".tmp/upload-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    raise SystemExit(1 if findings else 0)


if __name__ == "__main__":
    main()

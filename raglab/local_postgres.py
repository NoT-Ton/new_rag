"""Project-local PostgreSQL lifecycle. Never touches the system PostgreSQL service."""
from __future__ import annotations

import os
import secrets
import socket
import subprocess
import tempfile
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

PORT = 55432
OWNER = "raglab_owner"


def _paths(root):
    return root / "data/runtime/postgres/Library/bin", root / "data/postgres"


def _run(root, name, *args, check=True):
    binary, _ = _paths(root)
    if not (binary / (name + ".exe")).exists():
        raise RuntimeError("Project PostgreSQL runtime missing; run scripts/install-local-postgres.ps1 first")
    env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ.get("PATH", "")}
    # Files avoid Windows postmaster inheriting a pipe and preventing communicate() from returning.
    with tempfile.TemporaryFile(mode="w+b", dir=root / "data/runtime") as output:
        result = subprocess.run([str(binary / (name + ".exe")), *map(str, args)],
            env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=output, timeout=45,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        output.seek(0)
        result.stdout = output.read().decode("utf-8", errors="replace")
        result.stderr = ""
    if check and result.returncode:
        raise RuntimeError(f"{name} failed: {result.stdout}\n{result.stderr}")
    return result


def _configure_env(root):
    from psycopg.conninfo import conninfo_to_dict
    path = root / ".env"
    values = dotenv_values(path) if path.exists() else {}
    url = values.get("DATABASE_URL", "") or ""
    if url and "CHANGE_ME" not in url:
        params = conninfo_to_dict(url)
        if (params.get("host"), params.get("port"), params.get("dbname"), params.get("user")) != ("127.0.0.1", str(PORT), "raglab", OWNER):
            raise ValueError("An existing DATABASE_URL targets another server. Project-local setup will not replace it.")
        password = params["password"]
    else:
        password = secrets.token_urlsafe(32)
        url = f"postgresql://{OWNER}:{password}@127.0.0.1:{PORT}/raglab"
        content = path.read_text(encoding="utf-8") if path.exists() else (root / ".env.example").read_text(encoding="utf-8")
        lines = content.splitlines()
        found = False
        for i, line in enumerate(lines):
            if line.startswith("DATABASE_URL="):
                lines[i] = "DATABASE_URL=" + url
                found = True
        if not found:
            lines.append("DATABASE_URL=" + url)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Keep credentials out of command-line arguments and notebook output.
    os.environ["DATABASE_URL"] = url
    load_dotenv(path, override=False)
    return password


def manage(root: Path, action: str):
    binary, data = _paths(root)
    if action == "status":
        result = _run(root, "pg_ctl", "-D", data, "status", check=False)
        return {"project_cluster_running": result.returncode == 0, "port": PORT, "data_directory": str(data)}
    if action == "setup":
        password = _configure_env(root)
        if not (data / "PG_VERSION").exists():
            if data.exists() and any(data.iterdir()):
                raise ValueError("Nonempty cluster directory without PG_VERSION; inspect it manually, no files were deleted")
            data.mkdir(parents=True, exist_ok=True)
            pwfile = root / "data/runtime/init-password.txt"
            try:
                pwfile.write_text(password, encoding="utf-8")
                _run(root, "initdb", "-D", data, "-U", OWNER, "--encoding=UTF8", "--locale=C",
                     "--auth=scram-sha-256", "--pwfile", pwfile)
            finally:
                pwfile.unlink(missing_ok=True)
            with (data / "postgresql.conf").open("a", encoding="utf-8") as stream:
                stream.write(f"\n# Thai RAG project-local instance\nport = {PORT}\nlisten_addresses = '127.0.0.1'\n")
        manage(root, "start")
        from .database import initialize
        return initialize(root)
    if not (data / "PG_VERSION").exists():
        raise RuntimeError("Cluster missing; run raglab local-db setup first")
    status = _run(root, "pg_ctl", "-D", data, "status", check=False)
    if action == "start" and status.returncode != 0:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", PORT)) == 0:
                raise RuntimeError(f"Port {PORT} is already occupied by another process; it was not stopped")
        _run(root, "pg_ctl", "-D", data, "-l", data / "server.log", "-w", "-t", "30", "start")
    elif action == "stop" and status.returncode == 0:
        _run(root, "pg_ctl", "-D", data, "-w", "-t", "30", "-m", "fast", "stop")
    return {"action": action, "port": PORT, "data_directory": str(data)}

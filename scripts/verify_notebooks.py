"""Validate and execute notebooks with their default paid-API switches disabled."""
from pathlib import Path
import os
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
os.environ["IPYTHONDIR"] = str(ROOT / "data/ipython")
os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / "data/jupyter-runtime")
output = ROOT / "outputs/verification"
output.mkdir(parents=True, exist_ok=True)
for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    client = NotebookClient(nb, timeout=240, kernel_name="thai-rag-lab",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbformat.write(nb, output / path.name)
    print(f"PASS {path.name}", flush=True)

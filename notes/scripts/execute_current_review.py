"""Execute the review notebook with the current Python, avoiding stale kernelspecs."""

import json
import os
import pathlib
import sys
import tempfile

import nbformat
from nbclient import NotebookClient

root = pathlib.Path(__file__).resolve().parents[2]
path = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else root / "docs/reviews/groggy_current_implementation.ipynb"
with tempfile.TemporaryDirectory() as temporary:
    spec = pathlib.Path(temporary) / "kernels/groggy-review"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Groggy review",
                "language": "python",
            }
        )
    )
    os.environ["JUPYTER_PATH"] = temporary
    notebook = nbformat.read(path, as_version=4)
    notebook.metadata.kernelspec = {
        "display_name": "Groggy review",
        "language": "python",
        "name": "groggy-review",
    }
    try:
        NotebookClient(
            notebook,
            timeout=120,
            kernel_name="groggy-review",
            resources={"metadata": {"path": str(root)}},
        ).execute()
    except Exception:
        for index, cell in enumerate(notebook.cells):
            for output in cell.get("outputs", []):
                if output.output_type == "error":
                    print(f"FAILED CELL {index}\n{cell.source}\n{output.ename}: {output.evalue}")
        raise
    nbformat.write(notebook, path)
    print("Executed", sum(c.cell_type == "code" for c in notebook.cells), "code cells")

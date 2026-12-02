"""Read test oracle cells from a checkout or its source-extract distribution."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_notebook_cells(notebook_name: str) -> dict[int, str]:
    """Return code cells keyed by their zero-based position in the notebook."""
    notebook = ROOT / notebook_name
    if notebook.is_file():
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        return {
            index: "".join(cell["source"])
            for index, cell in enumerate(cells)
            if cell["cell_type"] == "code"
        }

    # The standalone refactor ZIP ships source extracts, not the notebooks.
    source = (ROOT / "source_reference" / "dacon_TC_actual_code.txt").read_text(
        encoding="utf-8"
    )
    section = source.split(f"=== NOTEBOOK: {notebook_name} ===", 1)[1]
    section = section.split("=== NOTEBOOK:", 1)[0]
    blocks = re.split(r"# --- Cell (\d+) ---\n", section)
    return {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}

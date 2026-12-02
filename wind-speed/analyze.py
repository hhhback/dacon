"""Export the input inspection and target plots present in Final.ipynb."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from wind_speed.cli import analyze_main

if __name__ == "__main__":
    raise SystemExit(analyze_main())

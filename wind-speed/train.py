"""Train wind-speed stacking models using caller-provided filesystem paths."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from wind_speed.cli import train_main

if __name__ == "__main__":
    raise SystemExit(train_main())

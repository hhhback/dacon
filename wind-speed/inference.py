"""Generate a submission from a saved wind-speed stacking artifact."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from wind_speed.cli import inference_main

if __name__ == "__main__":
    raise SystemExit(inference_main())

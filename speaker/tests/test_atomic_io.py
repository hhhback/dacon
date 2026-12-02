"""Exercise rollback and exclusive publication with real filesystem writes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.io_utils import staged_output_dir, write_csv_exclusive


class AtomicOutputTests(unittest.TestCase):
    """Failed serialization must not publish partial data or destroy old bytes."""

    def test_preprocessing_failure_rolls_back_staging_and_preserves_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.csv"
            source.write_bytes(b"ID,Target\na,joy\n")
            original = source.read_bytes()
            output = root / "processed"
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                with staged_output_dir(output, (source,)) as staging:
                    (staging / "train.csv").write_text("partial content", encoding="utf-8")
                    raise RuntimeError("simulated disk/write failure")
            self.assertFalse(output.exists())
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(list(root.glob(".processed.building-*")))

    def test_csv_is_complete_exclusive_and_never_publishes_a_failed_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = pd.DataFrame({"ID": ["001", "NA"], "Target": ["기쁨", "anger"]})
            output = root / "submission.csv"
            write_csv_exclusive(frame, output)
            original = output.read_bytes()
            actual = pd.read_csv(output, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            pd.testing.assert_frame_equal(frame, actual)
            with self.assertRaises(FileExistsError):
                write_csv_exclusive(frame.assign(Target="changed"), output)
            self.assertEqual(output.read_bytes(), original)

            failed = root / "failed.csv"
            with patch.object(pd.DataFrame, "to_csv", side_effect=RuntimeError("simulated write failure")):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    write_csv_exclusive(frame, failed)
            self.assertFalse(failed.exists())
            self.assertFalse(list(root.glob(".*.tmp")))


if __name__ == "__main__":
    unittest.main()

"""Dependency-free validation of runtime options before optional ML imports."""

from __future__ import annotations

import unittest
from argparse import Namespace

from src.utils import seed_everything
from train import _model_source


class RuntimeOptionTests(unittest.TestCase):
    """Invalid options fail clearly even on preprocessing-only installations."""

    def test_invalid_seed_fails_before_torch_import(self) -> None:
        for seed in (True, -1, 2**32, 1.0, "1011", None):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                seed_everything(seed)

    def test_determinism_option_must_be_boolean(self) -> None:
        for deterministic in (1, 0, "false", None):
            with self.subTest(deterministic=deterministic), self.assertRaisesRegex(ValueError, "boolean"):
                seed_everything(1011, deterministic=deterministic)

    def test_changing_model_does_not_reuse_a_different_repository_revision(self) -> None:
        preprocessing = {"pretrained_model": "example/original-model", "revision": "original-commit"}
        cases = (
            (None, None, ("example/original-model", "original-commit")),
            ("example/original-model", None, ("example/original-model", "original-commit")),
            ("example/new-model", None, ("example/new-model", None)),
            ("example/new-model", "new-commit", ("example/new-model", "new-commit")),
        )
        for model, revision, expected in cases:
            with self.subTest(model=model, revision=revision):
                self.assertEqual(_model_source(Namespace(pretrained_model=model, revision=revision), preprocessing), expected)

    def test_empty_model_override_is_not_silently_ignored(self) -> None:
        with self.assertRaisesRegex(ValueError, "nonempty"):
            _model_source(
                Namespace(pretrained_model="", revision=None),
                {"pretrained_model": "example/original-model", "revision": None},
            )


if __name__ == "__main__":
    unittest.main()

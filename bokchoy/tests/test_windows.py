"""Check source-equivalent window values, tails and channel ordering."""

from __future__ import annotations

import unittest

import numpy as np

from src.windows import make_windows


class WindowTests(unittest.TestCase):
    def test_notebook_width_five_matches_literal_original(self) -> None:
        values = np.arange(8 * 3 * 2, dtype=float).reshape(8, 3, 2)
        width, features, time_steps = 5, 2, 3
        original = np.hstack([
            values[i: 1 + len(values) + i - width] for i in range(width)
        ]).reshape(-1, time_steps, features * width)
        final_set = original[-1][:, features:]
        a, b, c, d = [final_set[:, i * features: (i + 1) * features] for i in range(4)]
        remainder = np.concatenate([
            np.concatenate([a, a, b, c, d], axis=1),
            np.concatenate([b, b, b, c, d], axis=1),
            np.concatenate([c, c, c, c, d], axis=1),
            np.concatenate([d, d, d, d, d], axis=1),
        ], axis=0).reshape(-1, time_steps, features * width)
        expected = np.concatenate([original, remainder], axis=0)
        np.testing.assert_array_equal(make_windows(values, width=5), expected)
        np.testing.assert_array_equal(
            make_windows(values, width=5, output_2d=True), expected.reshape(8, 3, 2, 5),
        )
        self.assertFalse(np.array_equal(expected, make_windows(values, width=5, layout="channels")))

    def test_channel_layout_preserves_matching_minutes_and_last_day_tail(self) -> None:
        values = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
        actual = make_windows(values, width=3, layout="channels", output_2d=True)
        self.assertEqual(actual.shape, (4, 2, 3, 3))
        for day in range(4):
            for offset in range(3):
                np.testing.assert_array_equal(actual[day, :, :, offset], values[min(day + offset, 3)])
        flattened = make_windows(values, width=3, layout="channels")
        for feature in range(3):
            for offset in range(3):
                np.testing.assert_array_equal(flattened[:, :, feature * 3 + offset], actual[:, :, feature, offset])
        self.assertEqual(actual.dtype, values.dtype)

    def test_width_one_is_identity_and_no_input_is_mutated(self) -> None:
        values = np.arange(12).reshape(2, 2, 3)
        snapshot = values.copy()
        np.testing.assert_array_equal(make_windows(values), values)
        np.testing.assert_array_equal(make_windows(values, output_2d=True), values[..., None])
        make_windows(values, width=2)
        make_windows(values, width=2, layout="channels")
        np.testing.assert_array_equal(values, snapshot)

    def test_generalized_width_preserves_sample_count(self) -> None:
        values = np.arange(7 * 3 * 2).reshape(7, 3, 2)
        for width in (2, 3, 7):
            with self.subTest(width=width):
                self.assertEqual(make_windows(values, width).shape, (7, 3, 2 * width))

    def test_invalid_inputs_fail_without_silent_padding(self) -> None:
        values = np.ones((2, 3, 4))
        for width in (0, -1, 3, True, 1.5):
            for layout in ("notebook", "channels"):
                with self.subTest(width=width, layout=layout), self.assertRaises(ValueError):
                    make_windows(values, width=width, layout=layout)
        for invalid in (np.ones((2, 3)), np.ones((0, 3, 4)), np.full((2, 3, 4), np.nan), np.full((2, 3, 4), np.inf)):
            with self.assertRaises(ValueError):
                make_windows(invalid)
        with self.assertRaises(ValueError):
            make_windows(values, layout="implicit")
        with self.assertRaises(ValueError):
            make_windows(values, output_2d="yes")


if __name__ == "__main__":
    unittest.main()

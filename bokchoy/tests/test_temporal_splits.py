"""Regression checks for calendar-grouped, purged expanding splits."""

import unittest

import numpy as np
import pandas as pd

from src.splitting import expanding_date_splits


class TemporalSplitTests(unittest.TestCase):
    def test_same_date_cases_stay_together_and_warmup_is_unscored(self):
        dates = pd.date_range("2024-01-01", periods=12).repeat(2)
        order = np.random.default_rng(71).permutation(len(dates))
        dates = dates.take(order)
        folds = expanding_date_splits(dates, n_splits=3)
        coverage = np.zeros(len(dates), dtype=int)
        for train, validation in folds:
            self.assertLess(dates.take(train).max(), dates.take(validation).min())
            coverage[validation] += 1
            for day in dates.unique():
                indices = np.flatnonzero(dates == day)
                self.assertTrue(set(indices) <= set(validation) or not set(indices) & set(validation))
                self.assertFalse(set(indices) & set(train) and set(indices) & set(validation))
        self.assertEqual(int(np.sum(coverage == 0)), 6)
        self.assertTrue(np.all(coverage <= 1))

    def test_intraday_timestamps_cannot_split_one_calendar_day(self):
        dates = [day + offset for day in pd.date_range("2024-01-01", periods=6)
                 for offset in (pd.Timedelta(0), pd.Timedelta(hours=14))]
        for train, validation in expanding_date_splits(dates, n_splits=2):
            train_days = {pd.Timestamp(dates[i]).normalize() for i in train}
            val_days = {pd.Timestamp(dates[i]).normalize() for i in validation}
            self.assertTrue(train_days.isdisjoint(val_days))

    def test_day_gap_and_feature_overlap_are_independent_checks(self):
        dates = pd.date_range("2024-01-01", periods=24)
        starts = dates - pd.Timedelta(days=4)
        ends = dates - pd.Timedelta(minutes=1)
        unpurged = expanding_date_splits(dates, 3, 1, starts, ends, False)
        purged = expanding_date_splits(dates, 3, 1, starts, ends, True)
        for (raw_train, validation), (train, same_validation) in zip(unpurged, purged):
            np.testing.assert_array_equal(validation, same_validation)
            self.assertLess(len(train), len(raw_train))
            self.assertLess(dates.take(train).max(), dates.take(validation).min() - pd.Timedelta(days=1))
            self.assertLess(ends.take(train).max(), starts.take(validation).min() - pd.Timedelta(days=1))

    def test_intervals_reject_future_sources_misalignment_and_missing_halves(self):
        dates = pd.date_range("2024-01-01", periods=8)
        starts, ends = dates - pd.Timedelta(days=1), dates - pd.Timedelta(seconds=1)
        failures = [
            {"source_start": starts},
            {"source_start": starts[:-1], "source_end": ends},
            {"source_start": ends, "source_end": starts},
            {"source_start": starts, "source_end": dates},
        ]
        for kwargs in failures:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                expanding_date_splits(dates, n_splits=2, **kwargs)

    def test_multiday_horizon_labels_are_available_at_forecast_origin_without_purge(self):
        dates = pd.date_range("2024-01-01", periods=24)
        starts = dates - pd.Timedelta(days=3)
        ends = dates - pd.Timedelta(days=2, minutes=1)
        folds = expanding_date_splits(dates, 3, 0, starts, ends, False)
        for train, validation in folds:
            self.assertLess(dates.take(train).max(), ends.take(validation).min())
            impossible = np.flatnonzero((dates < dates.take(validation).min()) &
                                       (dates >= ends.take(validation).min()))
            self.assertGreater(len(impossible), 0)
            self.assertTrue(set(train).isdisjoint(impossible))

    def test_invalid_types_nat_timezone_and_too_little_history_fail(self):
        cases = [[], [1, 2, 3, 4], ["2024-01-01", pd.NaT, "2024-01-03"],
                 ["2024-01-01", "not-a-date", "2024-01-03"],
                 [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02", tz="UTC")]]
        for dates in cases:
            with self.subTest(dates=dates), self.assertRaises(ValueError):
                expanding_date_splits(dates, n_splits=1)
        dates = pd.date_range("2024-01-01", periods=8)
        for kwargs in ({"n_splits": True}, {"n_splits": 0}, {"n_splits": 2.5},
                       {"gap_days": -1}, {"gap_days": True}, {"purge_overlapping_features": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                expanding_date_splits(dates, **kwargs)
        with self.assertRaisesRegex(ValueError, "unique target dates"):
            expanding_date_splits(dates[:3], n_splits=3)
        with self.assertRaisesRegex(ValueError, "empty after gap/purge"):
            expanding_date_splits(dates, n_splits=3, gap_days=20)

    def test_timezone_aware_dates_are_supported_when_consistent(self):
        dates = pd.date_range("2024-01-01", periods=12, tz="Asia/Seoul")
        starts, ends = dates - pd.Timedelta(days=1), dates - pd.Timedelta(seconds=1)
        folds = expanding_date_splits(dates, 3, source_start=starts, source_end=ends)
        self.assertEqual(len(folds), 3)
        for train, validation in folds:
            self.assertLess(dates.take(train).max(), dates.take(validation).min())


if __name__ == "__main__":
    unittest.main()

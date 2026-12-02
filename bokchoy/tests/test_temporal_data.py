"""Adversarial date alignment and train-only causal preprocessing checks."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import make_config
from src.data import RawCase
from src.preprocessing import FEATURE_COLUMNS
from src.temporal_data import TemporalPreprocessor, build_daily_samples


def temporal_config(experiment: str = "dl", **overrides):
    values = {"protocol": "temporal", "samples_per_day": 4, "sample_period_minutes": 360,
              "row_offsets": {}, "excluded_dates": {}, "scaler": "none", "feature_policy": "numeric"}
    values.update(overrides)
    return make_config(experiment, values)


def temporal_case(case_id: str = "CASE_01", days: int = 4, *, canonical: bool = False, training: bool = True):
    dates = pd.date_range("2022-01-01", periods=days, freq="D")
    stamps = pd.DatetimeIndex([time for day in dates for time in pd.date_range(day, periods=4, freq="360min")])
    if canonical:
        values = {name: np.arange(1, len(stamps) + 1, dtype=float) + i / 100
                  for i, name in enumerate(FEATURE_COLUMNS[1:])}
    else:
        values = {"sensor": np.arange(1, len(stamps) + 1, dtype=float), "second": np.arange(len(stamps), dtype=float) / 10}
    frame = pd.DataFrame({"시간": stamps, **values})
    template = pd.DataFrame({"시간": dates + pd.Timedelta(days=1), "rate": np.linspace(.1, .4, days)})
    return RawCase(case_id, frame, template, training)


class TemporalBuilderTests(unittest.TestCase):
    def test_case_iterator_is_consumed_once_and_empty_iterators_fail(self):
        class Once:
            calls = 0
            def __iter__(self):
                self.calls += 1
                if self.calls > 1:
                    raise AssertionError("Input iterator was consumed more than once")
                yield temporal_case("A", days=2)
                yield temporal_case("B", days=2)
        source = Once()
        self.assertEqual(len(build_daily_samples(source, temporal_config())), 4)
        self.assertEqual(source.calls, 1)
        with self.assertRaisesRegex(ValueError, "No cases"):
            build_daily_samples(iter(()), temporal_config())

    def test_exact_grid_rejects_subminute_replacement_and_partial_day(self):
        for bad in (pd.Timestamp("2022-01-01 18:00:30"), pd.Timestamp("2022-01-01 17:59:00")):
            case = temporal_case(days=1)
            case.frame.loc[3, "시간"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "grid"):
                build_daily_samples([case], temporal_config())
        case = temporal_case(days=1)
        case.frame = case.frame.iloc[1:].copy()
        with self.assertRaisesRegex(ValueError, "grid"):
            build_daily_samples([case], temporal_config())

    def test_equal_row_counts_do_not_allow_wrong_target_dates(self):
        case = temporal_case()
        case.template["시간"] += pd.Timedelta(days=30)
        with self.assertRaisesRegex(ValueError, "no aligned sensor day"):
            build_daily_samples([case], temporal_config())

    def test_history_days_keep_no_target_and_global_order_is_chronological(self):
        a, b = temporal_case("B", days=3), temporal_case("A", days=3)
        a.template = a.template.iloc[1:].reset_index(drop=True)
        samples = build_daily_samples([a, b], temporal_config())
        self.assertEqual([sample.index for sample in samples], list(range(6)))
        self.assertEqual([(sample.target_time, sample.case_id) for sample in samples],
                         sorted((sample.target_time, sample.case_id) for sample in samples))
        history = next(s for s in samples if s.case_id == "B" and s.source_start.day == 1)
        self.assertIsNone(history.row_index)
        self.assertIsNone(history.y)
        labelled = [s for s in samples if s.case_id == "B" and s.row_index is not None]
        self.assertEqual([s.row_index for s in labelled], [0, 1])
        self.assertTrue(all(s.source_end < s.target_time for s in samples))

    def test_nonconsecutive_observation_dates_are_rejected(self):
        case = temporal_case(days=3)
        case.frame = case.frame[case.frame["시간"].dt.day != 2].copy()
        case.template = case.template.iloc[[0, 2]].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            build_daily_samples([case], temporal_config())

    def test_forecast_horizon_is_explicit(self):
        case = temporal_case(days=2)
        case.template["시간"] += pd.Timedelta(days=2)
        samples = build_daily_samples([case], temporal_config(forecast_horizon_days=3))
        self.assertTrue(all(s.target_time.normalize() - s.source_start.normalize() == pd.Timedelta(days=3) for s in samples))

    def test_canonical_schema_requires_explicit_positional_opt_in(self):
        case = temporal_case(canonical=True)
        expected = build_daily_samples([case], temporal_config("baseline"))[0].frame
        case.frame.columns = [f"alternate_{index}" for index in range(38)]
        with self.assertRaisesRegex(ValueError, "positional"):
            build_daily_samples([case], temporal_config("baseline"))
        accepted = build_daily_samples([case], temporal_config("baseline", allow_positional_schema=True))[0].frame
        pd.testing.assert_frame_equal(accepted, expected)

    def test_rank_features_do_not_reset_when_selecting_later_samples(self):
        samples = build_daily_samples([temporal_case()], temporal_config("y_log"))
        self.assertEqual(samples[2].frame["day_time_feature"].iloc[0], 3)
        np.testing.assert_array_equal(samples[2].frame["min_time_feature"], [9, 10, 11, 12])
        processor = TemporalPreprocessor(temporal_config("y_log", input_iqr=None)).fit(samples[:2])
        transformed = processor.transform(samples[2:])
        index = processor.feature_names_.index("day_time_feature")
        np.testing.assert_array_equal(transformed[:, :, index], [[3] * 4, [4] * 4])

    def test_weather_uses_observed_day_and_explicit_lag(self):
        case = temporal_case(days=2, canonical=True)
        weather = pd.DataFrame({"weather_temperature": [5., 10., 20., 999.]},
                               index=pd.date_range("2021-12-31", periods=4, freq="D"))
        current = build_daily_samples([case], temporal_config("sliding_weather"), weather)
        lagged = build_daily_samples([case], temporal_config("sliding_weather", weather_lag_days=1), weather)
        self.assertEqual([s.frame["weather_temperature"].iloc[0] for s in current], [10., 20.])
        self.assertEqual([s.frame["weather_temperature"].iloc[0] for s in lagged], [5., 10.])
        self.assertEqual(current[0].source_end, pd.Timestamp("2022-01-02") - pd.Timedelta(nanoseconds=1))
        self.assertEqual(lagged[0].source_start, pd.Timestamp("2021-12-31"))
        self.assertEqual(lagged[0].target_time, pd.Timestamp("2022-01-02"))
        self.assertEqual(lagged[0].frame.index[0], pd.Timestamp("2022-01-01"))
        future_only = weather.loc[[pd.Timestamp("2022-01-03")]]
        with self.assertRaisesRegex(ValueError, "missing observed date"):
            build_daily_samples([case], temporal_config("sliding_weather"), future_only)

    def test_rate_column_and_infinity_are_rejected_before_preprocessing(self):
        case = temporal_case()
        case.frame["rate"] = 0.2
        with self.assertRaisesRegex(ValueError, "reserved target"):
            build_daily_samples([case], temporal_config())
        case.frame = case.frame.drop(columns="rate")
        case.frame.loc[0, "sensor"] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            build_daily_samples([case], temporal_config())


class TemporalFitTests(unittest.TestCase):
    def test_scaler_and_medians_only_fit_supplied_training_period(self):
        cfg = temporal_config(scaler="standard")
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        matrix = np.concatenate([s.frame[processor.feature_names_].to_numpy() for s in samples[:2]])
        reference = StandardScaler().fit(matrix)
        np.testing.assert_allclose(processor.scaler_.mean_, reference.mean_)
        original = processor.scaler_.mean_.copy()
        samples[3].frame["sensor"] = 1e10
        processor.transform(samples)
        np.testing.assert_array_equal(processor.scaler_.mean_, original)
        self.assertEqual(processor.medians_["sensor"], 4.5)

    def test_future_values_cannot_change_earlier_transformed_observations(self):
        cfg = temporal_config(input_iqr=3.0)
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        samples[2].frame["sensor"] = np.nan
        earlier = processor.transform(samples[:3])
        changed = copy.deepcopy(samples)
        changed[3].frame["sensor"] = 1e12
        np.testing.assert_array_equal(processor.transform(changed)[:3], earlier)
        feature = processor.feature_names_.index("sensor")
        np.testing.assert_array_equal(earlier[2, :, feature], [8.] * 4)

    def test_leading_missing_values_use_train_median_without_cross_case_fill(self):
        cfg = temporal_config()
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        unknown = copy.deepcopy(samples[2])
        unknown.case_id = "NEW_CASE"
        unknown.frame["sensor"] = np.nan
        transformed = processor.transform([unknown])
        feature = processor.feature_names_.index("sensor")
        np.testing.assert_array_equal(transformed[0, :, feature], [4.5] * 4)

    def test_iqr_bounds_are_reused_for_validation_without_reestimation(self):
        cfg = temporal_config(input_iqr=1.5)
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        saved = (dict(processor.lower_bounds_), dict(processor.upper_bounds_))
        samples[2].frame["sensor"] = [1e8] * 4
        output = processor.transform(samples[:3])
        feature = processor.feature_names_.index("sensor")
        np.testing.assert_array_equal(output[2, :, feature], [8] * 4)
        self.assertEqual((processor.lower_bounds_, processor.upper_bounds_), saved)

    def test_labels_and_validation_only_features_do_not_change_fit(self):
        cfg = temporal_config()
        samples = build_daily_samples([temporal_case()], cfg)
        changed = copy.deepcopy(samples[:2])
        for sample in changed:
            sample.y = 1e99
        first = TemporalPreprocessor(cfg).fit(samples[:2])
        second = TemporalPreprocessor(cfg).fit(changed)
        self.assertEqual(first.medians_, second.medians_)
        samples[3].frame["future_only"] = 999.0
        np.testing.assert_array_equal(first.transform(samples), second.transform(samples))
        self.assertNotIn("future_only", first.feature_names_)

    def test_missing_fitted_schema_fails_and_new_columns_are_ignored(self):
        cfg = temporal_config()
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        samples[2].frame = samples[2].frame.drop(columns="sensor")
        with self.assertRaisesRegex(ValueError, "missing fitted temporal"):
            processor.transform(samples[2:])

    def test_exact_columnwise_robust_scaling_matches_sklearn(self):
        cfg = temporal_config(scaler="robust")
        samples = build_daily_samples([temporal_case()], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:3])
        train = np.concatenate([s.frame[processor.feature_names_].to_numpy() for s in samples[:3]])
        reference = RobustScaler().fit(train)
        expected = reference.transform(samples[3].frame[processor.feature_names_].to_numpy())
        np.testing.assert_allclose(processor.transform(samples[3:])[0], expected, atol=1e-6)

    def test_tutorial_median_and_flow_mean_remain_distinct(self):
        case = temporal_case(canonical=True)
        case.frame.loc[:3, "내부온도관측치"] = [0., 0., 0., 20.]
        tutorial_cfg = temporal_config("tutorial")
        tutorial_samples = build_daily_samples([case], tutorial_cfg)
        tutorial = TemporalPreprocessor(tutorial_cfg).fit(tutorial_samples[:2])
        result = tutorial.transform(tutorial_samples)
        self.assertEqual(result[0, tutorial.feature_names_.index("내부온도관측치")], 0.)
        flow_cfg = temporal_config("flow_stacking", input_iqr=None)
        flow_samples = build_daily_samples([case], flow_cfg)
        flow = TemporalPreprocessor(flow_cfg).fit(flow_samples[:2])
        result = flow.transform(flow_samples)
        self.assertEqual(result[0, flow.feature_names_.index("내부온도관측치")], 5.)

    def test_constant_mask_is_fitted_on_training_observations(self):
        cfg = temporal_config("flow_stacking", input_iqr=None)
        case = temporal_case()
        case.frame.loc[:7, "sensor"] = 7.
        samples = build_daily_samples([case], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        self.assertIn("sensor", processor.constant_columns_)
        self.assertNotIn("sensor", processor.feature_names_)
        processor.transform(samples[2:])
        self.assertNotIn("sensor", processor.feature_names_)

    def test_float32_overflow_and_all_missing_train_columns_are_errors(self):
        cfg = temporal_config()
        samples = build_daily_samples([temporal_case()], cfg)
        for sample in samples:
            sample.frame["sensor"] = 1e40
        processor = TemporalPreprocessor(cfg).fit(samples[:2])
        with self.assertRaisesRegex(ValueError, "float32 range"):
            processor.transform(samples)
        for sample in samples:
            sample.frame["sensor"] = np.nan
        with self.assertRaisesRegex(ValueError, "All training observations are missing"):
            TemporalPreprocessor(cfg).fit(samples[:2])

    def test_tensor_budget_is_checked_before_allocating_dense_output(self):
        cfg = make_config("dl", {"protocol": "temporal", "max_tensor_mb": 1, "scaler": "none",
                                 "feature_policy": "numeric", "excluded_dates": {}, "row_offsets": {}})
        stamps = pd.date_range("2022-01-01", periods=1440, freq="min")
        frame = pd.DataFrame(np.ones((1440, 200)), columns=[f"sensor_{i}" for i in range(200)])
        frame.insert(0, "시간", stamps)
        case = RawCase("CASE", frame, pd.DataFrame({"시간": ["2022-01-02"], "rate": [.1]}), True)
        samples = build_daily_samples([case], cfg)
        processor = TemporalPreprocessor(cfg).fit(samples)
        with self.assertRaisesRegex(ValueError, "max_tensor_mb"):
            processor.transform(samples)


if __name__ == "__main__":
    unittest.main()

"""Check source feature math, schema persistence, and case/date boundaries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import make_config as _make_config
from src.data import RawCase
from src.preprocessing import FEATURE_COLUMNS, SensorPreprocessor, TensorScaler, load_weather


def make_config(experiment="dl", overrides=None):
    """Keep v1 regression fixtures explicitly on the legacy protocol."""
    return _make_config(experiment, {"protocol": "legacy", **(overrides or {})})


def times_for_days(days: list[str], samples: int = 4) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([time for day in days for time in pd.date_range(day, periods=samples, freq="min")])


def canonical_case(case_id: str = "CASE_01", days: list[str] | None = None, samples: int = 4, training: bool = True) -> RawCase:
    days = ["2022-01-01", "2022-01-02"] if days is None else days
    times = times_for_days(days, samples)
    values = {name: np.arange(len(times), dtype=float) + number / 100 for number, name in enumerate(FEATURE_COLUMNS[1:])}
    frame = pd.DataFrame({"시간": times, **values})
    template = pd.DataFrame({"시간": pd.DatetimeIndex(days) + pd.Timedelta(days=1), "rate": np.arange(len(days), dtype=float) / 10})
    return RawCase(case_id, frame, template, training)


def sensor_case(case_id: str = "CASE_01", days: list[str] | None = None, samples: int = 4, training: bool = True) -> RawCase:
    days = ["2022-01-01", "2022-01-02"] if days is None else days
    times = times_for_days(days, samples)
    frame = pd.DataFrame({
        "시간": times,
        "sensor_float": np.arange(len(times), dtype=float),
        "sensor_int": np.arange(len(times), dtype=int),
        "내부유동팬상태": np.ones(len(times), dtype=float),
    })
    template = pd.DataFrame({"시간": pd.DatetimeIndex(days) + pd.Timedelta(days=1), "rate": np.arange(len(days), dtype=float) / 10})
    return RawCase(case_id, frame, template, training)


class PreprocessorTests(unittest.TestCase):
    def test_canonical_38_column_schema_and_named_header_reordering(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 38)
        original = canonical_case()
        cfg = make_config("baseline", {"samples_per_day": 4, "allow_positional_schema": True})
        fitted = SensorPreprocessor(cfg)
        expected = fitted.fit_transform([original])[0]
        self.assertEqual(expected.X.shape, (2, 4, 32))
        permuted = RawCase("TEST_01", original.frame[original.frame.columns[::-1]], original.template, False)
        np.testing.assert_array_equal(fitted.transform([permuted])[0].X, expected.X)
        alternate = original.frame.copy()
        alternate.columns = [f"alternate_{i}" for i in range(38)]
        alternate_case = RawCase("TEST_02", alternate, original.template, False)
        np.testing.assert_array_equal(fitted.transform([alternate_case])[0].X, expected.X)
        invalid = RawCase("TEST_BAD", original.frame.iloc[:, :-1], original.template, False)
        with self.assertRaisesRegex(ValueError, "38 columns"):
            fitted.transform([invalid])

    def test_tutorial_daily_median_plus_one_day_keeps_year_boundaries(self) -> None:
        case = canonical_case(days=["2021-12-31", "2022-01-01", "2022-12-31"], samples=2)
        case.frame["내부온도관측치"] = [0.0, 4.0, 10.0, 30.0, 100.0, 140.0]
        processor = SensorPreprocessor(make_config("tutorial"))
        result = processor.fit_transform([case])[0]
        temperature = processor.feature_names_.index("내부온도관측치")
        elapsed = processor.feature_names_.index("time")
        np.testing.assert_array_equal(result.X[:, temperature], [2.0, 20.0, 120.0])
        np.testing.assert_array_equal(result.X[:, elapsed], [0, 1, 2])
        np.testing.assert_array_equal(result.y, [0.0, 0.1, 0.2])
        self.assertNotIn("외부온도관측치", processor.feature_names_)
        self.assertNotIn("펌프상태", processor.feature_names_)

    def test_tutorial_aligns_to_requested_target_dates_not_input_row_count(self) -> None:
        case = canonical_case(days=["2022-01-01", "2022-01-02", "2022-01-03"])
        case.frame["내부온도관측치"] = np.repeat([10.0, 20.0, 30.0], 4)
        case.template = case.template.iloc[[1, 2]].reset_index(drop=True)
        processor = SensorPreprocessor(make_config("tutorial"))
        prepared = processor.fit_transform([case])[0]
        column = processor.feature_names_.index("내부온도관측치")
        np.testing.assert_array_equal(prepared.X[:, column], [20.0, 30.0])
        case.template.loc[0, "시간"] = pd.Timestamp("2022-02-01")
        with self.assertRaisesRegex(ValueError, "no sensor day"):
            processor.transform([case])

    def test_common_schema_uses_train_dtypes_and_saved_order_at_inference(self) -> None:
        one, two = sensor_case("CASE_01"), sensor_case("CASE_02")
        one.frame["mixed"] = np.arange(8, dtype=int)
        two.frame["mixed"] = np.arange(8, dtype=float)
        one.frame["only_one_case"] = 5.0
        processor = SensorPreprocessor(make_config("dl", {"samples_per_day": 4}))
        result = processor.fit_transform([one, two])
        self.assertEqual(processor.feature_names_, ["mixed", "sensor_float"])
        self.assertEqual(result[0].X.shape, (2, 4, 2))
        test = sensor_case("TEST_01", training=False)
        test.frame["sensor_float"] = np.arange(8, dtype=int)
        test.frame["mixed"] = np.arange(8, dtype=int) + 10
        test.frame["new_test_only_float"] = 999.0
        test.frame = test.frame[test.frame.columns[::-1]]
        prepared = processor.transform([test])[0]
        self.assertIsNone(prepared.y)
        np.testing.assert_array_equal(prepared.X[:, :, 0], np.arange(8).reshape(2, 4) + 10)
        np.testing.assert_array_equal(prepared.X[:, :, 1], np.arange(8).reshape(2, 4))
        test.frame = test.frame.drop(columns="mixed")
        with self.assertRaisesRegex(ValueError, "missing saved sensor"):
            processor.transform([test])

    def test_numeric_feature_policy_keeps_integer_sensors(self) -> None:
        processor = SensorPreprocessor(make_config("dl", {"samples_per_day": 4, "feature_policy": "numeric"}))
        processor.fit_transform([sensor_case()])
        self.assertEqual(processor.feature_names_, ["sensor_float", "sensor_int"])

    def test_known_exclusions_remove_only_the_named_case_and_day(self) -> None:
        case = sensor_case("CASE_43", ["2022-03-21", "2022-03-22"])
        case.template = case.template.iloc[1:].reset_index(drop=True)
        processor = SensorPreprocessor(make_config("dl", {"samples_per_day": 4}))
        result = processor.fit_transform([case])[0]
        np.testing.assert_array_equal(result.X[:, :, 0], [[4.0, 5.0, 6.0, 7.0]])
        other = sensor_case("CASE_44", ["2022-03-21", "2022-03-22"], training=False)
        self.assertEqual(processor.transform([other])[0].X.shape[0], 2)
        empty = sensor_case("CASE_43", ["2022-03-21"])
        with self.assertRaisesRegex(ValueError, "no rows remain"):
            SensorPreprocessor(make_config("dl", {"samples_per_day": 4})).fit_transform([empty])

    def test_baseline_offset_is_applied_before_interpolation(self) -> None:
        case = canonical_case("CASE_43", days=["2022-01-01"], samples=7)
        case.frame["시간"] = pd.DatetimeIndex(["2021-12-31 23:57", "2021-12-31 23:58", "2021-12-31 23:59", "2022-01-01 00:00", "2022-01-01 00:01", "2022-01-01 00:02", "2022-01-01 00:03"])
        cfg = make_config("baseline", {"samples_per_day": 4, "row_offsets": {"CASE_43": 3}})
        result = SensorPreprocessor(cfg).fit_transform([case])[0]
        self.assertEqual(result.X.shape[0], 1)
        case.frame.loc[3, "내부온도관측치"] = np.nan
        # Removed prefix values must not provide the left endpoint for interpolation.
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            SensorPreprocessor(cfg).fit_transform([case])

    def test_ylog_iqr_and_dense_ranks_are_case_local(self) -> None:
        first = sensor_case("CASE_01")
        first.frame["sensor_float"] = [1.0, 1.0, 999.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        second = sensor_case("CASE_02")
        second.frame["sensor_float"] = [100.0] * 8
        processor = SensorPreprocessor(make_config("y_log", {"samples_per_day": 4}))
        first_result, second_result = processor.fit_transform([first, second])
        sensor = processor.feature_names_.index("sensor_float")
        day = processor.feature_names_.index("day_time_feature")
        minute = processor.feature_names_.index("min_time_feature")
        np.testing.assert_array_equal(first_result.X[:, :, sensor].ravel(), [1, 1, 2, 2, 2, 2, 2, 2])
        np.testing.assert_array_equal(first_result.X[:, :, day], [[1, 1, 1, 1], [2, 2, 2, 2]])
        np.testing.assert_array_equal(second_result.X[:, :, minute], [[1, 2, 3, 4], [5, 6, 7, 8]])
        np.testing.assert_array_equal(second_result.X[:, :, sensor], np.full((2, 4), 100.0))

    def test_missing_values_are_not_filled_from_the_next_case(self) -> None:
        first, second = sensor_case("CASE_01"), sensor_case("CASE_02")
        first.frame.loc[7, "sensor_float"] = np.nan
        second.frame["sensor_float"] = 1234.0
        with self.assertRaisesRegex(ValueError, "Unresolved.*CASE_01"):
            SensorPreprocessor(make_config("dl", {"samples_per_day": 4})).fit_transform([first, second])

    def test_incomplete_dates_day_count_and_all_removed_rows_fail(self) -> None:
        cfg = make_config("dl", {"samples_per_day": 4})
        incomplete = sensor_case()
        incomplete.frame = incomplete.frame.iloc[:-1].copy()
        with self.assertRaisesRegex(ValueError, "incomplete dates"):
            SensorPreprocessor(cfg).fit_transform([incomplete])
        wrong_count = sensor_case()
        wrong_count.template = wrong_count.template.iloc[:1].copy()
        with self.assertRaisesRegex(ValueError, "sensor days.*target/template rows"):
            SensorPreprocessor(cfg).fit_transform([wrong_count])
        with self.assertRaisesRegex(ValueError, "removes every input row"):
            SensorPreprocessor(make_config("dl", {"samples_per_day": 4, "row_offsets": {"CASE_01": 8}})).fit_transform([sensor_case()])

    def test_flow_mean_rank_and_minute_level_constant_detection(self) -> None:
        case = sensor_case("CASE_43", days=["2022-03-21", "2022-03-22", "2022-03-23"])
        case.frame["sensor_float"] = [1.0, 3.0, 1.0, 3.0] * 3
        case.frame["constant"] = 8.0
        case.template = case.template.iloc[1:].reset_index(drop=True)
        processor = SensorPreprocessor(make_config("flow_stacking"))
        result = processor.fit_transform([case])[0]
        self.assertNotIn("constant", processor.feature_names_)
        self.assertIn("sensor_float", processor.feature_names_)
        np.testing.assert_array_equal(result.X[:, processor.feature_names_.index("sensor_float")], [2.0, 2.0])
        np.testing.assert_array_equal(result.X[:, processor.feature_names_.index("time_feature")], [2.0, 3.0])

    def test_flow_iqr_is_computed_before_excluding_incomplete_dates(self) -> None:
        case = sensor_case("CASE_43", days=["2022-03-21", "2022-03-22", "2022-03-23"])
        case.frame["sensor_float"] = [100.0] * 4 + [0.0] * 4 + [0.0, 0.0, 0.0, 90.0]
        case.template = case.template.iloc[1:].reset_index(drop=True)
        processor = SensorPreprocessor(make_config("flow_stacking"))
        result = processor.fit_transform([case])[0]
        # Including the excluded day in original IQR estimation retains 90.
        np.testing.assert_array_equal(result.X[:, processor.feature_names_.index("sensor_float")], [0.0, 22.5])

    def test_training_schema_requires_training_cases_and_transform_requires_fit(self) -> None:
        processor = SensorPreprocessor(make_config("dl", {"samples_per_day": 4}))
        with self.assertRaisesRegex(ValueError, "not fitted"):
            processor.transform([sensor_case(training=False)])
        for cases in ([], [sensor_case(training=False)]):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                processor.fit_transform(cases)


class WeatherTests(unittest.TestCase):
    def test_external_weather_join_uses_shifted_dates_and_dynamic_features(self) -> None:
        case = canonical_case(days=["2022-02-28", "2022-03-01"])
        cfg = make_config("sliding_weather", {"samples_per_day": 4})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weather.csv"
            pd.DataFrame({"일시": ["2022-03-01", "2022-03-02"], "weather_temp": [11.0, 22.0], "rain_mm": [1.0, 2.0], "station_name": ["강릉", "강릉"]}).to_csv(path, index=False, encoding="cp949")
            weather = load_weather(path, cfg)
            processor = SensorPreprocessor(cfg)
            result = processor.fit_transform([case], weather)[0]
        self.assertEqual(result.X.shape, (2, 4, 43))
        self.assertNotIn("station_name", processor.feature_names_)
        for name, expected in [("weather_temp", [[11] * 4, [22] * 4]), ("spring", [[1] * 4, [1] * 4]), ("winter", [[0] * 4, [0] * 4])]:
            np.testing.assert_array_equal(result.X[:, :, processor.feature_names_.index(name)], expected)
        np.testing.assert_array_equal(result.X[:, :, processor.feature_names_.index("time")], np.arange(8).reshape(2, 4))

    def test_weather_requires_one_row_per_calendar_day(self) -> None:
        cfg = make_config("sliding_weather")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weather.csv"
            pd.DataFrame({"일시": ["2022-01-01 01:00", "2022-01-01 02:00"], "temperature": [1, 2]}).to_csv(path, index=False, encoding="cp949")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_weather(path, cfg)
            pd.DataFrame({"wrong_date": ["2022-01-01"], "temperature": [1]}).to_csv(path, index=False, encoding="cp949")
            with self.assertRaisesRegex(ValueError, "date column"):
                load_weather(path, cfg)

    def test_missing_weather_dates_and_ambiguous_sensor_columns_fail(self) -> None:
        case = canonical_case()
        cfg = make_config("sliding_weather", {"samples_per_day": 4})
        with self.assertRaisesRegex(ValueError, "requires --weather-csv"):
            SensorPreprocessor(cfg).fit_transform([case])
        weather = pd.DataFrame({"wx": [2.0]}, index=pd.DatetimeIndex(["2022-01-02"]))
        with self.assertRaisesRegex(ValueError, "weather missing shifted dates"):
            SensorPreprocessor(cfg).fit_transform([case], weather)
        weather = pd.DataFrame({"내부온도관측치": [2.0, 3.0]}, index=pd.DatetimeIndex(["2022-01-02", "2022-01-03"]))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            SensorPreprocessor(cfg).fit_transform([case], weather)


class TensorScalerTests(unittest.TestCase):
    def test_incremental_standard_scaler_matches_concatenated_reference(self) -> None:
        first = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        second = np.arange(24, 36, dtype=np.float32).reshape(1, 4, 3)
        fitted = TensorScaler("standard").fit([first, second])
        reference = StandardScaler().fit(np.concatenate([first.reshape(-1, 3), second.reshape(-1, 3)]))
        np.testing.assert_allclose(fitted.transform(second), reference.transform(second.reshape(-1, 3)).reshape(second.shape), atol=1e-6)

    def test_none_scaler_keeps_values_and_shape(self) -> None:
        original = np.arange(8, dtype=np.float64).reshape(1, 4, 2)
        fitted = TensorScaler("none").fit([original])
        np.testing.assert_array_equal(fitted.transform(original), original)

    def test_unfitted_and_mismatched_scaler_inputs_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "not fitted"):
            TensorScaler().transform(np.ones((1, 4, 2)))
        for arrays in ([], [np.ones((4, 2))], [np.ones((1, 4, 2)), np.ones((1, 4, 3))], [np.full((1, 4, 2), np.nan)]):
            with self.subTest(arrays=arrays), self.assertRaises(ValueError):
                TensorScaler().fit(arrays)
        fitted = TensorScaler().fit([np.ones((1, 4, 2))])
        with self.assertRaisesRegex(ValueError, "schema"):
            fitted.transform(np.ones((1, 4, 3)))


if __name__ == "__main__":
    unittest.main()

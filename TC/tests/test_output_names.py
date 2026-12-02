"""Configured ID/target/group names cannot be overwritten by diagnostic columns."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.config import TrainingConfig
from src.evaluation import evaluate_nested_cv
from src.pipeline import TCPipeline


def small_estimators(variant, seed, n_jobs):
    return [
        ("bagging", DecisionTreeRegressor(max_depth=2, random_state=seed)),
        ("extra_trees", ExtraTreesRegressor(n_estimators=2, random_state=seed, n_jobs=1)),
        ("random_forest", LinearRegression()),
    ]


class OutputNameTests(unittest.TestCase):
    def make_data(self, id_column="ID", target_column="critical_temp", group_column=None):
        rng = np.random.RandomState(4)
        frame = pd.DataFrame({
            id_column: [f"row{i:03d}" for i in range(36)],
            "number_of_elements": rng.randint(1, 5, size=36),
            "mean_atomic_mass": rng.uniform(1, 20, size=36),
            "other": rng.normal(size=36),
            target_column: rng.uniform(5, 40, size=36),
        })
        if group_column is not None:
            frame[group_column] = np.repeat([f"g{i:02d}" for i in range(12)], 3)
        config = TrainingConfig(
            variant="baseline", cv=2, seed=7, n_jobs=1, filter_max_target=False,
            id_column=id_column, target_column=target_column, group_column=group_column,
        )
        return frame, config

    def test_evaluation_preserves_roles_that_match_generated_column_names(self):
        cases = (
            {"target_column": "prediction"},
            {"group_column": "prediction"},
            {"id_column": "outer_fold"},
        )
        for options in cases:
            with self.subTest(options=options):
                frame, config = self.make_data(**options)
                with patch("src.fold_model.make_base_estimators", side_effect=small_estimators):
                    evaluation = evaluate_nested_cv(frame, config, outer_cv=2)
                result = evaluation.predictions
                roles = [config.id_column, config.target_column]
                if config.group_column is not None:
                    roles.append(config.group_column)
                for name in roles:
                    pd.testing.assert_series_equal(result[name], frame[name].reset_index(drop=True))
                self.assertTrue(result.columns.is_unique)
                prediction_column = evaluation.report["prediction_column"]
                fold_column = evaluation.report["fold_column"]
                self.assertNotIn(prediction_column, roles)
                self.assertNotIn(fold_column, roles)
                self.assertNotEqual(prediction_column, fold_column)
                self.assertTrue(np.isfinite(result[prediction_column].to_numpy(dtype=float)).all())
                self.assertEqual(set(result[fold_column]), {1, 2})

    def test_pipeline_preserves_id_or_target_named_like_an_oof_output(self):
        for options in ({"id_column": "oof_bagging"}, {"target_column": "oof_bagging"}):
            with self.subTest(options=options):
                frame, config = self.make_data(**options)
                with patch("src.fold_model.make_base_estimators", side_effect=small_estimators):
                    pipeline = TCPipeline(config).fit(frame)
                result = pipeline.oof_frame_
                for name in (config.id_column, config.target_column):
                    pd.testing.assert_series_equal(result[name], frame[name].reset_index(drop=True))
                self.assertTrue(result.columns.is_unique)
                for column, estimator in enumerate(pipeline.ensemble_.estimator_names_):
                    output_name = pipeline.report_["oof_columns"][estimator]
                    self.assertNotIn(output_name, (config.id_column, config.target_column))
                    np.testing.assert_array_equal(result[output_name], pipeline.ensemble_.oof_predictions_[:, column])


if __name__ == "__main__":
    unittest.main()

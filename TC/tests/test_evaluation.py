"""Exercise nested evaluation's outer isolation and honest score construction."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

from src.config import TrainingConfig
from src.evaluation import evaluate_nested_cv
from src.pipeline import TCPipeline


def small_estimators(variant, seed, n_jobs):
    """Keep tests focused on CV isolation, without training thousands of trees."""
    return [
        ("bagging", DecisionTreeRegressor(max_depth=3, random_state=seed)),
        ("extra_trees", ExtraTreeRegressor(max_depth=3, random_state=seed)),
        ("random_forest", DecisionTreeRegressor(max_depth=1, random_state=seed)),
    ]


class NestedEvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(31)
        self.frame = pd.DataFrame({
            "ID": [f"sample{i:03d}" for i in range(36)],
            "number_of_elements": rng.randint(1, 6, size=36),
            "mean_atomic_mass": rng.uniform(3, 40, size=36),
            "other_feature": rng.normal(size=36),
            "critical_temp": rng.uniform(5, 80, size=36),
        })
        factory_patch = patch("src.fold_model.make_base_estimators", side_effect=small_estimators)
        self.factory = factory_patch.start()
        self.addCleanup(factory_patch.stop)

    def config(self, **overrides):
        settings = {"variant": "baseline", "cv": 2, "seed": 7, "n_jobs": 1}
        settings.update(overrides)
        return TrainingConfig(**settings)

    def test_changing_outer_heldout_targets_does_not_change_their_predictions(self):
        config = self.config(filter_max_target=True)
        _, held_out = next(KFold(n_splits=3, shuffle=True, random_state=config.seed).split(self.frame))
        changed = self.frame.copy()
        changed.loc[held_out, "critical_temp"] += 100000.0
        original = evaluate_nested_cv(self.frame, config, outer_cv=3)
        perturbed = evaluate_nested_cv(changed, config, outer_cv=3)
        original_column = original.report["prediction_column"]
        perturbed_column = perturbed.report["prediction_column"]
        np.testing.assert_array_equal(
            original.predictions.iloc[held_out][original_column].to_numpy(),
            perturbed.predictions.iloc[held_out][perturbed_column].to_numpy(),
        )

    def test_every_input_row_is_evaluated_including_all_target_maxima(self):
        frame = self.frame.copy()
        frame.loc[[2, 29], "critical_temp"] = 1000.0
        result = evaluate_nested_cv(frame, self.config(filter_max_target=True), outer_cv=3)
        prediction_column = result.report["prediction_column"]
        fold_column = result.report["fold_column"]
        self.assertEqual(result.report["rows_evaluated"], len(frame))
        pd.testing.assert_series_equal(result.predictions["ID"], frame["ID"])
        pd.testing.assert_series_equal(result.predictions["critical_temp"], frame["critical_temp"])
        self.assertEqual(len(result.predictions), len(frame))
        self.assertEqual(set(result.predictions[fold_column]), {1, 2, 3})
        self.assertTrue(np.isfinite(result.predictions[prediction_column]).all())
        self.assertEqual(int((result.predictions["critical_temp"] == 1000.0).sum()), 2)
        self.assertEqual(sum(fold["rows_valid"] for fold in result.report["folds"]), len(frame))

    def test_groups_are_disjoint_at_outer_and_inner_levels(self):
        frame = self.frame.assign(material=np.repeat([f"material{i:02d}" for i in range(12)], 3))
        config = self.config(cv=3, group_column="material", filter_max_target=False)
        fitted_inputs = []
        original_fit = TCPipeline.fit

        def record_fit(instance, inner_frame):
            fitted = original_fit(instance, inner_frame)
            fitted_inputs.append((inner_frame.copy(), fitted.ensemble_.fold_details_))
            return fitted

        with patch.object(TCPipeline, "fit", record_fit):
            result = evaluate_nested_cv(frame, config, outer_cv=3)
        fold_column = result.report["fold_column"]
        self.assertTrue((result.predictions.groupby("material")[fold_column].nunique() == 1).all())
        self.assertEqual(len(fitted_inputs), 3)
        all_ids = set(frame["ID"])
        for outer_fold, (inner_frame, inner_details) in enumerate(fitted_inputs, start=1):
            held_out = result.predictions[result.predictions[fold_column] == outer_fold]
            self.assertEqual(set(inner_frame["ID"]), all_ids - set(held_out["ID"]))
            self.assertFalse(set(inner_frame["material"]) & set(held_out["material"]))
            local_groups = inner_frame["material"].to_numpy()
            self.assertEqual(len(inner_details), config.cv)
            for detail in inner_details:
                self.assertFalse(
                    set(local_groups[detail["train_indices"]])
                    & set(local_groups[detail["valid_indices"]])
                )

    def test_pooled_metrics_use_all_predictions_instead_of_mean_fold_ratios(self):
        config = self.config(filter_max_target=False)
        frame = self.frame.copy()
        splitter = KFold(n_splits=3, shuffle=True, random_state=config.seed)
        for scale, (_, indices) in zip((1.0, 20.0, 500.0), splitter.split(frame)):
            frame.loc[indices, "critical_temp"] = scale * (1.0 + np.arange(len(indices)) / 100.0)
        result = evaluate_nested_cv(frame, config, outer_cv=3)
        target = frame["critical_temp"].to_numpy()
        predicted = result.predictions[result.report["prediction_column"]].to_numpy()
        expected_mae = float(np.mean(np.abs(target - predicted)))
        expected_nmae = expected_mae / float(np.mean(np.abs(target)))
        naive_fold_ratio = float(np.mean([fold["metrics"]["nmae"] for fold in result.report["folds"]]))
        self.assertAlmostEqual(result.report["metrics"]["mae"], expected_mae, places=12)
        self.assertAlmostEqual(result.report["metrics"]["nmae"], expected_nmae, places=12)
        self.assertNotAlmostEqual(result.report["metrics"]["nmae"], naive_fold_ratio, places=5)

    def test_zero_target_without_filter_has_zero_mae_and_undefined_nmae(self):
        frame = self.frame.assign(critical_temp=0.0)
        result = evaluate_nested_cv(frame, self.config(filter_max_target=False), outer_cv=3)
        self.assertEqual(result.report["metrics"], {"mae": 0.0, "nmae": None})
        np.testing.assert_array_equal(result.predictions[result.report["prediction_column"]], np.zeros(len(frame)))
        for fold in result.report["folds"]:
            self.assertEqual(fold["metrics"], {"mae": 0.0, "nmae": None})

    def test_legacy_evaluation_is_rejected_before_fitting(self):
        with patch.object(TCPipeline, "fit") as fit:
            with self.assertRaisesRegex(ValueError, "fold-local"):
                evaluate_nested_cv(self.frame, self.config(cv_mode="legacy"), outer_cv=3)
            fit.assert_not_called()
        self.factory.assert_not_called()

    def test_insufficient_inner_rows_or_groups_fail_before_any_fit(self):
        grouped = self.frame.assign(material=np.repeat(["A", "B", "C", "D"], 9))
        cases = (
            (self.frame.iloc[:12], self.config(cv=10), 3, "training rows"),
            (grouped, self.config(cv=3, group_column="material"), 2, "training groups"),
        )
        for frame, config, outer_cv, message in cases:
            with self.subTest(message=message), patch.object(TCPipeline, "fit") as fit:
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_nested_cv(frame, config, outer_cv=outer_cv)
                fit.assert_not_called()
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()

"""Check equivalence against the supplied algorithm, using small synthetic data."""

import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wind_speed.artifacts import load_artifact, save_artifact
from wind_speed.config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN, TIME_COLUMN, TrainConfig
from wind_speed.io import make_submission
from wind_speed.pipeline import train_pipeline
from wind_speed.preprocessing import encode_features, fit_time_encoder, log_target


def synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build numeric inputs with recurring time categories and positive targets."""
    rng = np.random.RandomState(81)
    train = pd.DataFrame(rng.normal(size=(36, 8)), columns=FEATURE_COLUMNS)
    train[TIME_COLUMN] = ["morning", "afternoon", "night"] * 12
    train[ID_COLUMN] = [f"TRAIN_{i}" for i in range(len(train))]
    train[TARGET_COLUMN] = np.exp(0.4 * train["월"] - 0.2 * train["풍향 (deg)"] + 1)
    test = train.iloc[:7].drop(columns=[TARGET_COLUMN]).copy()
    test[ID_COLUMN] = [f"TEST_{i}" for i in range(len(test))]
    return train, test


def notebook_reference(train, test, config):
    """Literal algorithm transcription, independent of the production helpers."""
    train, test = train.copy(), test.copy()
    train[TARGET_COLUMN] = np.log(train[TARGET_COLUMN])
    encoder = LabelEncoder().fit(train[TIME_COLUMN])
    train[TIME_COLUMN] = encoder.transform(train[TIME_COLUMN])
    test[TIME_COLUMN] = encoder.transform(test[TIME_COLUMN])
    scaler = StandardScaler() if config.scaler == "standard" else MinMaxScaler()
    models = [
        BaggingRegressor(n_jobs=config.n_jobs, random_state=config.seed),
        ExtraTreesRegressor(n_jobs=config.n_jobs, random_state=config.seed),
        RandomForestRegressor(n_jobs=config.n_jobs, random_state=config.seed),
    ]

    def stacking(model, x_train, y_train, x_test):
        kf = KFold(n_splits=config.cv, shuffle=True, random_state=config.seed)
        oof = np.zeros((len(x_train), 1))
        predicted = np.zeros((len(x_test), config.cv))
        for number, (tr, va) in enumerate(kf.split(x_train, y_train)):
            model.fit(x_train[tr], y_train[tr])
            oof[va, :] = model.predict(x_train[va]).reshape(-1, 1)
            predicted[:, number] = model.predict(x_test)
        return oof, predicted.mean(axis=1).reshape(-1, 1)

    x = train.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = train[TARGET_COLUMN]
    x_train, x_valid, y_train, y_valid = train_test_split(x, y, random_state=config.seed)
    x_train = scaler.fit_transform(x_train[list(FEATURE_COLUMNS)])
    x_valid = scaler.transform(x_valid[list(FEATURE_COLUMNS)])
    pairs = [stacking(model, x_train, y_train.values, x_valid) for model in models]
    scores = {
        index: mean_absolute_error(
            np.exp(y_valid).round(2), np.exp(model.predict(x_valid)).round(2)
        )
        for index, model in enumerate(models)
    }
    top = sorted(scores, key=scores.get)[: config.best_n]
    selected_indices = [i for i in range(len(models)) if i in top]
    meta = LinearRegression().fit(np.hstack([pair[0] for pair in pairs]), y_train)
    valid_prediction = meta.predict(np.hstack([pair[1] for pair in pairs]))
    mae = mean_absolute_error(np.exp(y_valid).round(2), np.exp(valid_prediction).round(2))
    full = scaler.fit_transform(train[list(FEATURE_COLUMNS)])
    external = scaler.transform(test[list(FEATURE_COLUMNS)])
    final_pairs = [stacking(models[i], full, y.values, external) for i in selected_indices]
    meta = LinearRegression().fit(np.hstack([pair[0] for pair in final_pairs]), y)
    prediction = np.exp(meta.predict(np.hstack([pair[1] for pair in final_pairs]))).round(2)
    names = ["bagging", "extra_trees", "random_forest"]
    return prediction, float(mae), [names[i] for i in selected_indices], scores


class NotebookEquivalenceTests(unittest.TestCase):
    def test_reference_equivalence_and_artifact_roundtrip(self):
        train, test = synthetic_data()
        for scaler, best_n in [("standard", 2), ("robust", 1)]:
            with self.subTest(scaler=scaler, best_n=best_n):
                config = TrainConfig(cv=3, best_n=best_n, scaler=scaler, n_jobs=1, protocol="notebook")
                expected, mae, selected, scores = notebook_reference(train, test, config)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    artifact, metrics = train_pipeline(train, config)
                if scaler == "robust":
                    self.assertTrue(any("MinMaxScaler" in str(item.message) for item in caught))
                np.testing.assert_array_equal(artifact.predict(test), expected)
                self.assertAlmostEqual(metrics["validation_all_models_mae"], mae, places=12)
                self.assertEqual(metrics["selected_model_names"], selected)
                self.assertEqual(len(metrics["validation_model_names"]), 3)
                np.testing.assert_allclose(list(metrics["base_last_fold_mae"].values()), list(scores.values()))
                with tempfile.TemporaryDirectory() as directory:
                    model_path = Path(directory) / "model.joblib"
                    save_artifact(artifact, model_path)
                    np.testing.assert_array_equal(load_artifact(model_path).predict(test), expected)

    def test_nonpositive_target_is_rejected(self):
        train, _ = synthetic_data()
        train.loc[0, TARGET_COLUMN] = 0
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            log_target(train)

    def test_unseen_time_category_is_rejected(self):
        train, test = synthetic_data()
        test.loc[test.index[0], TIME_COLUMN] = "unseen"
        with self.assertRaisesRegex(ValueError, "unseen"):
            encode_features(test, fit_time_encoder(train))

    def test_insufficient_fold_rows_is_rejected(self):
        train, _ = synthetic_data()
        with self.assertRaisesRegex(ValueError, "holdout split"):
            train_pipeline(train.iloc[:8], TrainConfig(cv=10))

    def test_submission_order_mismatch_is_rejected(self):
        _, test = synthetic_data()
        template = pd.DataFrame({ID_COLUMN: test[ID_COLUMN].iloc[::-1].to_numpy(), TARGET_COLUMN: 0.0})
        with self.assertRaisesRegex(ValueError, "order"):
            make_submission(test, template, np.ones(len(test)))


if __name__ == "__main__":
    unittest.main()

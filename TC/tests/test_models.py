"""Compare retained-fold stacking with the original notebook algorithm."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from src.models import StackingEnsemble, make_base_estimators


class StackingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(14)
        self.X = rng.normal(size=(24, 5))
        self.y = 2.0 * self.X[:, 0] - self.X[:, 1] ** 2 + rng.normal(size=24)
        self.test = rng.normal(size=(9, 5))
        self.estimators = make_base_estimators("feature-engineering", 42, 1)
        for _, estimator in self.estimators:
            estimator.set_params(n_estimators=4)

    def test_factory_preserves_both_notebook_settings(self):
        for variant, expected_extra in (("baseline", 500), ("feature-engineering", 200)):
            estimators = make_base_estimators(variant, 811, 1)
            self.assertEqual([n for n, _ in estimators], ["bagging", "extra_trees", "random_forest"])
            self.assertEqual([m.n_estimators for _, m in estimators], [20, expected_extra, 200])
            self.assertEqual([m.random_state for _, m in estimators], [811] * 3)

    def test_parity_with_literal_reused_model_fold_loop(self):
        reference_train = []
        reference_test = []
        for _, prototype in self.estimators:
            model = clone(prototype)
            oof = np.zeros((len(self.X), 1))
            test_predictions = np.zeros((len(self.test), 4))
            splitter = KFold(n_splits=4, shuffle=True, random_state=42)
            for fold, (train_i, valid_i) in enumerate(splitter.split(self.X, self.y)):
                model.fit(self.X[train_i], self.y[train_i])
                oof[valid_i, :] = model.predict(self.X[valid_i]).reshape(-1, 1)
                test_predictions[:, fold] = model.predict(self.test)
            reference_train.append(oof)
            reference_test.append(np.mean(test_predictions, axis=1).reshape(-1, 1))
        reference_train = np.hstack(reference_train)
        reference_test = np.hstack(reference_test)
        reference_meta = LinearRegression().fit(reference_train, self.y)

        fitted = StackingEnsemble(self.estimators, n_splits=4, seed=42).fit(self.X, self.y)
        np.testing.assert_array_equal(fitted.oof_predictions_, reference_train)
        np.testing.assert_array_equal(fitted.transform(self.test), reference_test)
        np.testing.assert_allclose(fitted.predict(self.test), reference_meta.predict(reference_test), atol=1e-12)
        self.assertEqual([len(models) for models in fitted.fold_models_], [4, 4, 4])
        self.assertEqual(len({id(m) for models in fitted.fold_models_ for m in models}), 12)
        self.assertFalse(hasattr(self.estimators[0][1], "estimators_"))

    def test_invalid_data_and_unfitted_inference(self):
        with self.assertRaises(NotFittedError):
            StackingEnsemble(self.estimators).predict(self.test)
        with self.assertRaises(ValueError):
            StackingEnsemble(self.estimators, n_splits=25).fit(self.X, self.y)
        with self.assertRaises(ValueError):
            StackingEnsemble(self.estimators, n_splits=4).fit(self.X, self.y[:, None])
        invalid = self.X.copy()
        invalid[0, 0] = np.inf
        with self.assertRaises(ValueError):
            StackingEnsemble(self.estimators, n_splits=4).fit(invalid, self.y)
        fitted = StackingEnsemble(self.estimators, n_splits=4).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "Expected 5 features"):
            fitted.predict(self.test[:, :4])


if __name__ == "__main__":
    unittest.main()

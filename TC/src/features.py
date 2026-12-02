"""Feature formulas transcribed from the supplied TC notebook code.

The notebook's positional ``zip`` pairing and its Atomic Interaction expression
are intentional compatibility choices. See README.md before changing them.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_integer_dtype, is_numeric_dtype


EPSILON = 1e-9


def _validate_frame(frame: pd.DataFrame, *, context: str) -> None:
    """Validate numerical input without silently filling or dropping values.

    Args:
        frame: Raw or engineered feature matrix.
        context: Label used in validation errors.

    Raises:
        TypeError: The matrix or one of its columns is not supported.
        ValueError: The matrix is empty, ambiguous, or contains nonfinite values.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{context} must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError(f"{context} must contain at least one row and column.")
    if not frame.columns.is_unique:
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"{context} contains duplicate columns: {duplicates}")
    if not all(isinstance(column, str) and column.strip() for column in frame.columns):
        raise TypeError(f"{context} column names must be nonempty strings.")
    nonnumeric = [
        column
        for column in frame.columns
        if not is_numeric_dtype(frame[column].dtype)
        or is_complex_dtype(frame[column].dtype)
    ]
    if nonnumeric:
        raise TypeError(f"{context} contains nonnumeric or complex columns: {nonnumeric}")
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError, OverflowError, FloatingPointError) as exc:
        raise ValueError(f"{context} cannot be represented as finite float64 values.") from exc
    invalid_columns = frame.columns[~np.isfinite(values).all(axis=0)].tolist()
    if invalid_columns:
        raise ValueError(
            f"{context} contains NaN or infinite values in columns: {invalid_columns}. "
            "The notebook has no imputation step; supply finite numeric data."
        )


class FeatureEngineer:
    """Apply either notebook's actual formulas and retain the training schema.

    Args:
        variant: ``feature-engineering`` or ``baseline``.

    Attributes:
        input_features_: Raw columns in their original training order.
        output_features_: Engineered columns in notebook order.
        feature_definitions_: JSON-serializable operations in execution order.
        unmatched_groups_: Groups truncated by the notebook's positional ``zip``.

    Notes:
        Inputs must exclude the ID and target. Inference columns are reordered
        to the fitted training schema. Missing or extra columns are rejected.
        Feature Engineering pairs substring matches by their existing order;
        it does not infer matching prefixes. Atomic Interaction deliberately
        adds the atomic-mass column to itself, as the executable cell does.
    """

    def __init__(self, variant: str = "feature-engineering") -> None:
        if variant not in {"feature-engineering", "baseline"}:
            raise ValueError(
                "variant must be 'feature-engineering' or 'baseline'; "
                f"received {variant!r}."
            )
        self.variant = variant

    def fit(self, frame: pd.DataFrame) -> FeatureEngineer:
        """Record the schema and prepare the notebook's ordered operations.

        Args:
            frame: Finite numerical training features without ID or target.

        Returns:
            This fitted transformer.

        Raises:
            ValueError: Required baseline inputs or finite values are missing.
        """
        # A failed refit must not expose an earlier model under new parameters.
        for attribute in ("input_features_", "output_features_", "feature_definitions_", "unmatched_groups_"):
            self.__dict__.pop(attribute, None)
        if self.variant not in {"feature-engineering", "baseline"}:
            raise ValueError("variant must be 'feature-engineering' or 'baseline'.")
        _validate_frame(frame, context="Training features")
        working = frame.copy()
        definitions: list[dict[str, Any]] = []
        unmatched: list[dict[str, Any]] = []

        if self.variant == "baseline":
            required = ["number_of_elements", "mean_atomic_mass"]
            missing = [column for column in required if column not in working]
            if missing:
                raise ValueError(f"Baseline feature inputs are missing: {missing}")
            definition = {
                "operation": "product",
                "output": "sum_of_mean_atomic_mass",
                "numerators": required,
            }
            definitions.append(definition)
            self._apply_definition(working, definition)
        else:
            groups = [
                ("ElectronAffinity", "atomic_radius", "Electron_Mobility_Index"),
                ("Valence", "fie", "Electron_Interaction_Index"),
                ("atomic_mass", "Density", "Phonon_Density_Index"),
                ("atomic_mass", "atomic_radius", "Structural_Stability_Index"),
                ("FusionHeat", "ThermalConductivity", "Thermal_Behavior_Index"),
            ]
            for numerator_token, denominator_token, suffix in groups:
                numerators = [name for name in working if numerator_token in name]
                denominators = [name for name in working if denominator_token in name]
                self._record_truncation(
                    suffix,
                    {numerator_token: numerators, denominator_token: denominators},
                    unmatched,
                )
                for numerator, denominator in zip(numerators, denominators):
                    category = denominator.replace(f"_{denominator_token}", "")
                    definition = {
                        "operation": "ratio",
                        "output": f"{category}_{suffix}",
                        "numerators": [numerator],
                        "denominator": denominator,
                        "epsilon": EPSILON,
                    }
                    definitions.append(definition)
                    self._apply_definition(working, definition)

            mass = [name for name in working if "entropy_atomic_mass" in name]
            radius = [name for name in working if "entropy_atomic_radius" in name]
            fie = [name for name in working if "entropy_fie" in name]
            self._record_truncation(
                "Atomic_Interaction_Index",
                {"entropy_atomic_mass": mass, "entropy_atomic_radius": radius, "entropy_fie": fie},
                unmatched,
            )
            for am, ar, denominator in zip(mass, radius, fie):
                category = denominator.replace("_entropy_fie", "")
                definition = {
                    "operation": "sum_ratio",
                    "output": f"{category}_Atomic_Interaction_Index",
                    "numerators": [am, am],
                    "denominator": denominator,
                    "epsilon": EPSILON,
                    "paired_but_unused_radius": ar,
                }
                definitions.append(definition)
                self._apply_definition(working, definition)

        _validate_frame(working, context="Engineered training features")
        self.input_features_ = list(frame.columns)
        self.output_features_ = list(working.columns)
        self.feature_definitions_ = definitions
        self.unmatched_groups_ = unmatched
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply saved formulas in training order to an independent dataframe.

        Args:
            frame: Finite numerical input with the fitted set of column names.

        Returns:
            A new dataframe containing raw and engineered features.

        Raises:
            RuntimeError: ``fit`` has not completed successfully.
            ValueError: The input schema or calculated values are invalid.
        """
        if not hasattr(self, "input_features_"):
            raise RuntimeError("FeatureEngineer must be fitted before transform().")
        _validate_frame(frame, context="Prediction features")
        missing = [name for name in self.input_features_ if name not in frame]
        extra = [name for name in frame if name not in self.input_features_]
        if missing or extra:
            raise ValueError(f"Feature schema mismatch. Missing columns: {missing}; extra columns: {extra}")
        working = frame.loc[:, self.input_features_].copy()
        for definition in self.feature_definitions_:
            self._apply_definition(working, definition)
        _validate_frame(working, context="Engineered prediction features")
        return working.loc[:, self.output_features_]

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fit the schema and return a newly engineered training dataframe.

        Args:
            frame: Finite numerical training input without ID or target.

        Returns:
            A new dataframe containing the notebook features.
        """
        return self.fit(frame).transform(frame)

    @staticmethod
    def _apply_definition(frame: pd.DataFrame, definition: dict[str, Any]) -> None:
        """Apply one recorded expression to the transformer's private copy."""
        left = frame[definition["numerators"][0]]
        operation = definition["operation"]
        if operation == "product":
            right = frame[definition["numerators"][1]]
            FeatureEngineer._check_integer_arithmetic(left, right, operation="product", output=definition["output"])
            result = left * right
        else:
            numerator = left
            if operation == "sum_ratio":
                right = frame[definition["numerators"][1]]
                FeatureEngineer._check_integer_arithmetic(left, right, operation="sum", output=definition["output"])
                numerator = left + right
            result = numerator / (frame[definition["denominator"]] + definition["epsilon"])
        frame[definition["output"]] = result

    @staticmethod
    def _check_integer_arithmetic(
        left: pd.Series, right: pd.Series, *, operation: str, output: str
    ) -> None:
        """Reject fixed-width integer wrapping before the notebook expression.

        Normal integer calculations retain their original dtype and values.
        Python integers are used only for the overflow check, so calculations
        exceeding the result dtype fail instead of silently wrapping.
        """
        if not (is_integer_dtype(left.dtype) and is_integer_dtype(right.dtype)):
            return
        left_dtype = getattr(left.dtype, "numpy_dtype", left.dtype)
        right_dtype = getattr(right.dtype, "numpy_dtype", right.dtype)
        result_dtype = np.result_type(left_dtype, right_dtype)
        if result_dtype.kind not in "iu":
            return  # Mixed signed/unsigned arrays may promote to float64.
        bounds = np.iinfo(result_dtype)
        for a, b in zip(left.to_numpy(dtype=object), right.to_numpy(dtype=object)):
            exact = int(a) * int(b) if operation == "product" else int(a) + int(b)
            if exact < bounds.min or exact > bounds.max:
                raise ValueError(
                    f"Integer overflow in engineered feature {output!r}: "
                    f"the {operation} exceeds {result_dtype}. "
                    "Explicitly convert the source columns to an appropriate real dtype "
                    "after checking their range."
                )

    @staticmethod
    def _record_truncation(
        group: str,
        columns: dict[str, list[str]],
        records: list[dict[str, Any]],
    ) -> None:
        """Expose unequal match counts while preserving the notebook's zip."""
        counts = {token: len(names) for token, names in columns.items()}
        if len(set(counts.values())) <= 1:
            return
        paired_count = min(counts.values())
        records.append(
            {
                "group": group,
                "matched_counts": counts,
                "paired_count": paired_count,
                "unpaired_columns": {
                    token: names[paired_count:] for token, names in columns.items()
                },
            }
        )
        warnings.warn(
            f"{group}: positional zip pairs {paired_count} columns; "
            f"unequal substring match counts {counts} are preserved from the notebook.",
            UserWarning,
            stacklevel=3,
        )

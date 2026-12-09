"""Feature-engineering transformers and preprocessing builders."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

SPLINE_COLUMNS = ("HDD65", "NHSLDMEM")
TEMPERATURE_COLUMNS = ("TEMPHOME", "TEMPHOMEAC")
ORDINAL_COLUMNS = (
    "YEARMADERANGE",
    "SQFTRANGE",
    "TYPEGLASS",
    "ADQINSUL",
    "MONEYPY",
    "ATHOME",
    "NUMFRIG",
    "NUMFREEZ",
    "TVCOLOR",
    "EDUCATION",
)
CONTINUOUS_COLUMNS = ("CDD65", "HHAGE")
NOMINAL_COLUMNS = (
    "REGIONC",
    "TYPEHUQ",
    "FUELHEAT",
    "EQUIPM",
    "FUELH2O",
    "WHEATSIZ",
    "EMPLOYHH",
)
HEATING_PAYER_COLUMNS = ("heating_payer",)
BINARY_COLUMNS = ("USEWOOD", "AIRCOND", "SOLAR", "SWIMPOOL")


class NotApplicableIndicator(TransformerMixin, BaseEstimator):
    """Replace ``-2`` with fitted medians and append indicator columns."""

    feature_names_in_: np.ndarray
    medians_: dict[str, float]
    n_features_in_: int

    def fit(self, X: pd.DataFrame, y: object = None) -> "NotApplicableIndicator":
        """Learn non-``-2`` medians from the fit data.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric columns to transform.
        y : object, default=None
            Ignored; included for scikit-learn estimator compatibility.

        Returns
        -------
        NotApplicableIndicator
            The fitted transformer.
        """
        del y
        numeric = X.apply(pd.to_numeric, errors="raise")
        medians: dict[str, float] = {}
        for column in numeric.columns:
            usable_values = numeric[column].loc[numeric[column].ne(-2).fillna(False)]
            median = usable_values.median()
            if pd.isna(median):
                raise ValueError(
                    f"Column {column!r} has no values other than -2 or missing"
                )
            medians[column] = float(median)

        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.medians_ = medians
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace ``-2`` using fitted medians and append 0/1 indicators.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric columns with the same names and order as the fit data.

        Returns
        -------
        pandas.DataFrame
            Transformed numeric columns followed by their not-applicable flags.
        """
        check_is_fitted(self, attributes=["feature_names_in_", "medians_"])
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")

        expected_columns = self.feature_names_in_.tolist()
        missing_columns = [column for column in expected_columns if column not in X]
        if missing_columns:
            raise ValueError(f"Missing columns: {', '.join(missing_columns)}")
        if X.columns.tolist() != expected_columns:
            raise ValueError("X columns must match the fitted columns and order")

        numeric = X.apply(pd.to_numeric, errors="raise")
        transformed = numeric.copy()
        indicators: dict[str, pd.Series] = {}
        for column in expected_columns:
            not_applicable = numeric[column].eq(-2).fillna(False).astype(bool)
            transformed[column] = numeric[column].mask(
                not_applicable, self.medians_[column]
            )
            indicators[f"{column}_not_applicable"] = not_applicable.astype(np.int8)

        indicator_frame = pd.DataFrame(indicators, index=X.index)
        return pd.concat([transformed, indicator_frame], axis=1)

    def get_feature_names_out(self, input_features: object | None = None) -> np.ndarray:
        """Return names for numeric outputs and their indicators.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Input feature names. If provided, they must match the fit data.

        Returns
        -------
        numpy.ndarray
            Original feature names followed by not-applicable indicator names.
        """
        check_is_fitted(self, attributes=["feature_names_in_", "medians_"])
        if input_features is not None and not np.array_equal(
            np.asarray(input_features, dtype=object), self.feature_names_in_
        ):
            raise ValueError("input_features must match the fitted feature names")

        indicator_names = np.asarray(
            [f"{column}_not_applicable" for column in self.feature_names_in_],
            dtype=object,
        )
        return np.concatenate([self.feature_names_in_, indicator_names])


def _replace_unknown_heating_payer(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the unknown payer label with a missing value."""
    transformed = X.copy()
    transformed["heating_payer"] = transformed["heating_payer"].replace(
        "unknown", np.nan
    )
    return transformed


def _build_preprocessor(*, use_splines: bool) -> ColumnTransformer:
    """Build a shared feature layout with model-specific numeric transforms."""
    numeric_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    if use_splines:
        spline_transformer = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False)),
            ]
        )
        ordinal_transformer = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        continuous_transformer = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("scale", StandardScaler()),
            ]
        )
        numeric_transformers = [
            ("splines", spline_transformer, list(SPLINE_COLUMNS)),
            ("ordinals", ordinal_transformer, list(ORDINAL_COLUMNS)),
            ("continuous", continuous_transformer, list(CONTINUOUS_COLUMNS)),
        ]
    else:
        numeric_columns = [
            *SPLINE_COLUMNS,
            *ORDINAL_COLUMNS,
            *CONTINUOUS_COLUMNS,
        ]
        numeric_transformers = [
            ("numeric", numeric_imputer, numeric_columns),
        ]

    temperature_steps = [
        ("not_applicable", NotApplicableIndicator()),
        (
            "imputer",
            SimpleImputer(strategy="median", keep_empty_features=True),
        ),
    ]
    if use_splines:
        temperature_steps.append(("scale", StandardScaler()))
    temperature_transformer = Pipeline(temperature_steps)
    heating_payer_transformer = Pipeline(
        [
            (
                "unknown_to_missing",
                FunctionTransformer(
                    _replace_unknown_heating_payer,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "missing_category",
                SimpleImputer(
                    strategy="constant",
                    fill_value="missing",
                    keep_empty_features=True,
                ),
            ),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    binary_transformer = OneHotEncoder(
        drop="if_binary",
        handle_unknown="ignore",
    )

    return ColumnTransformer(
        [
            *numeric_transformers,
            ("temperatures", temperature_transformer, list(TEMPERATURE_COLUMNS)),
            ("nominal", categorical_transformer, list(NOMINAL_COLUMNS)),
            (
                "heating_payer",
                heating_payer_transformer,
                list(HEATING_PAYER_COLUMNS),
            ),
            ("binary", binary_transformer, list(BINARY_COLUMNS)),
        ],
        remainder="drop",
    )


def build_glm_preprocessor() -> ColumnTransformer:
    """Build a GLM preprocessor with splines and scaled numeric features.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        An unfitted preprocessor. Fit it on training rows within a pipeline.
    """
    return _build_preprocessor(use_splines=True)


def build_lgbm_preprocessor() -> ColumnTransformer:
    """Build an LGBM preprocessor without splines or feature scaling.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        An unfitted preprocessor. Fit it on training rows within a pipeline.
    """
    return _build_preprocessor(use_splines=False)

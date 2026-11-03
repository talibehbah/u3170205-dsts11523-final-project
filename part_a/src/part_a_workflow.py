"""Reusable Part A feature preparation and model components."""

import json

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["cost", "lat", "lng"]
FEATURE_COLUMNS = ["cost", "cuisine", "type", "subzone", "lat", "lng"]


def parse_labels(value):
    """Parse one JSON list of labels and preserve missing values explicitly."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ["__MISSING__"]
    if str(value).strip() == "":
        return ["__MISSING__"]
    labels = json.loads(value)
    if not isinstance(labels, list) or not all(isinstance(item, str) for item in labels):
        raise ValueError(f"Expected a JSON list of strings: {value!r}")
    return sorted(set(item.strip() for item in labels if item.strip())) or ["__MISSING__"]


class LabelDictionaryEncoder(BaseEstimator, TransformerMixin):
    """Encode cuisine and venue JSON lists as dictionary-indicator features."""

    def fit(self, X, y=None):
        self.vectorizer_ = DictVectorizer(sparse=False)
        self.vectorizer_.fit(self._rows(X))
        return self

    def _rows(self, X):
        rows = np.asarray(X, dtype=object)
        return [
            {f"c{column}={label}": 1.0 for column, value in enumerate(row) for label in parse_labels(value)}
            for row in rows
        ]

    def transform(self, X):
        return self.vectorizer_.transform(self._rows(X))

    def get_feature_names_out(self, input_features=None):
        return self.vectorizer_.get_feature_names_out()


class CuisineCount(BaseEstimator, TransformerMixin):
    """Create the number of non-missing cuisine labels."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array(
            [[len([item for item in parse_labels(row[0]) if item != "__MISSING__"])]
             for row in np.asarray(X, dtype=object)],
            dtype=float,
        )

    def get_feature_names_out(self, input_features=None):
        return np.array(["n_cuisines"], dtype=object)


class BatchGradientDescent(RegressorMixin, BaseEstimator):
    """Fit linear regression with full-batch NumPy gradient descent."""

    def __init__(self, max_iter=5000, tol=1e-9, random_state=3170205):
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.column_stack([np.ones(len(X)), X])
        n = len(design)
        weights = np.zeros(design.shape[1])
        rate = n / (2 * np.linalg.norm(design, 2) ** 2)
        self.loss_history_ = [float(np.mean((design @ weights - y) ** 2))]
        self.converged_ = False
        for iteration in range(self.max_iter):
            error = design @ weights - y
            gradient = 2 * design.T @ error / n
            weights -= rate * gradient
            loss = float(np.mean((design @ weights - y) ** 2))
            self.loss_history_.append(loss)
            if abs(self.loss_history_[-2] - loss) < self.tol:
                self.converged_ = True
                break
        self.intercept_ = weights[0]
        self.coef_ = weights[1:]
        self.n_iter_ = iteration + 1
        self.learning_rate_ = rate
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


def build_preprocessor():
    """Build the preprocessing used by every model pipeline."""
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
                ),
                NUMERIC_COLUMNS,
            ),
            (
                "subzone",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                ["subzone"],
            ),
            ("labels", LabelDictionaryEncoder(), ["cuisine", "type"]),
            ("count", CuisineCount(), ["cuisine"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_model_pipeline(model, use_pca=False):
    """Build the standard training-only preprocessing and model pipeline."""
    steps = [("prepare", build_preprocessor()), ("scale", StandardScaler())]
    if use_pca:
        from sklearn.decomposition import PCA

        steps.append(("pca", PCA(n_components=0.90, svd_solver="full")))
    return Pipeline(steps + [("model", model)])


def validate_prediction_columns(frame, required_columns):
    """Raise a clear error when a prediction input omits required columns."""
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError("Input is missing required column(s): " + ", ".join(missing))

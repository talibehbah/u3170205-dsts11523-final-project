"""Reusable Part A allocation, prediction and model components."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["cost", "lat", "lng"]
FEATURE_COLUMNS = ["cost", "cuisine", "type", "subzone", "lat", "lng"]
ALLOCATION_VERSION = "sydney-ml-v2"
EXPECTED_SOURCE_SHA256 = "39350cb09da227bd289581347f3f20466eb326b5dc88b547a263a8e69b126289"
EXPECTED_RATING_GROUP_COUNTS = {
    "1_below_2.5": 60,
    "2_2.5_to_3.4": 1286,
    "3_3.5_to_3.9": 547,
    "4_4.0_to_4.4": 145,
    "5_4.5_and_above": 15,
    "__MISSING__": 947,
}


def locate_part_a(start_path=None):
    """Locate part_a from the project marker, independent of the working directory."""
    start = Path(start_path or Path.cwd()).resolve()
    if start.is_file():
        start = start.parent
    candidates = [start, *start.parents]
    for candidate in candidates:
        if candidate.name == "part_a" and (candidate / "src/allocate_data.py").is_file():
            return candidate
        nested = candidate / "part_a"
        if (nested / "src/allocate_data.py").is_file():
            return nested
    raise FileNotFoundError(
        "Could not locate part_a from src/allocate_data.py. Start in the project, part_a, "
        "or part_a/notebooks directory."
    )


def _validate_allocation(part_a_dir, student_id):
    """Validate an allocation without modifying any allocation files."""
    part_a_dir = Path(part_a_dir).resolve()
    sid = str(student_id)
    raw_path = part_a_dir / "data/raw/zomato_rating_ml.csv"
    geo_path = part_a_dir / "data/raw/sydney.geojson"
    allocation_dir = part_a_dir / "data/allocated"
    dataset_path = allocation_dir / f"student_restaurants_{sid}.csv"
    manifest_path = allocation_dir / "allocation_manifest.json"
    code_path = allocation_dir / "verification_code.txt"
    for path in [raw_path, geo_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Required supplied input is missing: {path}")
    if not allocation_dir.is_dir():
        raise ValueError(f"Allocation directory is missing: {allocation_dir}")
    required_paths = [dataset_path, manifest_path, code_path]
    missing = [str(path.name) for path in required_paths if not path.is_file()]
    if missing:
        raise ValueError(
            "Allocation is incomplete; missing file(s): " + ", ".join(missing)
        )

    source_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError("Master CSV fingerprint does not match the supplied assessment file.")
    dataset_bytes = dataset_path.read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest = {
        "allocation_version": ALLOCATION_VERSION,
        "student_id": sid,
        "allocation_seed": int(sid),
        "model_seed": int(sid),
        "source_sha256": source_hash,
        "dataset_sha256": dataset_hash,
        "source_rows": 10499,
        "unique_source_rows": 10499,
        "exact_duplicates_removed": 0,
        "allocated_rows": 3000,
        "rating_group_counts": EXPECTED_RATING_GROUP_COUNTS,
    }
    for key, expected in expected_manifest.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"Allocation manifest mismatch for {key}: expected {expected!r}, "
                f"got {manifest.get(key)!r}."
            )
    expected_code = "SYD-" + hashlib.sha256(
        f"{ALLOCATION_VERSION}|{sid}|{source_hash}|{dataset_hash}".encode("utf-8")
    ).hexdigest()[:24].upper()
    if manifest.get("verification_code") != expected_code:
        raise ValueError("Allocation manifest verification code is inconsistent.")
    if code_path.read_text(encoding="utf-8").strip() != expected_code:
        raise ValueError("Allocation verification_code.txt is inconsistent with the manifest.")

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "record_id" not in reader.fieldnames:
            raise ValueError("Allocated CSV is missing the record_id column.")
        rows = list(reader)
    if len(rows) != 3000:
        raise ValueError(f"Allocated CSV must contain 3,000 rows, found {len(rows)}.")
    record_ids = [row["record_id"] for row in rows]
    if len(set(record_ids)) != len(record_ids):
        raise ValueError("Allocated CSV contains duplicate record_id values.")
    counts = {}
    src_dir = part_a_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from allocate_data import rating_band

    for row in rows:
        band = rating_band(row["rating_number_historical"])
        counts[band] = counts.get(band, 0) + 1
    if counts != EXPECTED_RATING_GROUP_COUNTS:
        raise ValueError(
            f"Allocated rating-band counts are inconsistent: expected "
            f"{EXPECTED_RATING_GROUP_COUNTS!r}, got {counts!r}."
        )
    return dataset_path, manifest


def ensure_verified_allocation(part_a_dir, student_id="3170205"):
    """Create a missing allocation or validate and reuse an existing one."""
    part_a_dir = Path(part_a_dir).resolve()
    allocation_dir = part_a_dir / "data/allocated"
    if allocation_dir.exists() and not allocation_dir.is_dir():
        raise ValueError(f"Allocation path is not a directory: {allocation_dir}")
    if not allocation_dir.exists() or not any(allocation_dir.iterdir()):
        raw_path = part_a_dir / "data/raw/zomato_rating_ml.csv"
        geo_path = part_a_dir / "data/raw/sydney.geojson"
        for path in [raw_path, geo_path]:
            if not path.is_file():
                raise FileNotFoundError(f"Required supplied input is missing: {path}")
        src_dir = part_a_dir / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from allocate_data import allocate_student_data

        allocate_student_data(
            student_id=str(student_id),
            csv_path=str(raw_path),
            output_dir=str(allocation_dir),
        )
    elif not allocation_dir.is_dir():
        raise ValueError(f"Allocation path is not a directory: {allocation_dir}")
    return _validate_allocation(part_a_dir, student_id)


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


def predict_with_pipeline(frame, model, required_columns=FEATURE_COLUMNS):
    """Validate inputs and return finite predictions from a fitted pipeline."""
    validate_prediction_columns(frame, required_columns)
    predictions = np.asarray(model.predict(frame[list(required_columns)]), dtype=float)
    if len(predictions) != len(frame) or not np.isfinite(predictions).all():
        raise ValueError("Model returned an invalid prediction result.")
    return predictions

"""Reusable Part A allocation, prediction and model components."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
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


def _validate_allocation(part_a_dir, student_id, raw_path=None, geo_path=None, allocation_dir=None):
    """Validate an allocation without modifying any allocation files."""
    part_a_dir = Path(part_a_dir).resolve()
    sid = str(student_id)
    raw_path = Path(raw_path or part_a_dir / "data/raw/zomato_rating_ml.csv")
    geo_path = Path(geo_path or part_a_dir / "data/raw/sydney.geojson")
    allocation_dir = Path(allocation_dir or part_a_dir / "data/allocated")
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


def ensure_verified_allocation(
    part_a_dir,
    student_id="3170205",
    raw_path=None,
    geo_path=None,
    allocation_dir=None,
):
    """Create a missing allocation or validate and reuse an existing one."""
    part_a_dir = Path(part_a_dir).resolve()
    raw_path = Path(raw_path or part_a_dir / "data/raw/zomato_rating_ml.csv")
    geo_path = Path(geo_path or part_a_dir / "data/raw/sydney.geojson")
    allocation_dir = Path(allocation_dir or part_a_dir / "data/allocated")
    if allocation_dir.exists() and not allocation_dir.is_dir():
        raise ValueError(f"Allocation path is not a directory: {allocation_dir}")
    existing_entries = (
        [path for path in allocation_dir.iterdir() if path.name != ".gitkeep"]
        if allocation_dir.is_dir()
        else []
    )
    if not allocation_dir.exists() or not existing_entries:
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
    return _validate_allocation(part_a_dir, student_id, raw_path, geo_path, allocation_dir)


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


def write_prediction_examples(x_test, y_test, test_record_ids, model, examples_dir):
    """Write screened prediction examples and the normal-case reference ratings."""
    examples_dir = Path(examples_dir)
    examples_dir.mkdir(parents=True, exist_ok=True)
    test_record_ids = np.asarray(test_record_ids)
    if len(test_record_ids) != len(x_test) or len(y_test) != len(x_test):
        raise ValueError("Test features, targets and record IDs must have the same length.")

    example_positions = {"normal": [0, 1], "missing_cost": [0], "unseen_subzone": [0]}
    example_frames = {}
    for name, positions in example_positions.items():
        frame = x_test.iloc[positions].copy()
        frame.insert(0, "record_id", test_record_ids[positions])
        if name == "missing_cost":
            frame["cost"] = np.nan
        if name == "unseen_subzone":
            frame["subzone"] = "__UNSEEN_SUBZONE_3170205__"
        input_path = examples_dir / f"{name}_input.csv"
        output_path = examples_dir / f"{name}_predictions.csv"
        frame.to_csv(input_path, index=False)
        output_path.write_text(pd.DataFrame({"prediction": predict_with_pipeline(frame, model)}).to_csv(index=False))
        example_frames[name] = frame

    reference = pd.DataFrame(
        {
            "record_id": example_frames["normal"]["record_id"].to_numpy(),
            "actual_rating": np.asarray(y_test)[[0, 1]],
        }
    )
    reference.to_csv(examples_dir / "normal_reference.csv", index=False)
    missing = example_frames["missing_cost"].drop(columns="cost")
    missing.to_csv(examples_dir / "missing_cost_column_input.csv", index=False)
    return example_frames


def rating_band_labels(series):
    """Return the assignment rating-band labels for a numeric series."""
    labels = ["Below 2.5", "2.5–3.4", "3.5–3.9", "4.0–4.4", "4.5+"]
    return pd.cut(series, [-np.inf, 2.5, 3.5, 4, 4.5, np.inf], right=False, labels=labels)


def make_coordinate_review(df, suburbs_source):
    """Match coordinates and apply the existing documented locality screen."""
    import geopandas as gpd
    from shapely.ops import unary_union

    review = df[["record_id", "title", "subzone", "lat", "lng", "coordinate_quality"]].copy()
    review["decision"] = "pending"
    review["evidence"] = "Awaiting spatial and subzone review"
    review.loc[df.lat.isna() | df.lng.isna(), "decision"] = "missing"
    suburbs = suburbs_source.copy()
    missing_shapes = suburbs.geometry.isna() | suburbs.geometry.is_empty
    suburbs = suburbs.loc[~missing_shapes].copy()
    if suburbs.crs is None:
        raise ValueError("Suburb CRS is missing: inspect the supplied metadata before assigning a CRS.")
    if not suburbs.geometry.is_valid.all():
        raise ValueError("Invalid suburb shapes require documented repair.")
    valid = df.lat.notna() & df.lng.notna() & df.lat.between(-90, 90) & df.lng.between(-180, 180)
    points = gpd.GeoDataFrame(
        df.loc[valid].copy(),
        geometry=gpd.points_from_xy(df.loc[valid, "lng"], df.loc[valid, "lat"]),
        crs="EPSG:4326",
    ).to_crs(suburbs.crs)
    suburbs = suburbs.reset_index(drop=True)
    joined_geo = gpd.sjoin(points, suburbs[["geometry"]], how="left", predicate="intersects")
    multiple = joined_geo.record_id.duplicated(keep=False).sum()
    joined_geo = joined_geo.sort_values("index_right").drop_duplicates("record_id")
    matched = joined_geo.index_right.notna()
    spatial_counts = pd.DataFrame(
        {"records": [int(matched.sum()), int((~matched).sum()), int((~valid).sum())]},
        index=["Matched", "Unmatched with usable coordinates", "Without usable coordinates"],
    )
    review["matched_suburb"] = review.record_id.map(
        joined_geo.set_index("record_id").index_right.map(suburbs["SSC_NAME"])
    )
    review["map_matched"] = review.record_id.isin(joined_geo.loc[matched, "record_id"])
    review.loc[valid & ~review.map_matched, "evidence"] = (
        "Outside supplied polygons; check named location against coordinates"
    )

    def norm(value):
        import re

        return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", "", str(value)).strip().casefold())

    s = suburbs_source.loc[suburbs_source.geometry.notna()].copy().to_crs(32756)
    s["key"] = s.SSC_NAME.map(norm)
    shapes = s.groupby("key").geometry.apply(lambda values: unary_union(list(values))).to_dict()
    alias = {
        "cbd": ["sydney"],
        "chinatown": ["haymarket"],
        "warringah": ["brookvale"],
        "sydney airport": ["mascot"],
        "newton": ["newtown"],
        "darling harbour": ["sydney", "pyrmont"],
    }
    valid = df.lat.notna() & df.lng.notna()
    points = gpd.GeoDataFrame(
        df[valid], geometry=gpd.points_from_xy(df.loc[valid, "lng"], df.loc[valid, "lat"]), crs=4326
    ).to_crs(32756)
    spatial_join = (
        gpd.sjoin(points, s[["SSC_NAME", "geometry"]], how="left", predicate="intersects")
        .sort_values("index_right")
        .drop_duplicates("record_id")
        .set_index("record_id")
    )
    centers = df.groupby("subzone")[["lat", "lng"]].median()
    sizes = df.groupby("subzone").size()
    rows = []
    for _, row in df.iterrows():
        item = {key: row[key] for key in ["record_id", "title", "subzone", "lat", "lng", "coordinate_quality"]}
        item.update(
            decision="missing", evidence="No coordinate pair supplied; not invented.",
            review_group="missing_coordinates", matched_suburb=None,
            expected_locality=None, distance_to_expected_km=np.nan,
        )
        if row.record_id not in spatial_join.index:
            rows.append(item)
            continue
        point = spatial_join.loc[row.record_id]
        local = norm(row.subzone)
        mapped = point.SSC_NAME
        expected = [local] if local in shapes else []
        if "airport" in local:
            expected = ["mascot"]
        elif "," in local:
            tail = local.rsplit(",", 1)[-1].strip()
            if tail in shapes:
                expected = [tail]
            elif tail in alias:
                expected = alias[tail]
        if not expected:
            candidates = [
                (len(key), key)
                for key in list(shapes) + list(alias)
                if len(key) > 3 and re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", local)
            ]
            if candidates:
                expected = alias.get(max(candidates)[1], [max(candidates)[1]])
            elif local in alias:
                expected = alias[local]
        expected = [value for value in expected if value in shapes]
        item["matched_suburb"] = mapped
        item["map_matched"] = pd.notna(mapped)
        if expected:
            distance = min(point.geometry.distance(shapes[key]) for key in expected) / 1000
            item["expected_locality"] = " | ".join(expected)
            item["distance_to_expected_km"] = distance
            if distance > 5:
                item.update(
                    decision="exclude_coordinates", review_group="possible_location_error",
                    evidence=f"Point is {distance:.2f} km from the polygon(s) implied by source subzone ({item['expected_locality']}); exceeds predefined 5 km screen. Possible source error; coordinates withheld, row retained.",
                )
            else:
                item.update(
                    decision="retain", review_group="consistent_with_named_area",
                    evidence=f"Point is {distance:.2f} km from named-area polygon(s) ({item['expected_locality']}); within predefined 5 km tolerance for precinct/adjacent-area labels. Screening consistency, not address verification.",
                )
        else:
            center = centers.loc[row.subzone]
            distance = float(np.hypot((row.lng - center.lng) * 92, (row.lat - center.lat) * 111))
            item["peer_median_distance_km"] = distance
            if pd.notna(mapped):
                item.update(
                    decision="exclude_coordinates", review_group="unresolved_precinct_label",
                    evidence=f"Maps to {mapped}, but subzone has no unambiguous polygon/alias match. Coordinates withheld because locality consistency is unverified; row retained.",
                )
            elif sizes.loc[row.subzone] >= 3 and distance <= 5:
                item.update(
                    decision="retain", review_group="plausible_outside_coverage",
                    evidence=f"Outside supplied suburb coverage; within {distance:.2f} km of the median of {sizes.loc[row.subzone]} same-subzone allocated listings. Cluster supports plausible outside-coverage location; not independent address verification.",
                )
            else:
                item.update(
                    decision="exclude_coordinates", review_group="outside_coverage_unverified",
                    evidence=f"Outside supplied polygons; source subzone {row.subzone}. Peer screen n={sizes.loc[row.subzone]}, distance to peer median {distance:.2f} km is insufficient to validate locality. Conservatively withhold coordinates; no claim that the point is wrong.",
                )
        rows.append(item)
    review = pd.DataFrame(rows)
    review["location_assessment"] = "Consistent within map"
    unmatched = review.map_matched.eq(False)
    review.loc[unmatched & review.decision.eq("retain"), "location_assessment"] = "Probably valid outside map"
    review.loc[unmatched & ~review.decision.eq("retain"), "location_assessment"] = "Possible error or unverified outside map"
    review.loc[review.decision.eq("exclude_coordinates") & ~unmatched, "location_assessment"] = "Possible error or unverified subzone"
    review.loc[review.decision.eq("missing"), "location_assessment"] = "No coordinates"
    return review, suburbs, joined_geo, matched, spatial_counts, multiple


def prepare_model_split(analysis, target, model_seed):
    """Create the shared seeded, stratified regression/classification split."""
    rated = analysis.loc[analysis[target].notna()].copy()
    y_class = (rated[target] >= 3.5).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(rated)), test_size=0.2, random_state=model_seed, stratify=y_class
    )
    x = rated[FEATURE_COLUMNS]
    folds = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=model_seed).split(
            x.iloc[train_idx], y_class.iloc[train_idx]
        )
    )
    return {
        "rated": rated,
        "y_class": y_class,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "X_train": x.iloc[train_idx].copy(),
        "X_test": x.iloc[test_idx].copy(),
        "y_train": rated[target].iloc[train_idx],
        "y_test": rated[target].iloc[test_idx],
        "yc_train": y_class.iloc[train_idx],
        "yc_test": y_class.iloc[test_idx],
        "folds": folds,
    }


def fit_regression_models(split, model_seed):
    """Fit the existing regression candidates using training folds only."""
    specs = {
        "Mean baseline": (DummyRegressor(strategy="mean"), {}),
        "Linear regression": (LinearRegression(), {}),
        "NumPy gradient descent": (BatchGradientDescent(random_state=model_seed), {}),
        "Ridge": (Ridge(), {"model__alpha": [1.0, 10.0, 100.0]}),
        "Random forest": (RandomForestRegressor(n_estimators=120, random_state=model_seed, n_jobs=1), {"model__max_depth": [6, None], "model__min_samples_leaf": [2, 8]}),
        "Gradient boosting": (GradientBoostingRegressor(random_state=model_seed), {"model__n_estimators": [80, 160], "model__max_depth": [2, 3]}),
    }
    searches = {}
    rows = []
    import time

    for name, (model, grid) in specs.items():
        started = time.perf_counter()
        search = GridSearchCV(make_model_pipeline(model), grid, scoring="neg_root_mean_squared_error", cv=split["folds"], return_train_score=True, n_jobs=1, error_score="raise")
        search.fit(split["X_train"], split["y_train"])
        searches[name] = search
        best = search.best_index_
        rows.append({"model": name, "train_RMSE": -search.cv_results_["mean_train_score"][best], "CV_RMSE": -search.best_score_, "CV_SD": search.cv_results_["std_test_score"][best], "parameters": str(search.best_params_), "seconds": time.perf_counter() - started})
    cv = pd.DataFrame(rows).set_index("model").sort_values("CV_RMSE")
    return searches, cv, cv.index[0]


def fit_classification_models(split, model_seed):
    """Fit the existing classification candidates using the shared folds."""
    specs = {
        "Majority baseline": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic regression": (LogisticRegression(max_iter=3000, random_state=model_seed), {"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]}),
        "Random forest": (RandomForestClassifier(n_estimators=120, random_state=model_seed, n_jobs=1), {"model__max_depth": [6, None], "model__class_weight": [None, "balanced"], "model__min_samples_leaf": [4]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=model_seed), {"model__n_estimators": [80, 160], "model__max_depth": [2]}),
        "K-nearest neighbours": (KNeighborsClassifier(), {"model__n_neighbors": [7, 21], "model__weights": ["uniform", "distance"]}),
    }
    searches = {}
    rows = []
    for name, (model, grid) in specs.items():
        search = GridSearchCV(make_model_pipeline(model), grid, scoring="f1_macro", cv=split["folds"], return_train_score=True, n_jobs=1, error_score="raise")
        search.fit(split["X_train"], split["yc_train"])
        searches[name] = search
        best = search.best_index_
        rows.append({"model": name, "train_macro_F1": search.cv_results_["mean_train_score"][best], "CV_macro_F1": search.best_score_, "CV_SD": search.cv_results_["std_test_score"][best], "parameters": str(search.best_params_)})
    cv = pd.DataFrame(rows).set_index("model").sort_values("CV_macro_F1", ascending=False)
    return searches, cv, cv.index[0]

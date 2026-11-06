"""Predict historical ratings with the saved Part A regression pipeline."""

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from part_a_workflow import FEATURE_COLUMNS, predict_with_pipeline


REQUIRED_COLUMNS = FEATURE_COLUMNS


def format_display_value(value, formatter):
    if pd.isna(value):
        return "Missing"
    return formatter(value)


def load_reference_ratings(input_frame, reference_path):
    if "record_id" not in input_frame.columns:
        raise ValueError("Input must include record_id when --reference is supplied.")
    input_ids = input_frame["record_id"]
    if input_ids.isna().any():
        raise ValueError("Input contains a missing record_id.")
    if input_ids.duplicated().any():
        raise ValueError("Input contains duplicate record_id values.")

    reference = pd.read_csv(reference_path, dtype={"record_id": "string"})
    required_reference_columns = {"record_id", "actual_rating"}
    missing = sorted(required_reference_columns - set(reference.columns))
    if missing:
        raise ValueError("Reference is missing required column(s): " + ", ".join(missing))
    if reference["record_id"].isna().any():
        raise ValueError("Reference contains a missing record_id.")
    if reference["record_id"].duplicated().any():
        raise ValueError("Reference contains duplicate record_id values.")

    reference["actual_rating"] = pd.to_numeric(reference["actual_rating"], errors="coerce")
    if reference["actual_rating"].isna().any():
        raise ValueError("Reference contains a missing or invalid actual_rating.")

    input_id_set = set(input_ids)
    reference_id_set = set(reference["record_id"])
    missing_ids = sorted(input_id_set - reference_id_set)
    extra_ids = sorted(reference_id_set - input_id_set)
    if missing_ids or extra_ids:
        raise ValueError(
            "Reference record_id values do not match input values. "
            f"Missing in reference: {missing_ids}; extra in reference: {extra_ids}"
        )

    return reference.set_index("record_id").loc[input_ids, "actual_rating"].to_numpy()


def print_predictions(frame, predictions, output_path, actual_ratings=None):
    display_frame = frame.loc[:, REQUIRED_COLUMNS].rename(
        columns={
            "cost": "Cost (AUD)",
            "cuisine": "Cuisine",
            "type": "Venue type",
            "subzone": "Subzone",
            "lat": "Latitude",
            "lng": "Longitude",
        }
    ).copy()
    if actual_ratings is not None:
        display_frame["Actual rating"] = actual_ratings
    display_frame["Predicted rating"] = predictions
    if actual_ratings is not None:
        display_frame["Absolute error"] = (
            pd.Series(actual_ratings) - pd.Series(predictions)
        ).abs().to_numpy()
    formatters = {
        "Cost (AUD)": lambda value: format_display_value(value, lambda item: f"{item:.2f}"),
        "Cuisine": lambda value: format_display_value(value, str),
        "Venue type": lambda value: format_display_value(value, str),
        "Subzone": lambda value: format_display_value(value, str),
        "Latitude": lambda value: format_display_value(value, lambda item: f"{item:.5f}"),
        "Longitude": lambda value: format_display_value(value, lambda item: f"{item:.5f}"),
        "Actual rating": lambda value: format_display_value(value, lambda item: f"{item:.3f}"),
        "Predicted rating": lambda value: format_display_value(value, lambda item: f"{item:.3f}"),
        "Absolute error": lambda value: format_display_value(value, lambda item: f"{item:.3f}"),
    }
    print(display_frame.to_string(index=False, na_rep="Missing", formatters=formatters))
    print(f"Output file: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input CSV without the rating target")
    parser.add_argument("--model", required=True, type=Path, help="Saved fitted pipeline")
    parser.add_argument("--output", required=True, type=Path, help="Output prediction CSV")
    parser.add_argument("--reference", type=Path, help="Optional CSV with record_id and actual_rating for display")
    args = parser.parse_args()

    try:
        frame = pd.read_csv(args.input, dtype={"record_id": "string"})
        actual_ratings = load_reference_ratings(frame, args.reference) if args.reference else None
        model = joblib.load(args.model)
        predictions = predict_with_pipeline(frame, model, REQUIRED_COLUMNS)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prediction_frame = pd.DataFrame({"prediction": predictions})
        prediction_frame.to_csv(args.output, index=False)
        print_predictions(frame, predictions, args.output, actual_ratings)
    except (OSError, ValueError) as error:
        print(f"Prediction error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

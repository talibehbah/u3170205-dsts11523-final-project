"""Predict historical ratings with the saved Part A regression pipeline."""

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from part_a_workflow import FEATURE_COLUMNS, validate_prediction_columns


REQUIRED_COLUMNS = FEATURE_COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input CSV without the rating target")
    parser.add_argument("--model", required=True, type=Path, help="Saved fitted pipeline")
    parser.add_argument("--output", required=True, type=Path, help="Output prediction CSV")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    validate_prediction_columns(frame, REQUIRED_COLUMNS)
    model = joblib.load(args.model)
    predictions = np.asarray(model.predict(frame[REQUIRED_COLUMNS]), dtype=float)
    if len(predictions) != len(frame) or not np.isfinite(predictions).all():
        raise ValueError("Model returned an invalid prediction result.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"prediction": predictions}).to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()

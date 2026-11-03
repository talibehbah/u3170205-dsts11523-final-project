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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input CSV without the rating target")
    parser.add_argument("--model", required=True, type=Path, help="Saved fitted pipeline")
    parser.add_argument("--output", required=True, type=Path, help="Output prediction CSV")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    model = joblib.load(args.model)
    predictions = predict_with_pipeline(frame, model, REQUIRED_COLUMNS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame = pd.DataFrame({"prediction": predictions})
    print(prediction_frame.to_string(index=False))
    prediction_frame.to_csv(args.output, index=False)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()

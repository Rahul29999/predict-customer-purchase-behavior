"""Generate predictions from a saved customer purchase classifier."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from .train import FEATURES


def predict(model_path: str, input_path: str, output_path: str) -> pd.DataFrame:
    model_file, input_file = Path(model_path), Path(input_path)
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}. Run src.train first.")
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    frame = pd.read_csv(input_file)
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Prediction input is missing feature columns: {missing}")
    model = joblib.load(model_file)
    result = pd.DataFrame({"predicted_PurchaseStatus": model.predict(frame[FEATURES])})
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame[FEATURES])
        for index, label in enumerate(model.classes_):
            result[f"probability_class_{label}"] = probabilities[:, index]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/best_model.joblib")
    parser.add_argument("--input", required=True, help="CSV containing the eight feature columns")
    parser.add_argument("--output", default="reports/predictions.csv")
    args = parser.parse_args()
    result = predict(args.model, args.input, args.output)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()

"""Batch score transactions using the champion model and probability calibrator.

Usage:
    python scripts/batch_score.py --input data/processed/features.parquet --split test --reasons 3
"""

import argparse
import sys
from pathlib import Path

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--input", required=True, help="parquet or csv file containing transaction records"
    )
    parser.add_argument("--output", default="scores.csv", help="output scored CSV path")
    parser.add_argument(
        "--split", choices=["train", "valid", "test"], help="score only one chronological split"
    )
    parser.add_argument(
        "--capacity", type=float, default=None, help="review queue capacity (default from config)"
    )
    parser.add_argument(
        "--reasons", type=int, default=0, help="number of top SHAP reason codes per flagged row"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    import pandas as pd

    from fraud.config import load_config
    from fraud.data.dataset import make_splits
    from fraud.evaluation.evaluate import reason_codes
    from fraud.models.model import flag_top_share, load_model, score

    path = Path(args.input)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if args.split:
        frame = make_splits(frame)[args.split]

    pipeline, metadata = load_model("fraud_model")
    calibrator, _ = load_model("calibrator")
    X = frame[metadata["input_columns"]]

    capacity = args.capacity or load_config().get("review", {}).get("capacity", 0.01)
    scores = score(pipeline, X)
    out = pd.DataFrame(
        {
            "TransactionID": frame["TransactionID"].to_numpy()
            if "TransactionID" in frame
            else frame.index,
            "risk_score": scores,
            "calibrated_probability": calibrator.predict(scores),
            "review": flag_top_share(scores, capacity),
        }
    )
    if args.reasons:
        flagged = out["review"].to_numpy()
        if flagged.any():
            reasons = reason_codes(
                pipeline,
                X[flagged],
                top_n=args.reasons,
                background=X.sample(min(2000, len(X)), random_state=42),
            ).drop(columns="score")
            out = out.join(reasons.set_axis(out.index[flagged]))

    out.to_csv(args.output, index=False)
    n_flagged = int(out["review"].sum())
    print(f"Scored {len(out):,} transactions; {n_flagged:,} flagged for review ({n_flagged/len(out):.1%}) -> {args.output}")


if __name__ == "__main__":
    main()

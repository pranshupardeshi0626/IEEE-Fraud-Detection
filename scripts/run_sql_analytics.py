"""Execute fintech problem-solving SQL analytics, feature engineering, and ROI audits.

Usage:
    python scripts/run_sql_analytics.py
    python scripts/run_sql_analytics.py --export-dir reports/sql_outputs
"""

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SQL_DIR = ROOT / "sql"


def parse_named_queries(sql_path: Path) -> dict[str, str]:
    """Parse '-- name: <query_name>' sections from a SQL file into an ordered dict."""
    text = Path(sql_path).read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*name:\s*([A-Za-z0-9_]+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        return {sql_path.stem: text.strip()}

    queries: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            queries[name] = body
    return queries


def build_sqlite_warehouse(
    trans_df: pd.DataFrame,
    ident_df: pd.DataFrame,
    scores_df: pd.DataFrame | None = None,
) -> sqlite3.Connection:
    """Load transactions, identity, and optional scores DataFrames into an in-memory SQLite DB."""
    conn = sqlite3.connect(":memory:")
    trans_df.to_sql("transactions", conn, index=False, if_exists="replace")
    ident_df.to_sql("identity", conn, index=False, if_exists="replace")
    if scores_df is not None:
        scores_df.to_sql("scores", conn, index=False, if_exists="replace")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_id ON transactions (TransactionID)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_dt ON transactions (TransactionDT, TransactionID)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_id_tx ON identity (TransactionID)")
    if scores_df is not None:
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sc_tx ON scores (TransactionID)")
    return conn


def run_sql_file(conn: sqlite3.Connection, sql_path: Path) -> dict[str, pd.DataFrame]:
    """Execute every named query in a SQL file and return DataFrames keyed by query name."""
    results: dict[str, pd.DataFrame] = {}
    for name, query in parse_named_queries(sql_path).items():
        results[name] = pd.read_sql_query(query, conn)
    return results


def _load_tables_for_cli() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load local CSVs/scores if available, otherwise fall back to synthetic data."""
    tx_path = ROOT / "data" / "raw" / "train_transaction.csv"
    id_path = ROOT / "data" / "raw" / "train_identity.csv"
    scores_path = ROOT / "scores.csv"

    if tx_path.exists() and id_path.exists():
        trans_df = pd.read_csv(tx_path)
        ident_df = pd.read_csv(id_path)
    else:
        from src.data_loader import generate_synthetic_data

        trans_df, ident_df = generate_synthetic_data(n_samples=3000, random_state=42)

    if scores_path.exists():
        scores_df = pd.read_csv(scores_path)
    else:
        # Fallback deterministic scores if batch_score.py hasn't been run yet
        subset = trans_df.tail(min(450, len(trans_df))).copy()
        scores_df = pd.DataFrame(
            {
                "TransactionID": subset["TransactionID"].to_numpy(),
                "risk_score": (subset["isFraud"].to_numpy() * 0.7 + 0.02).round(4),
                "calibrated_probability": (subset["isFraud"].to_numpy() * 0.75 + 0.01).round(4),
                "review": False,
            }
        )
    return trans_df, ident_df, scores_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional directory to save query result CSVs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trans_df, ident_df, scores_df = _load_tables_for_cli()
    conn = build_sqlite_warehouse(trans_df, ident_df, scores_df)

    if args.export_dir:
        args.export_dir.mkdir(parents=True, exist_ok=True)

    sql_files = [
        SQL_DIR / "01_eda_risk_analytics.sql",
        SQL_DIR / "02_feature_engineering.sql",
        SQL_DIR / "03_triage_audit_and_roi.sql",
    ]
    for sql_file in sql_files:
        print(f"\n=== {sql_file.name} ===")
        outputs = run_sql_file(conn, sql_file)
        for name, df in outputs.items():
            print(f"\n[{name}] ({len(df):,} rows x {len(df.columns)} cols)")
            print(df.head(10).to_string(index=False))
            if args.export_dir:
                df.to_csv(args.export_dir / f"{sql_file.stem}__{name}.csv", index=False)

    conn.close()


if __name__ == "__main__":
    main()

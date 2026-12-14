"""
scripts/run_backtest.py — Deterministic Expanding Walk-Forward Backtest CLI.

Implements AI_AGENT_SPEC v2.0 Section 3.3 (Step 3 Deliverable):
- Loads settled matches from SQLite WAL (or runs synthetic benchmark when DB has
  insufficient settled history during the 0-paid testing phase).
- Runs Expanding Walk-Forward comparing Pure Sharp vs Tier 1 Offset Logit vs Tier 2 Residual LGBM.
- Outputs deterministic JSON report (ΔLog-Loss, Brier, ECE, mean CLV, Wilcoxon-Holm p,
  DM-HAC stat & p, 10,000-permutation p, and GATE_PASS boolean).

Usage:
    python scripts/run_backtest.py
    python scripts/run_backtest.py --synthetic --n-matches 1600 --output data/backtest_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.input.db_manager import DEFAULT_DB_PATH
from src.process.backtest_suite import (
    build_dataset_from_db,
    generate_synthetic_nba_benchmark,
    run_expanding_walk_forward,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Microstructure Expanding Walk-Forward Backtest CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite WAL database")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic benchmark dataset")
    parser.add_argument("--n-matches", type=int, default=1600, help="Synthetic benchmark size")
    parser.add_argument("--min-train", type=int, default=500, help="Minimum initial Walk-Forward train size")
    parser.add_argument("--fold-size", type=int, default=200, help="Walk-Forward OOS fold size")
    parser.add_argument("--n-perm", type=int, default=10000, help="Monte Carlo permutations")
    parser.add_argument("--output", default="data/backtest_report.json", help="Output JSON report path")
    args = parser.parse_args()

    data_source = "sqlite_wal"
    df = pd.DataFrame() if args.synthetic else build_dataset_from_db(args.db)

    if len(df) < args.min_train + 50:
        if not args.synthetic:
            print(
                f"[INFO] SQLite DB has {len(df)} settled matches (< {args.min_train + 50} required). "
                "Running deterministic synthetic NBA microstructure benchmark for pipeline verification."
            )
        data_source = "synthetic_benchmark_testing_phase"
        df = generate_synthetic_nba_benchmark(n_matches=args.n_matches, seed=42)

    report = run_expanding_walk_forward(
        df,
        min_train_size=args.min_train,
        test_fold_size=args.fold_size,
        n_perm=args.n_perm,
    )
    report["data_source"] = data_source
    report["total_matches"] = int(len(df))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import pandas as pd

    main()

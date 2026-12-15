"""
experiments/simple_ensemble_predictor/run_ensemble_exam.py — Entrypoint wrapper for
the upgraded NBA Simple Multi-Model Entertainment Pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.simple_ensemble_predictor.entertainment_pipeline import main

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Main research pipeline entry point."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.runner import run_full_pipeline

if __name__ == "__main__":
    run_full_pipeline(verbose=True)

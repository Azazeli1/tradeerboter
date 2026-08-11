#!/usr/bin/env python3
"""Import and analyze daily live PnL."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.daily_pnl import analyze_daily_pnl, upsert_records

# User-provided data (Aug 2026)
USER_DAILY_PNL = [
    {"date": "2026-08-04", "pnl_usd": 0.00},
    {"date": "2026-08-05", "pnl_usd": -30.33},
    {"date": "2026-08-06", "pnl_usd": -30.70},
    {"date": "2026-08-07", "pnl_usd": -108.09},
    {"date": "2026-08-08", "pnl_usd": -10.91},
    {"date": "2026-08-09", "pnl_usd": -13.02},
    {"date": "2026-08-10", "pnl_usd": -25.29},
    {"date": "2026-08-11", "pnl_usd": -25.37},
]


def main() -> None:
    records = upsert_records(USER_DAILY_PNL)
    analysis = analyze_daily_pnl(records)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    with open(reports_dir / "live_daily_pnl.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    print(json.dumps({k: v for k, v in analysis.items() if k != "daily_records"}, indent=2, ensure_ascii=False))
    print("\n--- Диагноз ---")
    for note in analysis.get("diagnosis", []):
        print(f"• {note}")


if __name__ == "__main__":
    main()

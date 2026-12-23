"""Read a CSV with a positive equity column; report maximum drawdown."""
import csv
import math
import sys

def max_drawdown(values):
    peak = 0.0
    worst = 0.0
    for value in values:
        value = float(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("equity must be finite and positive")
        peak = max(peak, value)
        worst = max(worst, 1 - value / peak)
    if not peak:
        raise ValueError("empty equity series")
    return worst

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tools/drawdown_report.py equity.csv")
    with open(sys.argv[1], newline="", encoding="utf-8") as f:
        print(f"Maximum drawdown: {max_drawdown(row['equity'] for row in csv.DictReader(f)):.2%}")

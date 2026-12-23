"""Compute gross traded notional relative to pre-trade equity.

This descriptive metric uses executed trades, not target portfolio weights.
"""
import math

def gross_turnover(equity, notionals):
    if not math.isfinite(equity) or equity <= 0:
        raise ValueError("positive finite equity required")
    amounts=list(notionals)
    if any(not math.isfinite(x) for x in amounts):
        raise ValueError("finite notionals required")
    return sum(abs(x) for x in amounts)/equity

def estimated_cost(equity, notionals, basis_points):
    if not math.isfinite(basis_points) or basis_points < 0:
        raise ValueError("nonnegative finite cost rate required")
    return equity*gross_turnover(equity,notionals)*basis_points/10000

if __name__ == "__main__":
    assert gross_turnover(1000,[100,-200])==.3
    assert estimated_cost(1000,[100,-200],10)==.3
    print("Synthetic turnover checks passed; excludes price impact and fixed fees.")

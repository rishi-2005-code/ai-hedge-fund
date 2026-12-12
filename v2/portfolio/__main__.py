"""Run portfolio research on a local close-price CSV or a seeded example."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v2.portfolio.simulation import SimulationConfig, SimulationResult, Summary, simulate
from v2.risk.manager import RiskLimits


def _example() -> pd.DataFrame:
    """A repeatable four-asset market with a shared shock and changing trends."""
    rng = np.random.default_rng(42)
    days = pd.bdate_range("2024-01-02", periods=315)
    market = rng.normal(0, .008, (len(days), 1))
    moves = rng.normal([.001, -.0005, .0004, 0], [.01, .012, .006, .015], (len(days), 4))
    moves[135:, :2] += [-.002, .002]
    market[200:203] -= .025
    return pd.DataFrame(100 * np.exp((market + moves).cumsum(axis=0)), index=days,
                        columns=["SIM_A", "SIM_B", "SIM_C", "SIM_D"])


def _read_prices(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        header = next(rows, [])
        if len(header) < 2 or header[0].strip().lower() != "date":
            raise ValueError("Expected a date column followed by one close-price column per ticker")
        if any(name.strip().lower() == "date" for name in header[1:]):
            raise ValueError("Expected exactly one date column")
        data = []
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Expected {len(header)} columns on CSV line {rows.line_num}")
            data.append(row)
    # Preserve the original headers so duplicate tickers fail validation.
    return pd.DataFrame(data, columns=header, dtype=str).set_index(header[0])


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _table(source: str, result: SimulationResult, comparisons: dict[str, Summary]) -> None:
    first, last = result.marks[0], result.marks[-1]
    print(f"{source}  |  {first.date} to {last.date}  |  {len(result.marks)} closes")
    print(f"{'Portfolio':<22} {'Return':>9} {'Max DD':>9} {'Sharpe':>8} {'Sortino':>8}")
    rows = {"Strategy": result.strategy, **comparisons, "Equal weight (hold)": result.benchmark}
    for label, row in rows.items():
        print(f"{label:<22} {row.total_return:>+9.2%} {row.max_drawdown:>9.2%} "
              f"{_ratio(row.sharpe):>8} {_ratio(row.sortino):>8}")
    print(f"\nEnding equity {last.equity:,.2f}  |  Fees {result.total_fees:,.2f}  |  "
          f"{len(result.rebalances)} rebalances")
    final = result.rebalances[-1]
    print(f"\nLast decision {final.decision.date}  |  Filled {final.fill_date}")
    print(f"{'Ticker':<14} {'Score':>8} {'Target':>9} {'Final':>9}")
    for symbol, view in final.decision.views.items():
        target = final.decision.target.weights[symbol]
        print(f"{symbol:<14} {view.composite_score:>+8.3f} {target:>9.2%} "
              f"{last.positions[symbol] / last.equity:>9.2%}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m v2.portfolio", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use a deterministic synthetic market")
    source.add_argument("--csv", type=Path, help="date followed by one daily close column per ticker")
    defaults = SimulationConfig()
    parser.add_argument("--capital", type=float, default=defaults.capital)
    parser.add_argument("--fee-bps", type=float, default=defaults.fee_bps, help="basis points on traded value")
    parser.add_argument("--rebalance-every", type=int, default=defaults.rebalance_every, help="sessions between signals")
    parser.add_argument("--risk-window", type=int, default=defaults.risk_window, help="trailing daily returns")
    parser.add_argument("--momentum-weight", type=float, default=defaults.momentum_weight,
                        help="fraction assigned to momentum, with the balance assigned to mean reversion")
    parser.add_argument("--allow-short", action="store_true", help="enable negative target weights")
    parser.add_argument("--max-position", type=float, default=defaults.limits.max_position)
    parser.add_argument("--max-gross", type=float, default=defaults.limits.max_gross)
    parser.add_argument("--max-vol", type=float, default=defaults.limits.max_annual_volatility,
                        help="annualized volatility ceiling on targets, expressed as a fraction")
    parser.add_argument("--compare", action="store_true", help="include both standalone analysts on matched dates")
    parser.add_argument("--json", action="store_true", help="write results and full strategy ledger to stdout")
    args = parser.parse_args(argv)

    try:
        limits = RiskLimits(max_position=args.max_position, max_gross=args.max_gross,
                            max_annual_volatility=args.max_vol, allow_short=args.allow_short)
        config = SimulationConfig(capital=args.capital, fee_bps=args.fee_bps, limits=limits,
                                  rebalance_every=args.rebalance_every, risk_window=args.risk_window,
                                  momentum_weight=args.momentum_weight)
        prices = _example() if args.demo else _read_prices(args.csv)
        label = "Synthetic demo (seed 42)" if args.demo else args.csv.name
        result = simulate(prices, config)
        comparisons = {}
        if args.compare:
            for name, weight in (("Momentum", 1.0), ("Mean reversion", 0.0)):
                variant = config.model_copy(update={"momentum_weight": weight})
                comparisons[name] = simulate(prices, variant).strategy
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    if args.json:
        report = {"schema_version": 1, "source": label, "synthetic": args.demo,
                  "result": result.model_dump(), "comparisons": {k: v.model_dump() for k, v in comparisons.items()}}
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        _table(label, result, comparisons)


if __name__ == "__main__":
    main()

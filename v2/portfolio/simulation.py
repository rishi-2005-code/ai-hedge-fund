"""Walk-forward, daily marked portfolio simulation over a common calendar."""

from datetime import date

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.backtesting.metrics import PerformanceMetricsCalculator
from v2.portfolio.optimizer import Allocation, allocate
from v2.risk.manager import RiskLimits
from v2.signals.price import MeanReversionModel, MomentumModel, PriceModel


class SimulationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    capital: float = Field(default=100_000, gt=0)
    fee_bps: float = Field(default=5, ge=0, lt=10_000)
    rebalance_every: int = Field(default=5, ge=1)
    risk_window: int = Field(default=60, ge=2)
    momentum_weight: float = Field(default=0.65, ge=0, le=1)
    limits: RiskLimits = Field(default_factory=RiskLimits)


class Rebalance(BaseModel):
    decision: Allocation
    fill_date: str
    traded_value: float
    fees: float


class DailyMark(BaseModel):
    date: str
    equity: float
    benchmark: float
    cash: float
    positions: dict[str, float]  # signed market values in account currency


class Summary(BaseModel):
    total_return: float
    max_drawdown: float
    sharpe: float | None
    sortino: float | None


class SimulationResult(BaseModel):
    settings: SimulationConfig
    strategy: Summary
    benchmark: Summary
    total_fees: float
    marks: list[DailyMark]
    rebalances: list[Rebalance]


def _summary(marks: list[DailyMark], field: str) -> Summary:
    series = [{"Date": mark.date, "Portfolio Value": getattr(mark, field)} for mark in marks]
    metrics = PerformanceMetricsCalculator(annual_rf_rate=0).compute_metrics(series)
    start, end = series[0]["Portfolio Value"], series[-1]["Portfolio Value"]
    return Summary(total_return=end / start - 1, max_drawdown=-metrics["max_drawdown"] / 100,
                   sharpe=metrics["sharpe_ratio"], sortino=metrics["sortino_ratio"])


def _rebalance(equity: float, positions: np.ndarray, weights: np.ndarray, fee_rate: float):
    """Size fractional holdings from post-fee equity, including sales and covers."""
    # Solve E' + fee_rate * sum(abs(w * E' - positions)) = equity.
    # With gross target <= 1 and fee_rate < 1 the left side is increasing.
    if fee_rate * np.abs(positions).sum() >= equity:
        raise ValueError("Portfolio cannot cover rebalancing costs")
    if fee_rate and not np.array_equal(equity * weights, positions):
        low, high = 0.0, equity
        for _ in range(52):
            mid = (low + high) / 2
            cost = fee_rate * np.abs(mid * weights - positions).sum()
            if mid + cost > equity:
                high = mid
            else:
                low = mid
        target = low * weights
    else:
        target = equity * weights
    traded = float(np.abs(target - positions).sum())
    return target, traded, traded * fee_rate


def _validated_prices(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy()
    frame.columns = [str(symbol).strip().upper() for symbol in frame.columns]
    if frame.empty or "" in frame.columns or not frame.columns.is_unique:
        raise ValueError("Supply at least one ticker with unique, nonempty column names")
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = frame.index.strftime("%Y-%m-%d")
    frame.index = [date.fromisoformat(str(day)).isoformat() for day in frame.index]
    if not frame.index.is_unique:
        raise ValueError("Duplicate price dates")
    frame = frame.sort_index().astype(float)
    bad = ~np.isfinite(frame.values) | (frame.values <= 0)
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ValueError(f"Invalid close for {frame.columns[col]} on {frame.index[row]}")
    return frame


def simulate(prices: pd.DataFrame, config: SimulationConfig | None = None) -> SimulationResult:
    """Use trailing signals, next-close execution, and daily mark-to-market accounting."""
    config = config or SimulationConfig()
    prices = _validated_prices(prices)
    models: list[PriceModel] = [MomentumModel(), MeanReversionModel()]
    blend = {"momentum": config.momentum_weight, "mean_reversion": 1 - config.momentum_weight}
    weights = {name: value for name, value in blend.items() if value > 0}
    # Use the same evaluation dates for the blend and either standalone analyst.
    first = max(config.risk_window, max(model.window for model in models) - 1)
    models = [model for model in models if model.name in weights]
    if len(prices) < first + 3:
        raise ValueError(f"Need at least {first + 3} price rows for history, execution and a return")

    returns = prices.pct_change(fill_method=None)
    closes = prices.to_numpy()
    symbols = list(prices.columns)
    positions = np.zeros(len(symbols))
    cash = config.capital
    marks = []
    fills = []
    pending = None
    for i in range(first, len(prices)):
        day = prices.index[i]
        if i > first:
            positions *= closes[i] / closes[i - 1]
        equity = float(cash + positions.sum())
        if equity <= 0 or not np.isfinite(equity):
            raise ValueError(f"Portfolio equity is nonpositive or nonfinite on {day}")

        if pending is not None:
            target = np.array([pending.target.weights[s] for s in symbols])
            positions, traded, fees = _rebalance(equity, positions, target, config.fee_bps / 10_000)
            equity -= fees
            cash = float(equity - positions.sum())
            fills.append(Rebalance(decision=pending, fill_date=day, traded_value=traded, fees=fees))
            pending = None

        benchmark = config.capital * float(np.mean(closes[i] / closes[first]))
        marks.append(DailyMark(date=day, equity=equity, benchmark=benchmark, cash=cash,
                               positions=dict(zip(symbols, positions, strict=True))))

        if (i - first) % config.rebalance_every == 0 and i + 1 < len(prices):
            signals = [
                model.from_closes(symbol, day, closes[:i + 1, column])
                for column, symbol in enumerate(symbols) for model in models
            ]
            window = returns.iloc[i - config.risk_window + 1:i + 1]
            pending = allocate(signals, weights, window, config.limits)

    return SimulationResult(settings=config, strategy=_summary(marks, "equity"),
                            benchmark=_summary(marks, "benchmark"), total_fees=sum(f.fees for f in fills),
                            marks=marks, rebalances=fills)

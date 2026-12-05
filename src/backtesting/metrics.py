from __future__ import annotations

from typing import Sequence

from .types import PerformanceMetrics, PortfolioValuePoint


class PerformanceMetricsCalculator:
    """Concrete metrics calculator like sharpe ratio, sortino ratio, max drawdown, etc."""

    def __init__(self, *, annual_trading_days: int = 252, annual_rf_rate: float = 0.0434) -> None:
        self.annual_trading_days = annual_trading_days
        self.annual_rf_rate = annual_rf_rate

    def update_metrics(self, metrics: PerformanceMetrics, values: Sequence[PortfolioValuePoint]) -> None:
        """Deprecated: mutate provided dict. Kept for backward compatibility."""
        computed = self.compute_metrics(values)
        if not computed:
            return
        metrics.update(computed)  # type: ignore[arg-type]

    def compute_metrics(self, values: Sequence[PortfolioValuePoint]) -> PerformanceMetrics:
        import pandas as pd
        import numpy as np

        result: PerformanceMetrics = {
            "sharpe_ratio": None, "sortino_ratio": None,
            "max_drawdown": None, "max_drawdown_date": None,
        }
        if not values:
            return result

        df = pd.DataFrame(values)
        if not {"Date", "Portfolio Value"}.issubset(df.columns):
            return result

        # Do not forward-fill missing prices or silently bridge an invalid
        # observation: this would manufacture returns and understate risk.
        equity = pd.to_numeric(df["Portfolio Value"], errors="coerce").astype(float)
        if len(equity) < 2 or not np.isfinite(equity).all():
            return result

        # Drawdown is meaningful with two observations, including a complete
        # loss. Return-based ratios require a strictly positive equity base.
        peaks = equity.cummax()
        if equity.iloc[0] > 0:
            drawdown = equity / peaks - 1.0
            minimum = float(drawdown.min())
            if np.isfinite(minimum):
                result["max_drawdown"] = minimum * 100.0
                if minimum < 0:
                    date = pd.to_datetime(df.loc[drawdown.idxmin(), "Date"], errors="coerce")
                    if pd.notna(date):
                        result["max_drawdown_date"] = date.strftime("%Y-%m-%d")

        if (equity <= 0).any() or self.annual_trading_days <= 0:
            return result

        returns = equity.pct_change(fill_method=None).iloc[1:]
        if len(returns) < 2 or not np.isfinite(returns).all():
            return result

        excess = returns - self.annual_rf_rate / self.annual_trading_days
        mean_excess = excess.mean()
        std_excess = excess.std()
        annualizer = np.sqrt(self.annual_trading_days)

        if np.isfinite(mean_excess) and np.isfinite(std_excess):
            sharpe = float(annualizer * mean_excess / std_excess) if std_excess > 1e-12 else 0.0
            if np.isfinite(sharpe):
                result["sharpe_ratio"] = sharpe

        # Downside deviation uses all periods, not the sample standard
        # deviation of only negative returns (which fails for one loss).
        downside_dev = float(np.sqrt(np.mean(np.minimum(excess, 0.0)**2)))
        if np.isfinite(mean_excess) and np.isfinite(downside_dev):
            if downside_dev > 1e-12:
                sortino = float(annualizer * mean_excess / downside_dev)
                if np.isfinite(sortino):
                    result["sortino_ratio"] = sortino
            elif mean_excess <= 0:
                result["sortino_ratio"] = 0.0
            # Positive return without measurable downside has an undefined
            # ratio. None serializes as JSON null rather than Infinity.

        return result

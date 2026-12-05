from datetime import datetime, timedelta

import json

import numpy as np
import pytest

from src.backtesting.metrics import PerformanceMetricsCalculator


def _build_values(values: list[float]):
    start = datetime(2024, 1, 1)
    points = []
    for i, v in enumerate(values):
        points.append({
            "Date": start + timedelta(days=i),
            "Portfolio Value": v,
            "Long Exposure": 0.0,
            "Short Exposure": 0.0,
            "Gross Exposure": 0.0,
            "Net Exposure": 0.0,
            "Long/Short Ratio": np.inf,
        })
    return points


def test_metrics_insufficient_data_no_update():
    calc = PerformanceMetricsCalculator()
    metrics = {"sharpe_ratio": None, "sortino_ratio": None, "max_drawdown": None}
    calc.update_metrics(metrics, _build_values([100_000.0]))
    assert metrics["sharpe_ratio"] is None
    assert metrics["sortino_ratio"] is None
    assert metrics["max_drawdown"] is None


def test_metrics_basic_sharpe_sortino_and_drawdown():
    calc = PerformanceMetricsCalculator(annual_trading_days=2, annual_rf_rate=0.0)
    # Values: up then down → non-zero volatility; drawdown occurs on last day
    vals = _build_values([100.0, 110.0, 99.0])
    metrics = {"sharpe_ratio": None, "sortino_ratio": None, "max_drawdown": None}
    calc.update_metrics(metrics, vals)
    assert metrics["sharpe_ratio"] is not None
    assert metrics["sortino_ratio"] is not None
    assert metrics["max_drawdown"] < 0.0
    assert isinstance(metrics.get("max_drawdown_date"), str)


def test_metrics_zero_volatility_sharpe_zero():
    calc = PerformanceMetricsCalculator(annual_trading_days=252, annual_rf_rate=0.0)
    # Constant portfolio value → zero volatility → Sharpe 0
    vals = _build_values([100.0, 100.0, 100.0, 100.0])
    metrics = {"sharpe_ratio": None, "sortino_ratio": None, "max_drawdown": None}
    calc.update_metrics(metrics, vals)
    assert metrics["sharpe_ratio"] == 0.0


def test_sortino_uses_all_periods_even_with_one_loss():
    calc = PerformanceMetricsCalculator(annual_trading_days=2, annual_rf_rate=0.0)
    metrics = calc.compute_metrics(_build_values([100.0, 120.0, 108.0]))
    # Returns are +20%, -10%; target downside deviation is sqrt(0.01 / 2).
    assert metrics["sortino_ratio"] == pytest.approx(1.0)
    assert metrics["max_drawdown"] == pytest.approx(-10.0)


def test_no_downside_is_json_safe():
    calc = PerformanceMetricsCalculator(annual_rf_rate=0.0)
    metrics = calc.compute_metrics(_build_values([100.0, 110.0, 125.0]))
    assert metrics["sortino_ratio"] is None
    assert metrics["max_drawdown"] == 0.0
    json.dumps(metrics, allow_nan=False)


def test_drawdown_available_before_ratios():
    metrics = PerformanceMetricsCalculator().compute_metrics(_build_values([100.0, 80.0]))
    assert metrics["sharpe_ratio"] is None
    assert metrics["sortino_ratio"] is None
    assert metrics["max_drawdown"] == pytest.approx(-20.0)
    assert metrics["max_drawdown_date"] == "2024-01-02"


@pytest.mark.parametrize("bad_value", [None, float("nan"), float("inf"), "invalid"])
def test_invalid_equity_does_not_create_returns(bad_value):
    metrics = PerformanceMetricsCalculator().compute_metrics(_build_values([100.0, bad_value, 120.0]))
    assert all(value is None for value in metrics.values())
    json.dumps(metrics, allow_nan=False)


def test_bankrupt_portfolio_keeps_drawdown_without_invalid_ratios():
    metrics = PerformanceMetricsCalculator().compute_metrics(_build_values([100.0, 0.0, 20.0]))
    assert metrics["sharpe_ratio"] is None
    assert metrics["sortino_ratio"] is None
    assert metrics["max_drawdown"] == -100.0


def test_string_dates_and_duplicate_dates_preserve_observation_order():
    points = _build_values([100.0, 120.0, 90.0])
    points[0]["Date"] = points[1]["Date"] = "2024-01-01"
    points[2]["Date"] = "2024-01-02"
    metrics = PerformanceMetricsCalculator().compute_metrics(points)
    assert metrics["max_drawdown"] == pytest.approx(-25.0)
    assert metrics["max_drawdown_date"] == "2024-01-02"

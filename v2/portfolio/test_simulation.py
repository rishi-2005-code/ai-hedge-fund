import numpy as np
import pandas as pd
import pytest

from v2.portfolio.simulation import SimulationConfig, _rebalance, simulate
from v2.risk.manager import RiskLimits


def sample(n=105):
    rng = np.random.default_rng(735)
    moves = rng.normal([.002, -.001, .001], .012, (n, 3))
    return pd.DataFrame(100 * (1 + moves).cumprod(axis=0), columns=["A", "B", "C"],
                        index=np.busday_offset("2024-01-02", np.arange(n)).astype(str))


def test_fee_budget_includes_reductions_and_short_reversals():
    positions, traded, fee = _rebalance(100, np.array([-100.]), np.array([1.]), .01)
    assert positions[0] == pytest.approx(99 / 1.01)
    assert traded == pytest.approx(100 + positions[0])
    assert fee == pytest.approx(traded * .01)
    assert positions[0] + fee == pytest.approx(100)


def test_fill_is_after_decision_and_only_later_returns_accrue():
    frame = sample(66)[["A"]]
    frame.iloc[64, 0] = frame.iloc[63, 0] * 2
    frame.iloc[65, 0] = frame.iloc[64, 0] * 1.1
    result = simulate(frame, SimulationConfig(capital=1000, fee_bps=0, momentum_weight=1))
    fill, = result.rebalances
    first, second, last = result.marks
    assert first.date == fill.decision.date
    assert second.date == fill.fill_date
    assert second.equity == first.equity == 1000
    assert 0 < second.positions["A"] <= 300
    assert last.equity == pytest.approx(1000 + .1 * second.positions["A"])
    assert last.benchmark == pytest.approx(2200)


def test_future_prices_cannot_change_historical_decisions_or_nav():
    prices = sample()
    later = prices.copy()
    later.iloc[85:] *= [4, .1, 1.2]
    expected, changed = simulate(prices), simulate(later)
    assert expected.marks[:22] == changed.marks[:22]
    assert expected.rebalances[:5] == changed.rebalances[:5]
    assert expected.marks[-1] != changed.marks[-1]


@pytest.mark.parametrize("short", [False, True])
def test_daily_ledger_and_executed_limits(short):
    limits = RiskLimits(max_position=.25, max_gross=.65, allow_short=short)
    result = simulate(sample(), SimulationConfig(limits=limits, fee_bps=12))
    fills = {f.fill_date: f for f in result.rebalances}
    assert result.total_fees == pytest.approx(sum(f.traded_value for f in fills.values()) * .0012)
    assert result.total_fees > 0
    for mark in result.marks:
        assert mark.cash + sum(mark.positions.values()) == pytest.approx(mark.equity)
        if mark.date in fills:
            weights = {s: value / mark.equity for s, value in mark.positions.items()}
            assert weights == pytest.approx(fills[mark.date].decision.target.weights)
            assert sum(map(abs, weights.values())) <= .65 + 1e-12
            assert max(map(abs, weights.values())) <= .25 + 1e-12
            if not short:
                assert min(weights.values()) >= 0


def test_cash_only_is_stable_and_serializable():
    frame = sample()
    frame[:] = 100
    result = simulate(frame)
    assert result.total_fees == 0
    assert result.strategy.total_return == result.benchmark.total_return == 0
    assert result == type(result).model_validate_json(result.model_dump_json())


def test_rejects_missing_prices_duplicate_sessions_and_short_histories():
    frame = sample()
    with pytest.raises(ValueError, match="Duplicate"):
        simulate(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="at least"):
        simulate(frame.head(65))
    frame.iloc[33, 2] = np.nan
    with pytest.raises(ValueError, match=f"C on {frame.index[33]}"):
        simulate(frame)


def test_analysts_share_an_evaluation_period_and_accept_datetime_indexes():
    frame = sample()
    frame.index = pd.to_datetime(frame.index)
    reports = [simulate(frame, SimulationConfig(momentum_weight=w)) for w in (0, .65, 1)]
    assert len({report.marks[0].date for report in reports}) == 1
    assert all(report.benchmark == reports[0].benchmark for report in reports)
    assert len({report.strategy.total_return for report in reports}) == 3


def test_unchanged_positions_do_not_incur_turnover():
    holdings = np.array([25., -50.])
    _, traded, fees = _rebalance(100, holdings, holdings / 100, .001)
    assert traded == fees == 0

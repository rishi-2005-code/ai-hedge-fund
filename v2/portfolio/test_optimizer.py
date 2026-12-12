import numpy as np
import pandas as pd
import pytest

from v2.models import Signal
from v2.portfolio.optimizer import allocate
from v2.risk.manager import RiskLimits


def vote(ticker, value, name="one", **metadata):
    return Signal(ticker=ticker, date="2025-01-03", model_name=name, value=value, metadata=metadata)


RETURNS = pd.DataFrame({"A": [-.01, .01, 0], "B": [-.02, .02, 0]},
                       index=["2025-01-01", "2025-01-02", "2025-01-03"])
LOOSE = RiskLimits(max_position=1, max_annual_volatility=1, allow_short=True)


def test_signed_inverse_volatility_preserves_conviction_and_ticker_alignment():
    votes = [vote("B", -.6), vote("A", .6)]
    for frame in (RETURNS, RETURNS[["B", "A"]]):
        decision = allocate(votes, {"one": 1}, frame, LOOSE)
        assert decision.target.weights == pytest.approx({"A": .4, "B": -.2})
        assert decision.target.expected_risk == pytest.approx(0, abs=1e-12)


def test_explicit_abstention_is_distinct_from_a_neutral_vote():
    votes = [vote("A", 1), vote("A", 0, "two", abstained=True), vote("B", 1), vote("B", 0, "two")]
    decision = allocate(votes, {"one": 3, "two": 1}, RETURNS, LOOSE)
    assert decision.views["A"].composite_score == 1
    assert decision.views["B"].composite_score == .75


def test_uncertain_and_unpriceable_positions_stay_in_cash():
    votes = [vote("A", 1), vote("B", -1)]
    decision = allocate(votes, {"one": 1}, RETURNS.assign(A=0), RiskLimits())
    assert decision.target.weights == {"A": 0, "B": 0}
    assert decision.target.expected_risk == 0


def test_limits_bind_on_concentrated_correlated_positions():
    desired = {"A": 1.0, "B": .2, "C": -.5}
    returns = np.tile([[-.03], [.03]], (1, 3))
    capped = RiskLimits(max_position=.3, max_gross=.4, max_annual_volatility=1).constrain(desired, returns)
    assert capped.weights == pytest.approx({"A": .24, "B": .16, "C": 0})
    scaled = RiskLimits(max_annual_volatility=.1).constrain(desired, returns)
    assert scaled.expected_risk == pytest.approx(.1)
    assert np.std(returns @ list(scaled.weights.values()), ddof=1) * np.sqrt(252) == pytest.approx(.1)


@pytest.mark.parametrize("votes", [
    [vote("A", 1)], [vote("A", 1), vote("A", 0)], [vote("B", float("nan")), vote("A", 1)],
    [vote("A", 1).model_copy(update={"date": "2025-01-04"}), vote("B", 1)],
])
def test_inconsistent_analyst_batches_raise(votes):
    with pytest.raises(ValueError):
        allocate(votes, {"one": 1}, RETURNS, LOOSE)

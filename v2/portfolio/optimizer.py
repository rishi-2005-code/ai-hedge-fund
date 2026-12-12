"""Blend dated analyst signals and size positions by trailing volatility."""

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel

from v2.models import PortfolioTarget, QuantSignals, Signal
from v2.risk.manager import RiskLimits


class Allocation(BaseModel):
    date: str
    views: dict[str, QuantSignals]
    annual_volatility: dict[str, float]
    requested_weights: dict[str, float]
    target: PortfolioTarget


def allocate(
    signals: list[Signal],
    model_weights: dict[str, float],
    returns: pd.DataFrame,
    limits: RiskLimits,
) -> Allocation:
    """Use aligned, ISO-date indexed simple returns through the signal close."""
    if not model_weights or any(not math.isfinite(w) or w <= 0 for w in model_weights.values()):
        raise ValueError("Each analyst must have a positive finite weight")
    if (returns.empty or len(returns) < 2 or not returns.index.is_monotonic_increasing
            or not returns.index.is_unique or not returns.columns.is_unique):
        raise ValueError("Expected distinct tickers and at least two ordered, unique return dates")
    values = returns.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite return in portfolio history")

    day = str(returns.index[-1])
    views = {ticker: QuantSignals(ticker=ticker, date=day) for ticker in returns}
    for signal in signals:
        if signal.date != day or signal.ticker not in views or signal.model_name not in model_weights:
            raise ValueError("Signal does not match the decision date, universe or analyst configuration")
        if not -1 <= signal.value <= 1:
            raise ValueError("Signal conviction must be in [-1, 1]")
        group = views[signal.ticker].signals
        if signal.model_name in group:
            raise ValueError(f"Duplicate signal for {signal.ticker} from {signal.model_name}")
        group[signal.model_name] = signal

    volatility = dict(zip(views, values.std(axis=0, ddof=1) * math.sqrt(252), strict=True))
    scores = {}
    for ticker, view in views.items():
        if view.signals.keys() != model_weights.keys():
            raise ValueError(f"Missing analyst signal for {ticker}")
        active = {name: s.value for name, s in view.signals.items() if not s.metadata.get("abstained")}
        total = math.fsum(model_weights[name] for name in active)
        vote = math.fsum(model_weights[name] * value for name, value in active.items())
        view.composite_score = vote / total if total else 0.0
        score = view.composite_score if limits.allow_short else max(0.0, view.composite_score)
        scores[ticker] = score if volatility[ticker] > 1e-10 else 0.0

    # Preserve absolute conviction. A lone weak vote cannot spend the entire budget.
    raw = {ticker: score / volatility[ticker] if score else 0.0 for ticker, score in scores.items()}
    norm = math.fsum(abs(x) for x in raw.values())
    budget = max(abs(x) for x in scores.values())
    requested = {ticker: float(x / norm * budget) if norm else 0.0 for ticker, x in raw.items()}
    return Allocation(date=day, views=views, annual_volatility=volatility,
                      requested_weights=requested, target=limits.constrain(requested, values))

"""Deterministic constraints for simulated portfolio targets."""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from v2.models import PortfolioTarget


class RiskLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_position: float = Field(default=0.30, gt=0, le=1)
    max_gross: float = Field(default=1.0, gt=0, le=1)
    max_annual_volatility: float = Field(default=0.15, gt=0)
    allow_short: bool = False

    def constrain(self, requested: dict[str, float], daily_returns: np.ndarray) -> PortfolioTarget:
        """Apply target limits. Return columns must match requested ticker order."""
        weights = np.array(list(requested.values()), dtype=float)
        returns = np.asarray(daily_returns, dtype=float)
        if returns.ndim != 2 or returns.shape[1] != weights.size or len(returns) < 2:
            raise ValueError("Expected at least two sessions and one return column per ticker")
        if not np.isfinite(returns).all() or not np.isfinite(weights).all():
            raise ValueError("Returns and weights must be finite")

        floor = -self.max_position if self.allow_short else 0.0
        weights = np.clip(weights, floor, self.max_position)
        gross = float(np.abs(weights).sum())
        if gross > self.max_gross:
            weights *= self.max_gross / gross

        # Project the same holdings onto every historical day to retain correlations.
        risk = float(np.std(returns @ weights, ddof=1)) * math.sqrt(252)
        if risk > self.max_annual_volatility:
            weights *= self.max_annual_volatility / risk
            risk = self.max_annual_volatility
        return PortfolioTarget(weights=dict(zip(requested, weights, strict=True)), expected_risk=risk)

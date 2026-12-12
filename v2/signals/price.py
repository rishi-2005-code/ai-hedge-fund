"""Price analysts shared by the single-ticker and portfolio simulators."""

from abc import abstractmethod
from datetime import date as Date, timedelta

import numpy as np

from v2.data.protocol import DataClient
from v2.models import Signal
from v2.signals.base import QuantModel


class PriceModel(QuantModel):
    """Evaluate a trailing close window, fetched or already in memory."""

    @property
    @abstractmethod
    def window(self) -> int:
        """Required number of closing prices."""

    def predict(self, ticker: str, date: str, data_client: DataClient) -> Signal:
        start = (Date.fromisoformat(date) - timedelta(days=2 * self.window + 10)).isoformat()
        by_day = {}
        for bar in data_client.get_prices(ticker, start, date):
            day = bar.time[:10]
            if start <= day <= date:
                if day in by_day and by_day[day] != bar.close:
                    raise ValueError(f"Conflicting closes for {ticker} on {day}")
                by_day[day] = bar.close
        closes = np.array([by_day[day] for day in sorted(by_day)])
        return self.from_closes(ticker, date, closes)

    def from_closes(self, ticker: str, date: str, closes: np.ndarray) -> Signal:
        """Use chronological closes ending on or before the supplied date."""
        prices = np.asarray(closes[-self.window:], dtype=float)
        if prices.ndim != 1 or not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"Expected positive finite daily closes for {ticker}")
        if prices.size < self.window:
            return Signal(model_name=self.name, ticker=ticker, date=date, value=0,
                          reasoning=f"Need {self.window} closes, received {prices.size}",
                          metadata={"abstained": True})
        value, reason, components = self._score(prices)
        return Signal(model_name=self.name, ticker=ticker, date=date, value=value,
                      reasoning=reason, components=components)

    @abstractmethod
    def _score(self, prices: np.ndarray) -> tuple[float, str, dict[str, float]]:
        """Return conviction, explanation, and inputs for the decision log."""


class MomentumModel(PriceModel):
    """Scale a 63-session trend by its realized daily variation."""

    name = "momentum"
    window = 64

    def _score(self, prices):
        changes = np.diff(np.log(prices))
        move = float(changes.sum())
        variation = float(np.linalg.norm(changes))
        score = float(np.tanh(move / variation)) if variation else 0.0
        return score, f"63-session price return {np.expm1(move):+.2%}", {
            "log_return": move, "root_sum_squared_returns": variation,
        }


class MeanReversionModel(PriceModel):
    """Fade the latest close's deviation from the previous 20 closes."""

    name = "mean_reversion"
    window = 21

    def _score(self, prices):
        history = prices[:-1]
        mean = float(history.mean())
        std = float(history.std(ddof=1))
        if std <= mean * 1e-12:
            return 0.0, "Previous 20 closes have no measurable variation", {"mean": mean, "std": std}
        z = float((prices[-1] - mean) / std)
        return float(-np.tanh(z / 2)), f"Close is {z:+.2f} standard deviations from the prior mean", {
            "mean": mean, "std": std, "z_score": z,
        }

from __future__ import annotations

import math
import pandas as pd

from src.tools.api import get_price_data


class BenchmarkCalculator:
    def get_return_pct(self, ticker: str, start_date: str, end_date: str) -> float | None:
        """Compute simple buy-and-hold return % for ticker from start_date to end_date.

        Return is (last_close / first_close - 1) * 100, or None if unavailable.
        """
        try:
            df = get_price_data(ticker, start_date, end_date)
            if df.empty or "close" not in df or len(df) < 2:
                return None
            if "time" in df.columns:
                dates = pd.to_datetime(df["time"], errors="coerce", utc=True)
                if dates.isna().any() or dates.duplicated().any():
                    return None
                df = df.assign(_benchmark_date=dates).sort_values("_benchmark_date")
            elif isinstance(df.index, pd.DatetimeIndex):
                if df.index.hasnans or df.index.has_duplicates:
                    return None
                df = df.sort_index()
            first = float(df.iloc[0]["close"])
            last = float(df.iloc[-1]["close"])
            if not (math.isfinite(first) and math.isfinite(last) and first > 0 and last > 0):
                return None
            result = (last / first - 1.0) * 100.0
            return result if math.isfinite(result) else None
        except Exception:
            return None



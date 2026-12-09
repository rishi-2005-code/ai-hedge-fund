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
            start = pd.to_datetime(start_date, errors="coerce", utc=True)
            end = pd.to_datetime(end_date, errors="coerce", utc=True)
            if pd.isna(start) or pd.isna(end) or start > end:
                return None
            # Date-only inputs include the entire end day.
            end_exclusive = end.normalize() + pd.Timedelta(days=1)
            df = get_price_data(ticker, start_date, end_date)
            if df.empty or "close" not in df or len(df) < 2:
                return None
            if "time" in df.columns:
                dates = pd.to_datetime(df["time"], errors="coerce", utc=True, format="mixed")
                if dates.isna().any() or dates.duplicated().any():
                    return None
                df = df.assign(_benchmark_date=dates)
                df = df[(df["_benchmark_date"] >= start) & (df["_benchmark_date"] < end_exclusive)].sort_values("_benchmark_date")
            elif isinstance(df.index, pd.DatetimeIndex):
                if df.index.hasnans or df.index.has_duplicates:
                    return None
                dates = pd.to_datetime(df.index, utc=True)
                df = df[(dates >= start) & (dates < end_exclusive)].sort_index()
            if len(df) < 2:
                return None
            closes = pd.to_numeric(df["close"], errors="coerce")
            if not all(math.isfinite(float(p)) and p > 0 for p in closes):
                return None
            first = float(closes.iloc[0])
            last = float(closes.iloc[-1])
            if not (math.isfinite(first) and math.isfinite(last) and first > 0 and last > 0):
                return None
            result = (last / first - 1.0) * 100.0
            return result if math.isfinite(result) else None
        except Exception:
            return None



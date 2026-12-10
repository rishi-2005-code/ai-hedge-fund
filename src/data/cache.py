from copy import deepcopy
from threading import RLock

class Cache:
    """In-memory cache for API responses."""

    def __init__(self):
        self._lock = RLock()
        self._prices_cache: dict[str, list[dict[str, any]]] = {}
        self._financial_metrics_cache: dict[str, list[dict[str, any]]] = {}
        self._line_items_cache: dict[str, list[dict[str, any]]] = {}
        self._insider_trades_cache: dict[str, list[dict[str, any]]] = {}
        self._company_news_cache: dict[str, list[dict[str, any]]] = {}

    def _merge_data(self, existing: list[dict] | None, new_data: list[dict], key_field: str) -> list[dict]:
        """Merge existing and new data, avoiding duplicates based on a key field."""
        # First occurrence wins, including duplicates within a single batch.
        # Keep the cached list independent of the caller's input list.
        merged = []
        seen = set()
        for item in (existing or []):
            key = item[key_field]
            if key not in seen:
                merged.append(deepcopy(item))
                seen.add(key)
        for item in new_data:
            key = item[key_field]
            if key not in seen:
                merged.append(deepcopy(item))
                seen.add(key)
        return merged

    def get_prices(self, ticker: str) -> list[dict[str, any]] | None:
        """Get cached price data if available."""
        with self._lock:
            return deepcopy(self._prices_cache.get(ticker))

    def set_prices(self, ticker: str, data: list[dict[str, any]]):
        """Append new price data to cache."""
        with self._lock:
            self._prices_cache[ticker] = self._merge_data(self._prices_cache.get(ticker), data, key_field="time")

    def get_financial_metrics(self, ticker: str) -> list[dict[str, any]]:
        """Get cached financial metrics if available."""
        with self._lock:
            return deepcopy(self._financial_metrics_cache.get(ticker))

    def set_financial_metrics(self, ticker: str, data: list[dict[str, any]]):
        """Append new financial metrics to cache."""
        with self._lock:
            self._financial_metrics_cache[ticker] = self._merge_data(self._financial_metrics_cache.get(ticker), data, key_field="report_period")

    def get_line_items(self, ticker: str) -> list[dict[str, any]] | None:
        """Get cached line items if available."""
        with self._lock:
            return deepcopy(self._line_items_cache.get(ticker))

    def set_line_items(self, ticker: str, data: list[dict[str, any]]):
        """Append new line items to cache."""
        with self._lock:
            self._line_items_cache[ticker] = self._merge_data(self._line_items_cache.get(ticker), data, key_field="report_period")

    def get_insider_trades(self, ticker: str) -> list[dict[str, any]] | None:
        """Get cached insider trades if available."""
        with self._lock:
            return deepcopy(self._insider_trades_cache.get(ticker))

    def set_insider_trades(self, ticker: str, data: list[dict[str, any]]):
        """Append new insider trades to cache."""
        with self._lock:
            self._insider_trades_cache[ticker] = self._merge_data(self._insider_trades_cache.get(ticker), data, key_field="filing_date")  # Could also use transaction_date if preferred

    def get_company_news(self, ticker: str) -> list[dict[str, any]] | None:
        """Get cached company news if available."""
        with self._lock:
            return deepcopy(self._company_news_cache.get(ticker))

    def set_company_news(self, ticker: str, data: list[dict[str, any]]):
        """Append new company news to cache."""
        with self._lock:
            self._company_news_cache[ticker] = self._merge_data(self._company_news_cache.get(ticker), data, key_field="date")


# Global cache instance
_cache = Cache()


def get_cache() -> Cache:
    """Get the global cache instance."""
    return _cache

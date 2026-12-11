"""Regression tests for the event-study pipeline with in-memory market data."""

from datetime import date, timedelta

import numpy as np
import pytest

from v2.data.models import EarningsData, EarningsRecord, Price
from v2.event_study import compute_car


def filing(day, *, ticker="TEST", label="BEAT", **kwargs):
    return EarningsRecord(
        ticker=ticker, report_period=(day - timedelta(days=10)).isoformat(),
        filing_date=day.isoformat(), source_type="8-K",
        quarterly=EarningsData(eps_surprise=label), **kwargs,
    )


class StudyData:
    def __init__(self, records, prices):
        self.records = records
        self.prices = prices
        self.price_calls = []
        self.filing_calls = []

    def get_earnings_history(self, ticker, limit):
        self.filing_calls.append(ticker)
        return self.records.get(ticker, [])[:limit]

    def get_prices(self, ticker, start_date, end_date):
        self.price_calls.append((ticker, start_date, end_date))
        return [bar for bar in self.prices.get(ticker, []) if start_date <= bar.time <= end_date]


def prices(start="2024-01-02", count=315):
    days = np.busday_offset(start, np.arange(count))
    return [Price(time=str(day), open=100+i, high=101+i, low=99+i, close=100+i, volume=100)
            for i, day in enumerate(days)]


def test_unusable_filing_dates_and_labels_do_not_enter_the_sample():
    bars = prices()
    day = date.fromisoformat(bars[265].time)
    good = filing(day)
    records = [filing(day, label="UNKNOWN"), good.model_copy(update={"filing_date": None}),
               good.model_copy(update={"report_period": (day + timedelta(days=1)).isoformat()})]
    client = StudyData({"TEST": records}, {"SPY": bars, "TEST": bars})
    result = compute_car(["TEST"], client, require_eps_surprise=True)
    assert result.events == []
    assert result.skipped_tickers == ["TEST"]
    assert all(ticker != "TEST" for ticker, _, _ in client.price_calls)

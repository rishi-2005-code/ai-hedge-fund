"""Event study engine — compute CARs around earnings announcements.

This is the main orchestration module. The pipeline:

    1. Select earnings filings and fetch benchmark prices over their combined date range.
    2. For each eligible ticker:
       a. Fetch stock prices over its own estimation and event windows.
       b. Align stock returns with the benchmark.
       c. For each earnings event:
          - Fit market model on estimation window [-250, -11].
          - Compute abnormal returns on event window [0, +20].
          - Sum to get CARs for [0,+1], [0,+5], [0,+20].
    3. Aggregate CARs cross-sectionally, segmented by source_type.
    4. Return EventStudyResult with per-event detail + aggregate stats.

Usage:
    from v2.data import FDClient
    from v2.event_study import compute_car

    with FDClient() as fd:
        result = compute_car(["AAPL", "MSFT"], fd, earnings_limit=12)
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np

from v2.data.protocol import DataClient
from v2.data.models import EarningsRecord, Price
from v2.event_study.models import (
    AggregateResult,
    EventCAR,
    EventStudyResult,
    WindowStats,
)
from v2.event_study.stats import (
    bootstrap_ci,
    compute_abnormal_returns,
    fit_market_model,
    sum_car,
    ttest_cars,
)

logger = logging.getLogger(__name__)

# --- Configuration ---
# These could become function params later, but are constants for v0.

_MARKET_TICKER = "SPY"             # market proxy for the market model
_ESTIMATION_START = -250           # start of estimation window (trading days before event)
_ESTIMATION_END = -11              # end of estimation window (10-day buffer avoids contamination)
_MIN_ESTIMATION_DAYS = 200         # skip events without enough pre-event price history
_MAX_EVENT_WINDOW = 20             # widest post-event window (day 0 through day +20)
_RETROSPECTIVE_CUTOFF_DAYS = 45    # max days between filing_date and report_period
_CAR_WINDOWS = [(0, 1), (0, 5), (0, 20)]  # the three event windows we compute CARs for


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_car(
    tickers: list[str],
    data_client: DataClient,
    *,
    earnings_limit: int = 12,
    market_ticker: str = _MARKET_TICKER,
    n_bootstrap: int = 10_000,
    rng_seed: int | None = None,
    require_eps_surprise: bool = False,
    as_of: date | None = None,
) -> EventStudyResult:
    """Compute CARs for earnings events across multiple tickers.

    This is the main entry point. It:
    1. Fetches SPY prices once (shared across all tickers).
    2. Loops through tickers, computing per-event CARs.
    3. Aggregates results cross-sectionally by source_type.

    Args:
        tickers:              List of stock ticker symbols.
        data_client:            Data provider (any DataClient; FDClient in production).
        earnings_limit:       Recent earnings periods fetched per ticker before filtering.
        as_of:                Last observable filing and closing-price date (default today).
        market_ticker:        Market benchmark ticker (default "SPY").
        n_bootstrap:          Number of bootstrap resamples for CIs.
        rng_seed:             Seed for bootstrap reproducibility (None = random).
        require_eps_surprise: If True, only include events with BEAT/MISS/MEET label.

    Returns:
        EventStudyResult with per-event CARs, aggregate stats, and skipped tickers.
    """
    if type(n_bootstrap) is not int or n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer")
    cutoff = as_of if as_of is not None else date.today()
    if cutoff > date.today():
        raise ValueError("as_of cannot be in the future")
    if type(earnings_limit) is not int or earnings_limit <= 0:
        raise ValueError("earnings_limit must be a positive integer")
    tickers = list(dict.fromkeys(symbol.strip().upper() for symbol in tickers))
    if "" in tickers:
        raise ValueError("ticker symbols must be nonempty")
    filings = {}
    windows = {}
    for ticker in tickers:
        records = _filter_retrospective(data_client.get_earnings_history(ticker, limit=earnings_limit))
        records = [r for r in records if _parse_date(r.filing_date) <= cutoff]
        if require_eps_surprise:
            records = [r for r in records if r.quarterly and r.quarterly.eps_surprise in {"BEAT", "MISS", "MEET"}]
        if records:
            # A filing can report more than one period. Without an accession ID,
            # only collapse rows whose complete contents match.
            unique = {}
            for record in records:
                key = (record.report_period, record.accession_number or record.model_dump_json())
                unique.setdefault(key, record)
            filings[ticker] = list(unique.values())
            days = [_parse_date(r.filing_date) for r in records]
            windows[ticker] = (
                (min(days) - timedelta(days=400)).isoformat(),
                min(max(days) + timedelta(days=35), cutoff).isoformat(),
            )
    if not windows:
        return EventStudyResult(skipped_tickers=list(tickers))

    # Share one benchmark request across all estimation and event windows.
    first = min(start for start, _ in windows.values())
    last = max(end for _, end in windows.values())
    market_prices = data_client.get_prices(market_ticker, first, last)
    if not market_prices:
        logger.warning("No prices returned for benchmark %s", market_ticker)
        return EventStudyResult(skipped_tickers=list(tickers))
    market_closes = _daily_closes(market_ticker, market_prices, first, last)

    all_events: list[EventCAR] = []
    skipped: list[str] = []

    for ticker in tickers:
        if ticker not in filings:
            skipped.append(ticker)
            continue
        events = _compute_ticker_events(
            ticker, data_client, market_closes, filings[ticker], *windows[ticker],
        )
        if events:
            all_events.extend(events)
        else:
            skipped.append(ticker)

    # Cross-sectional aggregation: mean CAR, t-test, bootstrap CI, by source_type
    aggregates = _aggregate(all_events, n_bootstrap, rng_seed)

    return EventStudyResult(
        events=all_events, aggregates=aggregates, skipped_tickers=skipped,
    )


# ---------------------------------------------------------------------------
# Per-ticker processing
# ---------------------------------------------------------------------------

def _compute_ticker_events(
    ticker: str,
    data_client: DataClient,
    spy_closes: dict[str, float],
    records: list[EarningsRecord],
    price_start: str,
    price_end: str,
) -> list[EventCAR]:
    """Fit events for one ticker against the shared benchmark history."""
    stock_prices = data_client.get_prices(ticker, price_start, price_end)
    if not stock_prices:
        return []

    # Step 4: Build aligned return series.
    # The benchmark defines sessions. Keep stock gaps on that calendar so a
    # multi-session price change cannot be labeled as a one-session return.
    stock_closes = _daily_closes(ticker, stock_prices, price_start, price_end)
    trading_days = sorted(d for d in spy_closes if price_start <= d <= price_end)
    if len(trading_days) < 2:
        return []

    # Convert aligned closes to numpy arrays in date order
    stock_close_arr = np.array([stock_closes.get(d, np.nan) for d in trading_days])
    spy_close_arr = np.array([spy_closes[d] for d in trading_days])

    # Simple daily returns: r_t = (P_t - P_{t-1}) / P_{t-1}
    # returns[i] is the return "on" trading_days[i+1]
    stock_returns = np.diff(stock_close_arr) / stock_close_arr[:-1]
    spy_returns = np.diff(spy_close_arr) / spy_close_arr[:-1]
    return_days = trading_days[1:]  # each return corresponds to this date

    # Index for O(1) lookup: date string -> position in return_days
    day_to_idx = {d: i for i, d in enumerate(return_days)}

    # Step 5: Process each earnings event
    events: list[EventCAR] = []
    for record in records:
        event = _process_event(
            record, stock_returns, spy_returns, return_days, day_to_idx,
        )
        if event is not None:
            events.append(event)

    return events


# ---------------------------------------------------------------------------
# Per-event processing
# ---------------------------------------------------------------------------

def _process_event(
    record: EarningsRecord,
    stock_returns: np.ndarray,
    spy_returns: np.ndarray,
    return_days: list[str],
    day_to_idx: dict[str, int],
) -> EventCAR | None:
    """Process a single earnings event into an EventCAR.

    Returns None if the event is skipped (not enough data, can't find
    the event date in the trading calendar, etc.).

    The pipeline for one event:
    1. Find event day 0 in the trading day index.
    2. Extract estimation window [-250, -11] for market model OLS.
    3. Fit alpha, beta.
    4. Extract event window [0, +20] for abnormal returns.
    5. Compute daily AR and cumulate into CARs for each window.
    """
    event_date_str = record.filing_date

    # Find day 0: the trading day on or immediately after the filing date.
    # (Filing may land on a weekend/holiday — snap to next trading day.)
    event_idx = _find_event_idx(event_date_str, return_days, day_to_idx)
    if event_idx is None:
        return None

    # Estimation window: [-250, -11] trading days relative to event.
    # The 10-day buffer (-11 instead of -1) prevents pre-announcement
    # drift / leakage from contaminating the alpha/beta estimates.
    est_start = max(0, event_idx + _ESTIMATION_START)
    est_end = event_idx + _ESTIMATION_END
    if est_end < est_start:
        return None

    stock_est = stock_returns[est_start : est_end + 1]
    spy_est = spy_returns[est_start : est_end + 1]
    paired = np.isfinite(stock_est) & np.isfinite(spy_est)
    stock_est, spy_est = stock_est[paired], spy_est[paired]
    if len(stock_est) < _MIN_ESTIMATION_DAYS:
        return None

    # Fit market model: R_stock = alpha + beta * R_spy
    model = fit_market_model(stock_est, spy_est)

    # Event window: [0, +20] trading days starting from event day.
    # May be shorter if the event is too recent.
    evt_start = event_idx
    evt_end = min(event_idx + _MAX_EVENT_WINDOW, len(stock_returns) - 1)
    stock_evt = stock_returns[evt_start : evt_end + 1]
    spy_evt = spy_returns[evt_start : evt_end + 1]

    # A cumulative path is observable only through its first missing session.
    missing = np.flatnonzero(~np.isfinite(stock_evt) | ~np.isfinite(spy_evt))
    if missing.size:
        stop = int(missing[0])
        if stop == 0:
            return None
        stock_evt, spy_evt = stock_evt[:stop], spy_evt[:stop]

    # Abnormal returns: what the stock did minus what the market model predicted
    daily_ar = compute_abnormal_returns(stock_evt, spy_evt, model.alpha, model.beta)

    # Cumulate ARs into CARs for each window.
    # If not enough post-event days for a window, set that CAR to None.
    n_days = len(daily_ar)
    cars: dict[str, float | None] = {}
    for start, end in _CAR_WINDOWS:
        if end < n_days:
            cars[f"car_{start}_{end}"] = sum_car(daily_ar, start, end)
        else:
            cars[f"car_{start}_{end}"] = None

    # Pull EPS surprise from the quarterly data (if available)
    eps_surprise = None
    if record.quarterly is not None:
        eps_surprise = record.quarterly.eps_surprise

    return EventCAR(
        ticker=record.ticker,
        event_date=event_date_str,
        source_type=record.source_type,
        report_period=record.report_period,
        eps_surprise=eps_surprise,
        market_model=model,
        daily_ar=[float(x) for x in daily_ar],
        car_0_1=cars["car_0_1"],
        car_0_5=cars["car_0_5"],
        car_0_20=cars["car_0_20"],
    )


# ---------------------------------------------------------------------------
# Cross-sectional aggregation
# ---------------------------------------------------------------------------

def _aggregate(
    events: list[EventCAR],
    n_bootstrap: int,
    rng_seed: int | None,
) -> list[AggregateResult]:
    """Aggregate CARs across events, segmented by source_type.

    For each source_type group (e.g. all 8-K events):
      - For each window ([0,+1], [0,+5], [0,+20]):
        - Collect all non-null CARs
        - Compute mean, std, t-test, bootstrap CI
        - Build a WindowStats

    Segmenting by source_type is the built-in robustness check:
    8-K events have precise announcement dates, so CARs should be
    sharper. 10-Q/K filing dates lag by 0-45 days, diluting the signal.
    """
    if not events:
        return []

    # Group events by source_type
    groups: dict[str, list[EventCAR]] = defaultdict(list)
    for e in events:
        groups[e.source_type].append(e)

    # Map window labels to EventCAR attribute names
    car_attr = {"[0,+1]": "car_0_1", "[0,+5]": "car_0_5", "[0,+20]": "car_0_20"}
    results: list[AggregateResult] = []

    for source_type in sorted(groups):
        group = groups[source_type]
        windows: list[WindowStats] = []

        for window_label, attr in car_attr.items():
            # Collect non-null CARs for this window
            values = [getattr(e, attr) for e in group if getattr(e, attr) is not None]
            if len(values) < 2:
                continue  # need at least 2 events for meaningful stats

            cars_arr = np.array(values)
            mean = float(cars_arr.mean())
            std = float(cars_arr.std(ddof=1))  # sample std (Bessel's correction)
            t, p = ttest_cars(cars_arr)
            ci = bootstrap_ci(cars_arr, n_bootstrap=n_bootstrap, rng_seed=rng_seed)

            windows.append(WindowStats(
                window=window_label,
                n_events=len(values),
                mean_car=mean,
                std_car=std,
                t_stat=t,
                p_value=p,
                ci=ci,
            ))

        results.append(AggregateResult(
            source_type=source_type, n_events=len(group), windows=windows,
        ))

    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _daily_closes(ticker: str, bars: list[Price], start: str, end: str) -> dict[str, float]:
    """Validate the requested daily bars before computing paired returns."""
    closes = {}
    for bar in bars:
        day = bar.time[:10]
        if not start <= day <= end:
            continue
        close = bar.close
        if not math.isfinite(close) or close <= 0:
            raise ValueError(f"Invalid closing price for {ticker} on {day}: {close}")
        if day in closes and closes[day] != close:
            raise ValueError(f"Conflicting closing prices for {ticker} on {day}")
        closes[day] = close
    return closes


def _parse_date(s: str) -> date:
    """Parse 'YYYY-MM-DD' string to a date object."""
    return datetime.strptime(s[:10], "%Y-%m-%d").date()


def _filter_retrospective(records: list[EarningsRecord]) -> list[EarningsRecord]:
    """Keep dated filings published 0 to 44 days after the report period.

    The ER extractor sometimes parses prior-period comparison data from
    a current 8-K, producing rows that look like a real Q4 event but are
    actually anchored on a Q1 filing date (e.g., GS: report_period=2025-12-31,
    filing_date=2026-04-13 → 103 days, clearly retrospective).

    Without this filter, CARs would be computed around the wrong dates.
    """
    kept: list[EarningsRecord] = []
    for r in records:
        if not r.filing_date:
            continue
        filing = _parse_date(r.filing_date)
        report = _parse_date(r.report_period)
        if 0 <= (filing - report).days < _RETROSPECTIVE_CUTOFF_DAYS:
            kept.append(r)
        else:
            logger.debug(
                "Filtered retrospective: %s %s filed %s (report %s, %d days)",
                r.ticker, r.source_type, r.filing_date, r.report_period,
                (filing - report).days,
            )
    return kept


def _find_event_idx(
    event_date: str,
    return_days: list[str],
    day_to_idx: dict[str, int],
) -> int | None:
    """Find index of event_date in return_days, snapping to next trading day.

    If filing_date falls on a weekend or market holiday, look ahead up to
    4 calendar days to find the next trading day. Returns None if no
    trading day is found within that range.
    """
    if event_date in day_to_idx:
        return day_to_idx[event_date]
    # Weekend/holiday — find next trading day
    d = _parse_date(event_date)
    for offset in range(1, 5):
        candidate = (d + timedelta(days=offset)).isoformat()
        if candidate in day_to_idx:
            return day_to_idx[candidate]
    return None

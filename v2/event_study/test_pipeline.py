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


def test_cli_forwards_requested_universe_benchmark_and_filters(monkeypatch, capsys):
    from unittest.mock import MagicMock, Mock
    from v2.event_study import __main__ as cli
    from v2.event_study.models import EventStudyResult

    context = MagicMock()
    study = Mock(return_value=EventStudyResult())
    monkeypatch.setattr(cli, "FDClient", lambda: context)
    monkeypatch.setattr(cli, "compute_car", study)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    monkeypatch.setattr("sys.argv", ["study", "IBM", "AMD", "--benchmark", "QQQ",
                                    "--earnings-limit", "24", "--seed", "7", "--include-unlabeled"])
    cli.main()
    study.assert_called_once_with(["IBM", "AMD"], context.__enter__.return_value,
                                  market_ticker="QQQ", earnings_limit=24,
                                  rng_seed=7, require_eps_surprise=False, as_of=date.today(), n_bootstrap=10_000)
    assert "0 earnings events" in capsys.readouterr().out


def test_pre_2023_filings_use_one_benchmark_request_covering_the_whole_sample():
    bars = prices(start="2019-01-02", count=330)
    first_day, last_day = (date.fromisoformat(bars[i].time) for i in (260, 295))
    records = {"A": [filing(first_day, ticker="A")], "B": [filing(last_day, ticker="B")]}
    client = StudyData(records, {symbol: bars for symbol in ("A", "B", "QQQ")})
    result = compute_car(["A", "B"], client, market_ticker="QQQ", n_bootstrap=20)
    assert {e.ticker for e in result.events} == {"A", "B"}
    assert [c for c in client.price_calls if c[0] == "QQQ"] == [
        ("QQQ", (first_day - timedelta(days=400)).isoformat(), (last_day + timedelta(days=35)).isoformat())]
    assert client.filing_calls == ["A", "B"]


def test_as_of_excludes_later_filings_and_prices_even_if_provider_ignores_range():
    bars = prices()
    day = date.fromisoformat(bars[265].time)
    later = date.fromisoformat(bars[280].time)

    class UnfilteredPrices(StudyData):
        def get_prices(self, ticker, start_date, end_date):
            super().get_prices(ticker, start_date, end_date)
            return self.prices[ticker]

    client = UnfilteredPrices({"TEST": [filing(day), filing(later)]}, {"TEST": bars, "SPY": bars})
    result = compute_car(["TEST"], client, as_of=day)
    event, = result.events
    assert event.event_date == day.isoformat()
    assert len(event.daily_ar) == 1
    assert event.car_0_1 is None
    assert all(end == day.isoformat() for _, _, end in client.price_calls)


@pytest.mark.parametrize("accession", ["accession-1", None])
def test_repeated_symbols_and_filings_do_not_reweight_the_sample(accession):
    bars = prices()
    day = date.fromisoformat(bars[270].time)
    original = filing(day, accession_number=accession)
    other = original.model_copy(update={"source_type": "10-Q", "accession_number": "accession-2"})
    client = StudyData({"TEST": [original, original.model_copy(), other]}, {"TEST": bars, "SPY": bars})
    result = compute_car([" test ", "TEST"], client)
    assert [e.source_type for e in result.events] == ["8-K", "10-Q"]
    assert client.filing_calls == ["TEST"]
    assert [a.n_events for a in result.aggregates] == [1, 1]


@pytest.mark.parametrize(("count", "n_obs"), [(211, None), (212, 200), (225, 213), (300, 240)])
def test_partial_estimation_history_obeys_sample_minimum_and_buffer(count, n_obs):
    bars = prices(count=count)
    day = date.fromisoformat(bars[-1].time)
    client = StudyData({"TEST": [filing(day)]}, {"TEST": bars, "SPY": bars})
    result = compute_car(["TEST"], client)
    if n_obs is None:
        assert result.skipped_tickers == ["TEST"]
    else:
        event, = result.events
        assert event.market_model.n_obs == n_obs
        assert len(event.daily_ar) == 1
        assert event.car_0_20 is None


def test_stock_gaps_do_not_join_nonadjacent_closes_or_shift_event_windows():
    bars = prices()
    day = date.fromisoformat(bars[270].time)
    # Remove one estimation close and the event's third close (day +2).
    stock = [bar for i, bar in enumerate(bars) if i not in {100, 272}]
    client = StudyData({"TEST": [filing(day)]}, {"TEST": stock, "SPY": bars})
    event, = compute_car(["TEST"], client).events
    assert event.market_model.n_obs == 238
    assert len(event.daily_ar) == 2
    assert event.car_0_1 == pytest.approx(0, abs=1e-10)
    assert event.car_0_5 is None


def test_missing_stock_price_on_the_event_session_does_not_move_day_zero():
    bars = prices()
    day = date.fromisoformat(bars[270].time)
    client = StudyData({"TEST": [filing(day)]}, {"TEST": bars[:270] + bars[271:], "SPY": bars})
    assert compute_car(["TEST"], client).skipped_tickers == ["TEST"]


@pytest.mark.parametrize("ticker", ["TEST", "SPY"])
@pytest.mark.parametrize("close", [0, -1, float("nan"), float("inf")])
def test_invalid_stock_or_benchmark_close_identifies_the_observation(ticker, close):
    bars = prices()
    day = date.fromisoformat(bars[270].time)
    bad = list(bars)
    bad[155] = bad[155].model_copy(update={"close": close})
    series = {"TEST": bars, "SPY": bars, ticker: bad}
    with pytest.raises(ValueError, match=f"{ticker} on {bars[155].time}"):
        compute_car(["TEST"], StudyData({"TEST": [filing(day)]}, series))


def test_duplicate_daily_bars_must_agree_to_produce_an_event():
    bars = prices()
    day = date.fromisoformat(bars[270].time)
    client = StudyData({"TEST": [filing(day)]}, {"TEST": bars + [bars[270]], "SPY": bars})
    assert len(compute_car(["TEST"], client).events) == 1
    client.prices["TEST"].append(bars[270].model_copy(update={"close": 1}))
    with pytest.raises(ValueError, match=f"Conflicting closing prices for TEST on {day}"):
        compute_car(["TEST"], client)


def test_json_report_round_trips_settings_events_and_undefined_statistics(monkeypatch, capsys):
    import json
    from contextlib import nullcontext
    from v2.event_study import __main__ as cli
    from v2.event_study.models import EventStudyResult

    bars = prices()
    day = date.fromisoformat(bars[265].time)
    client = StudyData({s: [filing(day, ticker=s)] for s in ["ONE", "TWO"]},
                       {s: bars for s in ["ONE", "TWO", "SPY"]})
    monkeypatch.setattr(cli, "FDClient", lambda: nullcontext(client))
    monkeypatch.setattr("sys.argv", ["study", "ONE", "TWO", "--as-of", bars[270].time,
                                    "--format", "json", "--bootstrap-samples", "25", "--seed", "7"])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    assert report["parameters"] == {
        "market_ticker": "SPY", "earnings_limit": cli.EARNINGS_LIMIT, "as_of": bars[270].time,
        "tickers": ["ONE", "TWO"], "require_eps_surprise": True, "n_bootstrap": 25, "rng_seed": 7,
    }
    restored = EventStudyResult.model_validate(report["result"])
    assert len(restored.events) == 2
    stat = restored.aggregates[0].windows[0]
    assert stat.ci.n_bootstrap == 25
    assert stat.t_stat is None and stat.p_value is None

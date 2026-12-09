import pandas as pd
import pytest
from src.backtesting.benchmarks import BenchmarkCalculator

def calculate(monkeypatch, frame):
    monkeypatch.setattr("src.backtesting.benchmarks.get_price_data",lambda *_: frame)
    return BenchmarkCalculator().get_return_pct("TEST","2024-01-01","2024-01-03")

def test_unsorted_prices(monkeypatch):
    df=pd.DataFrame({"time":["2024-01-03","2024-01-01","2024-01-02"],"close":[120,100,110]})
    assert calculate(monkeypatch,df)==pytest.approx(20)

@pytest.mark.parametrize("prices",[[0,10],[10,0],[10,float("nan")],[10,float("inf")],[-1,10],[10]])
def test_invalid_endpoints(monkeypatch,prices):
    assert calculate(monkeypatch,pd.DataFrame({"close":prices})) is None

def test_duplicate_date(monkeypatch):
    assert calculate(monkeypatch,pd.DataFrame({"time":["2024-01-01"]*2,"close":[100,120]})) is None

def test_outside_requested_window_is_ignored(monkeypatch):
    df=pd.DataFrame({"time":["2023-12-31","2024-01-01","2024-01-03T15:00:00","2024-01-04"],"close":[1,100,120,999]})
    # ISO timestamps can differ in precision; use a DatetimeIndex for this fixture.
    df.index=pd.to_datetime(df.pop("time"),format="mixed",utc=True)
    assert calculate(monkeypatch,df)==pytest.approx(20)

def test_missing_window_and_reversed_dates(monkeypatch):
    df=pd.DataFrame({"time":["2023-01-01","2023-01-02"],"close":[100,120]})
    assert calculate(monkeypatch,df) is None
    assert BenchmarkCalculator().get_return_pct("TEST","2024-01-03","2024-01-01") is None

def test_lightweight_import_does_not_load_agent_or_display_modules():
    import subprocess
    import sys
    script = """import sys
from src.backtesting import Portfolio
from src.backtesting.benchmarks import BenchmarkCalculator
import src.backtesting as package
assert 'BacktestEngine' in dir(package)
assert 'OutputBuilder' in dir(package)
assert 'src.backtesting.engine' not in sys.modules
assert 'src.backtesting.output' not in sys.modules
assert 'src.utils.display' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=15)

def test_mixed_timestamp_precision(monkeypatch):
    df=pd.DataFrame({"time":["2024-01-01","2024-01-02T15:00:00Z","2024-01-03"],"close":[100,110,120]})
    assert calculate(monkeypatch,df)==pytest.approx(20)

@pytest.mark.parametrize("bad",[0,-1,float("inf"),float("nan"),"bad"])
def test_invalid_intermediate_price(monkeypatch,bad):
    df=pd.DataFrame({"time":["2024-01-01","2024-01-02","2024-01-03"],"close":[100,bad,120]})
    assert calculate(monkeypatch,df) is None

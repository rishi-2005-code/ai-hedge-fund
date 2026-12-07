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

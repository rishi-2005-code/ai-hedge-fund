"""Backtesting package: interfaces and shared types for refactoring.

This module defines the public contracts (Protocols/ABCs) for the
backtesting subsystem. Implementations can live elsewhere and be
introduced gradually without changing existing behavior.
"""

from .types import (
    ActionLiteral,
    AgentDecision,
    AgentDecisions,
    AgentOutput,
    AgentSignals,
    PerformanceMetrics,
    PortfolioSnapshot,
    PortfolioValuePoint,
    PositionState,
    PriceDataFrame,
    TickerRealizedGains,
)

from .portfolio import Portfolio
from .trader import TradeExecutor
from .metrics import PerformanceMetricsCalculator
from .controller import AgentController
from .valuation import calculate_portfolio_value, compute_exposures

__all__ = [
    # Types
    "ActionLiteral",
    "AgentDecision",
    "AgentDecisions",
    "AgentOutput",
    "AgentSignals",
    "PerformanceMetrics",
    "PortfolioSnapshot",
    "PortfolioValuePoint",
    "PositionState",
    "PriceDataFrame",
    "TickerRealizedGains",
    # Interfaces
    "Portfolio",
    "TradeExecutor",
    "PerformanceMetricsCalculator",
    "AgentController",
    "BacktestEngine",
    "calculate_portfolio_value",
    "compute_exposures",
    "OutputBuilder",
]



def __getattr__(name):
    """Load display/agent dependencies only when their public classes are used."""
    if name == "BacktestEngine":
        from .engine import BacktestEngine
        globals()[name] = BacktestEngine
        return BacktestEngine
    if name == "OutputBuilder":
        from .output import OutputBuilder
        globals()[name] = OutputBuilder
        return OutputBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))

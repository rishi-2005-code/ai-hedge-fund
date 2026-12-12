from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from v2.signals import ALPHA_MODEL_REGISTRY, MeanReversionModel, MomentumModel


@pytest.mark.parametrize("model", [MomentumModel(), MeanReversionModel()])
def test_price_analysts_are_registered_and_point_in_time(model):
    assert isinstance(ALPHA_MODEL_REGISTRY[model.name](), type(model))
    days = np.busday_offset("2024-01-02", np.arange(65))
    bars = [SimpleNamespace(time=str(day), close=100 + i) for i, day in enumerate(days)]
    bars[-1].close = 0.01
    client = Mock()
    client.get_prices.return_value = list(reversed(bars))
    day = str(days[-2])
    signal = model.predict("ABC", day, client)
    assert signal == model.from_closes("ABC", day, np.arange(100, 164))
    assert signal.reasoning and signal.components
    assert 0 < signal.value <= 1 if model.name == "momentum" else -1 <= signal.value < 0


@pytest.mark.parametrize("model", [MomentumModel(), MeanReversionModel()])
def test_flat_missing_and_invalid_history(model):
    series = np.ones(model.window)
    assert model.from_closes("ABC", "2025-01-02", series).value == 0
    assert model.from_closes("ABC", "2025-01-02", series[1:]).metadata["abstained"]
    series[-1] = np.nan
    with pytest.raises(ValueError, match="ABC"):
        model.from_closes("ABC", "2025-01-02", series)

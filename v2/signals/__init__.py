"""Alpha models — view-forming components of the quant stack.

See v2/signals/base.py for the AlphaModel / QuantModel interface.
Concrete models register here as they are implemented.
"""

from __future__ import annotations

from v2.signals.base import AlphaModel, QuantModel
from v2.signals.buffett import BuffettAgent
from v2.signals.llm_agent import LLMAgent
from v2.signals.pead import PEADModel
from v2.signals.price import MeanReversionModel, MomentumModel

ALPHA_MODEL_REGISTRY: dict[str, type[AlphaModel]] = {
    "momentum": MomentumModel,
    "mean_reversion": MeanReversionModel,
    "pead": PEADModel,
    "buffett": BuffettAgent,
}

__all__ = [
    "AlphaModel",
    "QuantModel",
    "LLMAgent",
    "BuffettAgent",
    "PEADModel",
    "MomentumModel",
    "MeanReversionModel",
    "ALPHA_MODEL_REGISTRY",
]

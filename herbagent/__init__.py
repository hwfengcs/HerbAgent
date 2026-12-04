"""HerbAgent: Multi-Agent AI Co-Scientist for Natural Product Mechanism-of-Action Discovery."""
from __future__ import annotations

__version__ = "0.5.0"

from .kg.graph import TCMKG, KGView, get_kg
from .llm import LLMClient, Usage
from .orchestrator import MultiAgentSystem

__all__ = [
    "__version__",
    "MultiAgentSystem",
    "LLMClient",
    "Usage",
    "TCMKG",
    "KGView",
    "get_kg",
]

"""Market-context snapshots (SIMULATED for now) and adapters for the scanner
and the Trade Improver similarity step. See README.md in this folder."""

from .context import (
    CONTEXT_FEATURES,
    SIMULATED_CONTEXT_BANNER,
    MarketContextProvider,
    MarketContextSnapshot,
    SimulatedMarketContextProvider,
    attach_context_features,
    context_similarity_weights,
    to_scanner_context,
)

__all__ = [
    "CONTEXT_FEATURES", "SIMULATED_CONTEXT_BANNER", "MarketContextProvider",
    "MarketContextSnapshot", "SimulatedMarketContextProvider",
    "attach_context_features", "context_similarity_weights", "to_scanner_context",
]

# SIMULATED MARKET CONTEXT. Every context value printed here is ARTIFICIAL
# (a seeded hash), not market data. This demo shows wiring only.
"""Show the simulated market_context module wired into both consumers.

1. Scanner: synthetic chains ranked with neutral context vs simulated context.
2. Trade Improver: the feasibility similarity step, default vs with the
   simulated context fields added as extra comparability dimensions.

Usage (from the repository root):
    python examples/market_context_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from market_context import (  # noqa: E402
    CONTEXT_FEATURES,
    SIMULATED_CONTEXT_BANNER,
    SimulatedMarketContextProvider,
    attach_context_features,
    context_similarity_weights,
    to_scanner_context,
)
from scanner import MarketContext, ScanConfig, SyntheticChainProvider, scan  # noqa: E402
from trade_improver.condor_usecase import prepare_features, run_usecase  # noqa: E402
from trade_improver.synthetic import SIMILARITY_WEIGHTS, load_feasibility_data  # noqa: E402


def scanner_part(provider_ctx: SimulatedMarketContextProvider) -> None:
    chains = SyntheticChainProvider()
    snap = provider_ctx.snapshot(chains.as_of)
    print("=== 1. SCANNER: bull put vs bear call tilt ===")
    print(
        f"   Simulated snapshot for {snap.as_of} (source: {snap.source}, "
        f"is_simulated={snap.is_simulated}):"
    )
    print(
        f"   fear/greed {snap.fear_greed:.1f}/100, small-cap rotation "
        f"{snap.small_cap_rotation:+.2f}, institutional positioning "
        f"{snap.institutional_positioning:+.2f}, put/call {snap.put_call_ratio:.2f}"
    )
    tilted = to_scanner_context(snap)
    print(f"   Scanner bias from this context: {tilted.bias():+.2f} (+ favors bull puts)")
    cfg = ScanConfig()
    for label, ctx in (("neutral context", MarketContext()), ("simulated context", tilted)):
        ranked = scan(chains, cfg, ctx)
        top = ranked[:10]
        bulls = sum(c.spread_type == "bull put" for c in top)
        first = ranked[0]
        print(
            f"   {label:<18}: {len(ranked)} candidates; top 10 = {bulls} bull put / "
            f"{10 - bulls} bear call; #1 {first.spread_type} {first.underlying} "
            f"{first.short_strike:g}/{first.long_strike:g}"
        )
    print("   Chains are SYNTHETIC too; counts show the tilt, not a market view.")


def similarity_part(provider_ctx: SimulatedMarketContextProvider) -> None:
    data, calendar = load_feasibility_data(
        ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
        ROOT / "data" / "sample" / "feasibility_events.csv",
    )
    base = run_usecase(data, n_similar=50, years=5, calendar=calendar,
                       similarity_weights=SIMILARITY_WEIGHTS)

    with_ctx, simulated = attach_context_features(data, provider_ctx)
    weights = context_similarity_weights(SIMILARITY_WEIGHTS, context_weight=1.0)
    ctx_run = run_usecase(with_ctx, n_similar=50, years=5, calendar=calendar,
                          similarity_weights=weights)

    print("=== 2. TRADE IMPROVER: context as a comparability dimension ===")
    print("   Context fields are used only to find comparable historical days,")
    print("   never to predict market impact. Event proximity keeps the highest weight.")
    print(f"   Context simulated: {simulated}")
    print("   Weights: " + ", ".join(
        f"{k} {weights[k]:g}" for k in ("days_to_next_event", "days_since_event", "greed_index")
    ) + f", each context field {weights[CONTEXT_FEATURES[0]]:g}")
    features = prepare_features(with_ctx, calendar=calendar)
    last = features.iloc[-1]
    print("   Today's context columns: " + ", ".join(f"{c} {last[c]:+.2f}" for c in CONTEXT_FEATURES))

    base_days = [i for i, _ in base.similar]
    ctx_days = [i for i, _ in ctx_run.similar]
    overlap = len(set(base_days) & set(ctx_days))
    for label, result, days in (("default          ", base, base_days),
                                ("+ simulated ctx  ", ctx_run, ctx_days)):
        decision = result.decision.name if result.decision is not None else "none"
        print(
            f"   {label}: {len(days)} similar days, {len(result.signals)} scanned signals, "
            f"decision {decision}"
        )
    print(f"   Similar days shared by both runs: {overlap} of {len(base_days)}")
    print("   Data are SYNTHETIC; differences show that the dimension is wired in,")
    print("   not that it helps.")


def main() -> None:
    provider_ctx = SimulatedMarketContextProvider()
    print(SIMULATED_CONTEXT_BANNER)
    scanner_part(provider_ctx)
    print()
    similarity_part(provider_ctx)
    print()
    print(SIMULATED_CONTEXT_BANNER)


if __name__ == "__main__":
    main()

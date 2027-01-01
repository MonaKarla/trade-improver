"""Compute similarity-set statistics on real historical market data.

Usage (from the repository root):
    python scripts/similarity_stats.py
    python scripts/similarity_stats.py --config my_similarity.json
    python scripts/similarity_stats.py --event-mode holding_period --output-dir outputs/similarity
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.feeder import load_feeder_config  # noqa: E402
from trade_improver.similarity_stats import (  # noqa: E402
    DISTANCE_MODES,
    FEATURE_MODES,
    THRESHOLD_MODES,
    analyze,
    load_similarity_stats_config,
    save_comparison,
)
from event_filter.modes import list_modes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="settings JSON (default: config/similarity_stats.json)")
    parser.add_argument("--feeder-config", type=Path, help="feeder JSON (default: config/feeder.json)")
    parser.add_argument("--event-mode", choices=[m.name for m in list_modes()])
    parser.add_argument("--feature-mode", choices=FEATURE_MODES)
    parser.add_argument("--distance-mode", choices=DISTANCE_MODES)
    parser.add_argument("--threshold-mode", choices=THRESHOLD_MODES)
    parser.add_argument("--download-volatility", action="store_true",
                        help="download Cboe volatility history before computing statistics")
    parser.add_argument("--no-compare", action="store_true",
                        help="report only the selected feature mode")
    parser.add_argument("--output-dir", type=Path, help="output directory relative to the current directory")
    args = parser.parse_args()
    try:
        c = load_similarity_stats_config(args.config)
        for key in ("event_mode", "feature_mode", "distance_mode", "threshold_mode"):
            value = getattr(args, key)
            if value is not None:
                c[key] = value
        if args.download_volatility:
            from trade_improver.volatility import download_volatility
            download_volatility(c["volatility"])
        feeder = load_feeder_config(args.feeder_config) if args.feeder_config else None
        modes = [c["feature_mode"]]
        compare = c["compare_feature_modes"] and not args.no_compare and args.feature_mode is None
        if compare and c["feature_mode"] in ("price_vol", "price_only"):
            other = "price_only" if c["feature_mode"] == "price_vol" else "price_vol"
            modes.append(other)
        runs = []
        for mode in modes:
            current = copy.deepcopy(c)
            current["feature_mode"] = mode
            runs.append(analyze(current, feeder))
        output = args.output_dir.resolve() if args.output_dir else c["output_dir"]
        out = save_comparison(runs, output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for result, _ in runs:
        for t in result["thresholds"]:
            g = t["connected_components"]
            label = (f"q {t['quantile_percent']:g}%" if "quantile_percent" in t
                     else f"{t['threshold_percent']:g}%")
            print(
                f"{result['similarity']['feature_mode']} {label}: "
                f"{t['days_in_sets_over_1']}/{t['total_days']} days "
                f"({t['percent_in_sets_over_1']:.2f}%) in sets > 1; "
                f"{g['number_of_sets']} components, largest {g['largest_set']}, "
                f"{g['singletons']} singletons"
            )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()

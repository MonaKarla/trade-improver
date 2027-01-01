"""Compute similarity-set statistics on real historical market data.

Usage (from the repository root):
    python scripts/similarity_stats.py
    python scripts/similarity_stats.py --config my_similarity.json
    python scripts/similarity_stats.py --event-mode holding_period --output-dir outputs/similarity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.feeder import load_feeder_config  # noqa: E402
from trade_improver.similarity_stats import (  # noqa: E402
    DISTANCE_MODES,
    FEATURE_MODES,
    analyze,
    load_similarity_stats_config,
    save,
)
from event_filter.modes import list_modes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, help="settings JSON (default: config/similarity_stats.json)")
    parser.add_argument("--feeder-config", type=Path, help="feeder JSON (default: config/feeder.json)")
    parser.add_argument("--event-mode", choices=[m.name for m in list_modes()])
    parser.add_argument("--feature-mode", choices=FEATURE_MODES)
    parser.add_argument("--distance-mode", choices=DISTANCE_MODES)
    parser.add_argument("--output-dir", type=Path, help="output directory relative to the current directory")
    args = parser.parse_args()
    try:
        c = load_similarity_stats_config(args.config)
        for key in ("event_mode", "feature_mode", "distance_mode"):
            value = getattr(args, key)
            if value is not None:
                c[key] = value
        feeder = load_feeder_config(args.feeder_config) if args.feeder_config else None
        result, membership = analyze(c, feeder)
        output = args.output_dir.resolve() if args.output_dir else c["output_dir"]
        out = save(result, membership, output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for t in result["thresholds"]:
        g = t["connected_components"]
        print(
            f"{t['threshold_percent']:g}%: {t['days_in_sets_over_1']}/{t['total_days']} days "
            f"({t['percent_in_sets_over_1']:.2f}%) in sets > 1; "
            f"{g['number_of_sets']} components, largest {g['largest_set']}, "
            f"{g['singletons']} singletons"
        )
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()

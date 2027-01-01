"""Run the walk-forward kill test on real SPX + Cboe data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.kill_test import (  # noqa: E402
    load_kill_test_config,
    run_kill_test,
    save_kill_test,
)
from trade_improver.pricing import PricingConfig  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to kill_test.json")
    parser.add_argument("--pricing-config", type=Path, default=None, help="Path to pricing.json")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory")
    args = parser.parse_args()

    cfg = load_kill_test_config(args.config)
    pcfg = PricingConfig.from_config(args.pricing_config)
    summary = run_kill_test(config=cfg, pricing_config=pcfg)
    md_path, json_path = save_kill_test(summary, output_dir=args.output_dir)

    print(f"Overall verdict: {summary['overall_verdict']}")
    for r in summary["results"]:
        ci = r["diff_vs_best_fixed_wf"]
        pol = r["strategies"]["neighbour_policy"]["mean_pnl"]
        wf = r["strategies"]["best_fixed_wf"]["mean_pnl"]
        raw = r["strategies"]["raw"]["mean_pnl"]
        print(
            f"  q={r['quantile_percent']:g}%: verdict={r['verdict']} | "
            f"policy={pol:+.3f}, best_fixed_wf={wf:+.3f}, raw={raw:+.3f} | "
            f"diff_vs_wf={ci['mean_diff']:+.3f} 95% CI [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}]"
        )
    print(f"Saved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()

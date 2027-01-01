# Configuration

Each module has one JSON file in this folder. JSON is read by the standard
library, so no extra dependency is needed (Python 3.10+). The checked-in files
contain the previous default values.

| File | Settings |
| --- | --- |
| `similarity_stats.json` | Fixed or quantile similarity thresholds, feature modes including Cboe volatility data, distance modes, event-filter mode and output location for the descriptive similarity statistics. |
| `feeder.json` | Data feeder: synthetic or ThinkorSwim CSV mode, synthetic symbols and generation parameters, CSV parsing, and the historical daily-data file, source description and date range. |
| `event_filter.json` | Named event-filter modes and the fallback mode. |
| `event_similarity.json` | Weights, scales and gating for event similarity. |
| `scanner.json` | Credit-spread scanner thresholds, sizing and ranking. |
| `market_context.json` | Weights of market-context features in similarity matching, conversion for the scanner, and the simulation seed. |
| `condor_usecase.json` | Condor construction, entry conditions and similar-day search. |
| `analogues.json` | Nearest-neighbour matching parameters and feature weights. |
| `backtest.json` | Trade lifecycle, adjustment steps and transaction costs. |
| `synthetic.json` | Synthetic data generation and the similarity weights used by the feasibility examples. |
| `event_sources.json` | Event calendar for the SPX similarity (none, simulated or real FOMC/CPI dates), optional real VIX close, and their similarity weights. |
| `walk_forward.json` | Walk-forward out-of-sample evaluation: rolling or expanding mode, window sizes, gap, analogue counts, and the null check. |
| `pricing.json` | Option pricing mode (`vix_surface` default or `realized_vol`), Cboe VIX9D/VIX/VIX3M/SKEW surface paths, SKEW smile parameters, and bid/ask half-spread per leg. |
| `execution.json` | Execution and fill model for condor entries: mid-price fills or a realistic model with a modeled bid/ask spread, per-contract commissions, a fill window, trade-through for resting limits, and combo or independent leg fills. |
| `evaluation.json` | Baseline comparison: bootstrap samples, block length, confidence level, spacing of the non-overlapping subsample, and the random-shift seed. |

Settings are read when the modules are imported. Edit a file and restart the
program. Explicit function arguments and CLI options take precedence.
Omitted settings use the code defaults. If a bundled settings file other than
`event_filter.json` is absent, that module also uses its code defaults.

The shared loader, `config/loader.py`, rejects unknown keys, duplicate keys,
wrong types and out-of-range values. A missing alternate file is an error.

## Alternate files

Set an environment variable to use another file for one module:

```bash
TRADE_IMPROVER_CONFIG_SCANNER=my_scanner.json python scanner/run_scan.py
```

Use `TRADE_IMPROVER_CONFIG_DIR` to load a whole directory containing the files
named above. A module-specific variable takes precedence over that directory.

The scanner also accepts `--scanner-config PATH`, `--feeder-config PATH` and `--event-modes-file PATH`.

In Python, load an alternate file without changing the process defaults:

```python
from scanner import ScanConfig
from trade_improver.condor_usecase import load_condor_config

scan_config = ScanConfig.from_config("my_scanner.json")
condor = load_condor_config("my_condor.json")
```

`EventSimilarityConfig.from_config` and `BacktestConfig.from_config` work the
same way. The other modules provide `load_market_context_config`,
`load_analogues_config`, `load_backtest_config`, `load_synthetic_config` and
`load_walk_forward_config` and
`load_event_sources_config`.
The feeder is loaded with `trade_improver.feeder.load_feeder_config` and the
similarity statistics with `trade_improver.similarity_stats.load_similarity_stats_config`.
Event modes are loaded with `event_filter.load_modes`.

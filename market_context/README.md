# Market context (simulated for now)

`market_context/` supplies a small **market-context snapshot** for one date:
a few numbers describing the market backdrop. Right now the only provider is a
**simulator** that returns **totally artificial numbers** from a seeded hash.
They carry no market information. The module exists so the rest of the project
can be wired to a clean interface now and switched to a meaningful source later.

## Fields

| Field | Range | Meaning |
| --- | --- | --- |
| `as_of` | date | The date the snapshot describes. |
| `fear_greed` | 0-100 | Overall market sentiment. 0 = extreme fear, 50 = neutral, 100 = extreme greed. |
| `small_cap_rotation` | -1..+1 | Small-cap vs large-cap rotation bias. Positive = small caps leading. |
| `institutional_positioning` | -1..+1 | Net institutional positioning. Positive = net long / adding exposure; negative = net short / hedging. |
| `put_call_ratio` | > 0 | Options flow: equity put/call volume ratio. Around 0.7 is typical; higher = more put buying relative to calls. The simulator draws it from 0.4 to 1.4. |
| `is_simulated` | bool | `True` when the values are artificial. |
| `source` | text | Name of the provider (`"simulated"` for the simulator). |

Snapshots outside these ranges are rejected when created.

## Interface

```python
from datetime import date
from market_context import SimulatedMarketContextProvider

provider = SimulatedMarketContextProvider(seed=20261230)
snap = provider.snapshot(date(2026, 12, 29))   # one dated snapshot
snaps = provider.series(dates)                 # one per date, for history
```

Any object with `is_simulated`, `source` and `snapshot(as_of)` returning a
`MarketContextSnapshot` satisfies `MarketContextProvider`.

The simulator is deterministic: the same seed and date always give the same
snapshot, whatever the call order. Values are uniform over each range and
unrelated from one day to the next.

## How it is wired

### Scanner (`scanner/`)

`to_scanner_context(snapshot)` converts a snapshot into the scanner's existing
`MarketContext`, which tilts the ranking between bull put and bear call spreads:

| Snapshot field | Scanner `MarketContext` field |
| --- | --- |
| `fear_greed` | `greed_fear` (same 0-100 scale) |
| `small_cap_rotation` | `small_vs_large_rel_strength` = rotation x 0.05 |
| `put_call_ratio` | `put_call_ratio` |
| `institutional_positioning` | `institutional_positioning` (new optional field, -1..+1) |

The command line opts in:

```bash
python scanner/run_scan.py --context simulated
python scanner/run_scan.py --context simulated --context-seed 7
```

Without `--context`, the scanner behaves exactly as before (neutral context).
Whenever simulated context is used, the output prints a
`SIMULATED MARKET CONTEXT` banner at the top and bottom and labels the context
line `SIMULATED`.

`--context simulated` together with `--tos-csv` (a real ThinkorSwim export) is
**refused**: artificial context must not tilt a scan of real chains.

### Trade Improver similarity step (`src/trade_improver/`)

In the analogue-matching pipeline, sentiment is a quantified dimension used
**only to make days comparable** in the proximity calculation, never to predict
market impact. Proximity to major scheduled events keeps the highest weight.

```python
from market_context import attach_context_features, context_similarity_weights

data_ctx, simulated = attach_context_features(data, provider)
weights = context_similarity_weights(SIMILARITY_WEIGHTS, context_weight=1.0)
result = run_usecase(data_ctx, calendar=calendar, similarity_weights=weights)
```

`attach_context_features` adds four columns to a copy of the daily data, by
date: `ctx_fear_greed`, `ctx_small_cap_rotation`,
`ctx_institutional_positioning`, `ctx_put_call_ratio`. It also reports whether
any attached snapshot was simulated. `prepare_features` passes these columns
through when they are present (and only in the enriched, calendar-based state).
`context_similarity_weights` adds them to the weights and raises an error if an
event-proximity feature would stop being the strictly highest weight.

The path is opt-in. Existing demos do not attach context, so their results and
charts are unchanged.

### Example

```bash
python examples/market_context_demo.py
```

Shows both integrations with simulated context, side by side with the default
behavior.

## Plugging in a real provider later

1. Write a class with `is_simulated = False`, a `source` name, and
   `snapshot(as_of)` that returns a `MarketContextSnapshot` built only from
   information available on `as_of` (no look-ahead for historical dates).
2. Optionally add `series(dates)` for convenience.
3. Pass it to `to_scanner_context` / `attach_context_features` unchanged.
   Nothing in the consumers depends on the simulator.

Until a real provider exists, treat every output of this module as artificial.

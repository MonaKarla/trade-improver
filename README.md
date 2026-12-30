# Trade Improver

Trade Improver is a **fuzzy-logic execution layer** for options spread-selling
strategies — the kind of model that decides to sell a credit spread or an iron
condor. It does not decide *whether* to put the trade on; it decides *how* to
enter and manage the spread the base model has already chosen.

This is an early-stage research project. It does not connect to a broker or
place orders, and the bundled demos use synthetic or free historical index data
with **modeled** (toy Black-Scholes) option prices — not real trading
performance.

## The idea

A spread-selling model hands you crisp values: sell today, these strikes, for
this credit. Trade Improver deliberately **blurs** those order-entry parameters
into ranges instead of single points — the entry day (today ± a few days), the
strikes (shift the short/long legs up or down), and the limit price (a band
around the required credit) — then **resolves that fuzzy space into one concrete
order using evidence instead of guesswork**.

1. **Blur.** Treat the base signal as a hypothesis and enumerate shift actions
   around it (wait 1–2 days, raise/lower the limit, shift strikes, combinations).
2. **Match.** Describe the current market state as a feature vector and find the
   most similar historical days — a *proximity calculation* over the state.
3. **Resolve (de-fuzzify).** For each shift, read off what actually happened on
   those analogous days, and pick the shift that was *consistently* better than
   leaving the signal unchanged.

The outcome always comes from what the matched days actually did — there is no
forecast of how any event "will" move the market.

## State and similarity

The match is a distance over a state vector. The features currently include
price action, trailing realized volatility, short-term trend, distance from a
moving average, calendar position, **option Greeks**, a **sentiment / "greed
index"**, and — weighted most heavily — **proximity to major scheduled events**
(earnings, FOMC, CPI). Behavior near a major event is a different regime from the
quiet windows between them, so event timing dominates the match.

The sentiment dimension is used **only to make days comparable** — to find
historical days whose news backdrop looked like today's — not to predict an
event's impact.

## Two runnable demos

### 1. Real index data — `examples/spx_condor_usecase.py`

Runs the full pipeline on ~5 years of real S&P 500 daily data
(`data/historical/spx_daily.csv`). It builds today's condor, finds the 50 most
similar past days, and tests every shift. **Honest result: no edge yet** — the
best shift barely beats leaving the signal unchanged (modeled P&L +2.85 vs
+2.79, better on 56% of matched days), measured in-sample on modeled prices.
That is the expected state for a first skeleton, and it is the point: the loop
runs on real data, and the parts that matter (richer similarity, real option
quotes, out-of-sample testing) are where the work goes next.

### 2. Synthetic feasibility demo — `examples/feasibility_demo.py`

A **synthetic sample dataset with a deliberately planted pattern**, to show what
the method does *when a real pattern exists*. The plant: between major events, a
few days after one, in neutral greed, the index tends to jump and then reverse —
so waiting two days should win. The method recovers it cleanly:

- **Between events:** `wait_2d` beats the unchanged signal on **82%** of matched
  days (mean modeled P&L **+6.98 vs +4.04**).
- **Near an event:** the edge collapses to **33%** — event-proximity matching
  keeps the between-event conclusion out of the event window.
- **Greed index:** the edge appears only in neutral greed and is negative at
  fear/greed extremes, so the sentiment feature earns its place in the match.

> All data, events, Greeks and the greed index in this demo are **synthetic and
> illustrative**, with a planted effect. It demonstrates the method only — it is
> not real market data or a performance claim.

![Shift-action ranking](examples/figures/01_shift_action_ranking.png)
![Event timeline](examples/figures/02_event_timeline.png)
![Regime contrast](examples/figures/03_regime_contrast.png)
![Outcome by greed band](examples/figures/04_greed_index_bands.png)

## Architecture

| Path | Purpose |
| --- | --- |
| `src/trade_improver/data.py` | Load daily OHLCV, tick aggregates, holidays, scheduled events. |
| `src/trade_improver/state.py` | Build point-in-time state vectors. |
| `src/trade_improver/actions.py` | Define trades/legs; enumerate and apply shift actions. |
| `src/trade_improver/pricing.py` | Toy Black-Scholes prices and Greeks; limit-fill checks. |
| `src/trade_improver/sentiment.py` | Interface for scoring text with the Grok API (currently a stub). |
| `src/trade_improver/analogues.py` | In-memory state→action→outcome store and weighted nearest-neighbour matching. |
| `src/trade_improver/backtest.py` | Chronological walk-forward harness across entry, adjustment, exit. |
| `src/trade_improver/condor_usecase.py` | Iron-condor builder, similarity search, scanner, shift simulation, report. |
| `src/trade_improver/synthetic.py` | Synthetic data generator with a planted, labeled pattern. |
| `src/trade_improver/feasibility_charts.py` | Charts for the feasibility demo. |
| `examples/spx_condor_usecase.py` | End-to-end run on real S&P 500 daily data. |
| `examples/feasibility_demo.py` | End-to-end run on synthetic data, with charts. |
| `examples/demo.py` | Minimal offline synthetic demo. |
| `market_context/` | Dated market-context snapshots; simulated provider for now, adapters for the scanner and similarity step. |
| `examples/market_context_demo.py` | Shows the simulated market context in both integrations. |
| `tests/` | Unit tests for transforms, fills, look-ahead protection, and the use cases. |

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

PYTHONPATH=src python examples/spx_condor_usecase.py   # real index data
PYTHONPATH=src python examples/feasibility_demo.py      # synthetic + charts
python -m unittest discover -s tests -v                 # tests
```

All printed option prices, credits and P&L are **modeled**, for demonstration
only.

## Using your own historical data

Save a CSV with `date, open, high, low, close, volume` and optional `sentiment`,
`tick_imbalance`, `implied_volatility` columns. Every row must contain only
information known by that date's close; events are ignored before their
`known_on` date. See `examples/spx_condor_usecase.py` for the base-model
callback shape.

## Current limitations

Modeled option prices with zero rates and no bid/ask; realized vol stands in for
implied vol; decisions are at daily closes; the similarity metric and scanner
are simple placeholders; historical days in a match are not independent; and the
exit follows a fixed horizon rather than true expiration. Any real evaluation
needs historical option quotes, point-in-time sentiment, realistic costs, and
out-of-sample and regime checks.

## Spread-selling scanner

`scanner/` holds a screener for bull put and bear call credit spreads to sell:
P(both legs OTM) >= 75% (approximated as `1 - |short delta|`), net credit >
$0.60, DTE 15-40, underlying $80-250 with a ranking boost for mini-index ETFs,
liquidity gates, and sizing to about $4,000 total risk in 3-4 contracts.

```bash
python scanner/run_scan.py                                   # SYNTHETIC chains, not trade advice
python scanner/run_scan.py --tos-csv chain.csv --underlying IWM --price 221.40
```

The scanner logic is separate from its data feed. Feeder details, including
the ThinkorSwim CSV format, are in [scanner/FEEDER_README.md](scanner/FEEDER_README.md).

## Market context (simulated)

`market_context/` defines a dated market-context snapshot (fear/greed,
small-cap rotation, institutional positioning, put/call ratio) behind a small
provider interface. For now the only provider is a seeded simulator with
**artificial** numbers. It feeds the scanner's bull-put vs bear-call tilt
(`python scanner/run_scan.py --context simulated`, refused with a real
ThinkorSwim CSV) and, opt-in, the similarity step as extra comparability
dimensions. See [market_context/README.md](market_context/README.md) and
`python examples/market_context_demo.py`.

## Event filter

`event_filter/` classifies days and trade windows as AVERAGE or SPECIAL by
scheduled events. Only AVERAGE proceeds in the current pipeline; SPECIAL is
excluded and routed to a special-day path that is future work. It ships
official FOMC, CPI and Employment Situation dates and a seeded simulated
calendar. Opt in from the scanner with
`python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv`.
See [event_filter/README.md](event_filter/README.md) and
`python examples/event_filter_demo.py`.
Selectable modes are defined in [config/event_filter.json](config/event_filter.json)
and chosen with `--event-mode NAME`; compare them with `--compare-event-modes`.
It also offers opt-in event-similarity criteria for analogue matching,
applied only among AVERAGE days.

## Configuration

Module settings are stored in [config/](config/README.md), one JSON file per module.
See [config/README.md](config/README.md) for alternate files and validation.

## Built with Grok

- **Development:** scaffolded with Grok Bot; further development planned with
  Grok Build.
- **Sentiment:** `grok_sentiment()` in `sentiment.py` is the planned Grok API
  integration point for turning text into a score; it is currently a stub that
  returns `0.0`.

## License

[MIT](LICENSE)

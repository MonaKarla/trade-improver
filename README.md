# Trade Improver

Trade Improver is an early-stage research project. A base trading model emits a
trade signal, and Trade Improver treats that signal as a **seed**: a starting
point whose execution can be adjusted at entry, while the position is open, and
at exit.

The adjustment layer matches the current market state to similar historical
states and looks at which changes improved the outcome on those past days.
The question is not only whether to take a trade, but when to enter, at what
limit price, and with which option legs.

This is a hypothesis to test on historical market data. The included demo uses
synthetic data only and says nothing about real trading performance. The project
does not connect to a broker or place orders.

## Approach

1. **Describe the state.** Build a feature vector from information available at
   the decision time: price and volume data, tick imbalance, option Greeks
   (delta, gamma, theta, vega), signed sentiment, calendar and holidays, and
   known upcoming events.
2. **Build a state → action → outcome store.** For each historical signal,
   evaluate every combination of waiting zero, one, or two trading days;
   raising, lowering, or keeping the limit price; and shifting strikes up,
   down, or not at all. Store every outcome, the improvement over the unchanged
   seed, and the best action for that day.
3. **Find analogues.** For a new decision, standardize features using eligible
   historical profiles and find the nearest past states from the same lifecycle
   stage and trade structure.
4. **Choose an adjustment.** Average each action's improvement across those
   neighbours, giving closer neighbours more weight. This distance-weighted
   selection is the initial implementation of the proposed fuzzy layer. Keep
   the original trade if there are too few analogues or no action has a positive
   average improvement.
5. **Validate with walk-forward backtests.** Compare adjusted decisions with the
   raw base signal. A historical outcome becomes available to the matcher only
   after the entire lifecycle of that historical trade has finished.

Individual legs can also be shifted by enabling individual-leg actions.

## Architecture

```text
local OHLCV CSV + calendar ----> data.py
                                       |
base signal (seed) <--- history -------+
      |                                |
      +---------------------------> state.py <---- sentiment.py
                                       |
      actions.py -----------------> backtest.py
                                       |
                                  analogues.py
                            state -> action -> outcome
                                       |
                         nearest historical analogues
                                       |
                         entry / adjustment / exit
```

| Path | Purpose |
| --- | --- |
| `src/trade_improver/data.py` | Load local daily OHLCV, optional tick aggregates, holidays, and scheduled events. |
| `src/trade_improver/state.py` | Build point-in-time state vectors. |
| `src/trade_improver/actions.py` | Define trades and legs; enumerate and apply adjustment actions. |
| `src/trade_improver/pricing.py` | Toy Black-Scholes option prices and Greeks; limit-fill checks. |
| `src/trade_improver/sentiment.py` | Placeholder interface for scoring text with the Grok API. |
| `src/trade_improver/analogues.py` | In-memory historical store and weighted nearest-neighbour matching. |
| `src/trade_improver/backtest.py` | Chronological walk-forward harness across entry, adjustment, and exit. |
| `examples/demo.py` | Offline end-to-end synthetic demo. |
| `examples/make_sample.py` | Regenerate the deterministic synthetic sample. |
| `data/sample/` | Synthetic daily data, holiday, and event files. |
| `tests/` | Unit tests for transformations, fills, and look-ahead protection. |

## Run the demo

Requires Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/demo.py
```

The demo runs entirely offline. It prints counts for the historical store and a
comparison of raw-signal and analogue-adjusted outcomes on the synthetic sample.
The printed numbers are **only a demonstration of the software**.

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Use historical data

Download free or low-cost historical data yourself and save it as a CSV. The
loader accepts `date, open, high, low, close, volume`, with optional
`sentiment`, `tick_imbalance`, and `implied_volatility` columns. Missing
optional columns default to neutral sentiment, zero tick imbalance, and 20%
implied volatility.

```python
from trade_improver.backtest import run_walk_forward
from trade_improver.data import load_calendar, load_ohlcv

data = load_ohlcv("data/historical/underlying.csv")
calendar = load_calendar(
    "data/historical/holidays.csv",   # date
    "data/historical/events.csv",     # date, known_on, name
)
result = run_walk_forward(data, my_base_model, calendar)
history = result.store.to_frame()     # state -> action -> outcome rows
```

The snippet assumes the package is importable, for example through
`PYTHONPATH=src`. The base model is a callback that receives market history
through the current close and returns a `Trade` or `None`; see
`examples/demo.py`. `ticks_to_daily_imbalance()` in `data.py` converts
timestamped ticks into a daily feature that can be merged into the daily CSV.

All input rows must contain only information known by the close of their date.
Events are ignored before their `known_on` date.

## Current simulation and limitations

- Decisions are made at daily closes. Orders are checked once, at the close of
  the scheduled execution day, against theoretical prices. An unfilled entry
  has zero P&L; an unfilled adjustment leaves the position unchanged; an
  unfilled exit is closed at a fixed final horizon.
- The harness uses a fixed schedule: signal day `t`, entry on `t+1` to
  `t+3`, adjustment decision on `t+4`, adjustment on `t+5` to `t+7`,
  exit decision on `t+8`, exit on `t+9` to `t+11`, and forced exit on
  `t+12`. Offsets are trading days, and each delay shifts execution within
  its window.
- Entry actions keep the seed's limit price unless the action itself changes
  that limit, including when strikes change. A different strike may therefore
  make the original limit unlikely to fill. Raises and lowers refer to the
  numeric premium: the maximum paid for a debit order, or the minimum received
  for a credit order.
- An adjustment rolls the existing position into new strikes. Its limit starts
  from the roll's quote at the adjustment decision.
- The default exit is a market close. Changing the exit limit turns it into a
  limit order based on the position's value at the exit decision.
- Historical labels follow the raw-signal trajectory, with default behavior at
  subsequent stages. This keeps labeling independent of the improver's choices,
  but later decisions on an adjusted position are therefore approximate.
  Decisions across stages are made separately rather than optimized jointly.
- Option prices and Greeks use a simplified Black-Scholes model with zero
  interest rates. Costs are a fixed amount per leg, not historical bid-ask
  spreads.
- Signals on different days are simulated independently, without portfolio or
  capital constraints. Signals too close to the end of the dataset for a full
  horizon are omitted.
- The feature weights and search settings are initial defaults. Any real
  evaluation needs historical option quotes, point-in-time sentiment, realistic
  trading costs, and checks for overfitting and changing market regimes.

## Built with Grok

- **Development:** The initial scaffold was written with Grok Bot, a coding
  assistant. Further development can use Grok Build to extend the package, write
  tests, and review code changes.
- **Sentiment:** `grok_sentiment()` in
  `src/trade_improver/sentiment.py` is the planned integration point for the
  Grok API. It is intended to convert headlines and other text into a sentiment
  score between -1 and +1. It is currently a stub: it returns `0.0` and makes
  no API calls. A custom provider can already be passed to
  `daily_sentiment()`.

Future historical sentiment data should be generated only from text available
at each decision time and cached for reproducibility.

## License

[MIT](LICENSE)

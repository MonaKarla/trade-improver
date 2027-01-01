# Walk-Forward Kill Test — Verdict: KILLED

## Verdict

**KILLED.** Across every tested similarity quantile (1%, 2%, 5%), the walk-forward neighbour-vote policy does **not** beat the walk-forward best single fixed action outside the 95% moving-block bootstrap confidence interval.

## Data & Pricer Setup

- **Market data**: `^GSPC` via `S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)` (1338 trading days, 2021-08-31 to 2026-12-29)
- **Event filter**: `event_day` using `event_filter/data/us_macro_events.csv` (1130 average days, 159 special excluded; 865 candidate days after scanner filter=True)
- **Feature mode**: `price_vol` | **Action grid**: 27 entry actions
- **Option pricer**: `vix_surface` (Cboe VIX9D/VIX/VIX3M ATM IV interpolated in total variance + SKEW quadratic smile, skew_slope_scale=0.25, smile_curvature=0.02)
- **Bid/ask spread**: half-spread 0.1 SPX pts/leg at reference vol 0.15 (vol multiplier=1.0; entry sells at bid / buys at ask, exit buys back at ask / sells at bid)
- **Walk-forward rules**: strictly causal past pool with separation >= 20 trading days (and resolved before test day), min history = 120 days, abstain if < 5 neighbours or best action agreement <= 50%
- **Inference**: moving-block bootstrap (5000 resamples, block length = 20 test days, 95% CI)

## Results by Similarity Quantile

### q = 1% — KILLED

Evaluated on **735** out-of-sample candidate days (2022-12-06 to 2026-12-08). Median causal neighbours: **0**; abstained on 568 days (< 5 neighbours) and 16 days (no agreed improvement).

| Strategy | Trades | Mean P&L | Total P&L | Win rate | Max drawdown | % adjusted |
|---|---:|---:|---:|---:|---:|---:|
| Neighbour policy (WF) | 735 | +0.874 | +642.16 | 66.7% | 204.49 | 20.5% |
| Best fixed action (WF) | 735 | +0.904 | +664.44 | 67.6% | 200.10 | 99.5% |
| Raw condor (unchanged) | 735 | +0.955 | +701.90 | 69.7% | 193.94 | 0.0% |
| Random action | 735 | +0.344 | +252.84 | 31.0% | 123.31 | 96.9% |
| Best fixed action (in-sample oracle*) [`strike_up`] | 735 | +0.999 | +734.58 | 70.2% | 200.10 | 100.0% |

- **Policy minus Best Fixed (WF)**: mean `-0.030` pts, 95% block-bootstrap CI [`-0.164`, `+0.040`] -> **KILLED**
- **Policy minus Raw**: mean `-0.081` pts, 95% block-bootstrap CI [`-0.141`, `-0.029`]
- **Top policy actions**: `unchanged` (584), `strike_up` (63), `strike_down` (35), `wait_2d+lower_limit+strike_down` (7), `wait_1d+strike_up` (6)
- **Walk-forward best-fixed picks**: `strike_up` (617), `strike_down` (97), `wait_2d+raise_limit` (17), `unchanged` (4)

### q = 2% — KILLED

Evaluated on **735** out-of-sample candidate days (2022-12-06 to 2026-12-08). Median causal neighbours: **3**; abstained on 433 days (< 5 neighbours) and 26 days (no agreed improvement).

| Strategy | Trades | Mean P&L | Total P&L | Win rate | Max drawdown | % adjusted |
|---|---:|---:|---:|---:|---:|---:|
| Neighbour policy (WF) | 735 | +0.829 | +609.00 | 62.0% | 193.94 | 37.6% |
| Best fixed action (WF) | 735 | +0.904 | +664.44 | 67.6% | 200.10 | 99.5% |
| Raw condor (unchanged) | 735 | +0.955 | +701.90 | 69.7% | 193.94 | 0.0% |
| Random action | 735 | +0.344 | +252.84 | 31.0% | 123.31 | 96.9% |
| Best fixed action (in-sample oracle*) [`strike_up`] | 735 | +0.999 | +734.58 | 70.2% | 200.10 | 100.0% |

- **Policy minus Best Fixed (WF)**: mean `-0.075` pts, 95% block-bootstrap CI [`-0.296`, `+0.046`] -> **KILLED**
- **Policy minus Raw**: mean `-0.126` pts, 95% block-bootstrap CI [`-0.287`, `+0.011`]
- **Top policy actions**: `unchanged` (459), `strike_up` (120), `strike_down` (36), `wait_1d+lower_limit+strike_up` (15), `lower_limit+strike_up` (14)
- **Walk-forward best-fixed picks**: `strike_up` (617), `strike_down` (97), `wait_2d+raise_limit` (17), `unchanged` (4)

### q = 5% — KILLED

Evaluated on **735** out-of-sample candidate days (2022-12-06 to 2026-12-08). Median causal neighbours: **14**; abstained on 192 days (< 5 neighbours) and 43 days (no agreed improvement).

| Strategy | Trades | Mean P&L | Total P&L | Win rate | Max drawdown | % adjusted |
|---|---:|---:|---:|---:|---:|---:|
| Neighbour policy (WF) | 735 | +0.739 | +543.28 | 55.2% | 200.15 | 68.0% |
| Best fixed action (WF) | 735 | +0.904 | +664.44 | 67.6% | 200.10 | 99.5% |
| Raw condor (unchanged) | 735 | +0.955 | +701.90 | 69.7% | 193.94 | 0.0% |
| Random action | 735 | +0.344 | +252.84 | 31.0% | 123.31 | 96.9% |
| Best fixed action (in-sample oracle*) [`strike_up`] | 735 | +0.999 | +734.58 | 70.2% | 200.10 | 100.0% |

- **Policy minus Best Fixed (WF)**: mean `-0.165` pts, 95% block-bootstrap CI [`-0.441`, `+0.023`] -> **KILLED**
- **Policy minus Raw**: mean `-0.216` pts, 95% block-bootstrap CI [`-0.453`, `+0.010`]
- **Top policy actions**: `strike_up` (242), `unchanged` (235), `strike_down` (40), `lower_limit+strike_up` (23), `wait_1d+lower_limit+strike_up` (23)
- **Walk-forward best-fixed picks**: `strike_up` (617), `strike_down` (97), `wait_2d+raise_limit` (17), `unchanged` (4)

*Note: `Best fixed action (in-sample oracle*)` peeks at the full test window and is shown only as an upper-bound reference for a static rule; the kill criterion compares strictly against `Best fixed action (WF)`.*

## Caveats

- **Modeled option prices, not historical OPRA chains**: option marks come from Cboe VIX9D/VIX/VIX3M + SKEW smile + Black-Scholes with a vol-scaled half-spread, not real historical option quotes or intraday fills.
- **Overlapping holding periods**: iron condors are held up to 9 trading days, so adjacent test days share market moves. The 20-day moving-block bootstrap accounts for short-range autocorrelation, but total P&L assumes one full position per candidate day.
- **Sample size**: ~5 years of SPX data (~750 out-of-sample candidate days after the 120-day warm-up and event exclusion) covers one macro regime (2021-2026).

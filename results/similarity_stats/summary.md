# Similarity statistics on real market data

- Data: S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)
- File: `data/historical/spx_daily.csv`; 1338 trading days, 2021-08-31 to 2026-12-29.
- Excluded: 49 days without complete features (mostly the initial warm-up), then 159 SPECIAL days.
- Event filter: `event_day` — SPECIAL if any high-impact event falls on the entry day itself. Real calendar: `event_filter/data/us_macro_events.csv`.
- Analyzed: **1130 AVERAGE days**, 2021-11-09 to 2026-12-29.
- Simulated `market_context`, simulated events, sentiment and modeled option Greeks are **excluded**.
- Features (`price_only`) and weights: `vol_20d` 1, `return_5d` 1, `return_20d` 1, `dist_ma_50` 1, `days_to_month_end` 1.

## Definitions

Features come from `trade_improver.condor_usecase.prepare_features` and are standardized (population standard deviation) over all retained AVERAGE days.
The distance is the weighted RMS distance used by `AnalogueMatcher`: `d = sqrt(sum(w * difference**2) / sum(w))`.
The SPX search itself returns only distances and picks the nearest days. To express a percentage, this analysis converts distance with the existing `AnalogueMatcher` formula `similarity = 1 / (1 + d**2)`. Two distinct days are linked when similarity is greater than or equal to the threshold.

- **Connected components** (primary partition): each day belongs to exactly one set. Days are in the same set if connected by a chain of links. Chaining can put two dissimilar days in one component.
- **Neighbour sets**: one overlapping set per day, containing that day and every other day directly linked to it. This matches how an analogue search selects days.
- The percentage of dates in sets with more than one member is identical under both definitions: it counts days with at least one analogue other than themselves. The denominator is the number of analyzed AVERAGE days.

## Connected components

| Threshold | Days | Days with an analogue | % | Sets | Singletons | 2–5 | 6–20 | >20 | Largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | 1130 | 1128 | 99.82% | 7 | 2 | 4 | 0 | 1 | 1113 |
| 75% | 1130 | 1128 | 99.82% | 7 | 2 | 4 | 0 | 1 | 1113 |
| 80% | 1130 | 1124 | 99.47% | 13 | 6 | 6 | 0 | 1 | 1104 |

## Neighbour sets

Each neighbour set includes its own day. There is one such set per analyzed day.

| Threshold | Sets | Singletons | 2–5 | 6–20 | >20 | Largest | Median size | % of all day pairs that are similar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70% | 1130 | 2 | 28 | 142 | 958 | 384 | 144.5 | 13.28% |
| 75% | 1130 | 2 | 54 | 173 | 901 | 303 | 96 | 9.27% |
| 80% | 1130 | 6 | 118 | 212 | 794 | 227 | 58 | 5.91% |

## Sensitivity

| Threshold | % of component pairs directly similar | Days with an analogue, separated in time | Days with an analogue, alternative distance | Largest component, alternative distance |
| --- | ---: | ---: | ---: | ---: |
| 70% | 13.68% | 98.14% (≥ 20 trading days) | 88.76% (`euclidean`) | 809 |
| 75% | 9.56% | 97.61% (≥ 20 trading days) | 83.98% (`euclidean`) | 717 |
| 80% | 6.19% | 95.22% (≥ 20 trading days) | 75.84% (`euclidean`) | 599 |

Comparison of event-filter modes (features restandardized within each retained set):

| Event mode | AVERAGE days | Excluded SPECIAL | % with analogue at 70% | % with analogue at 75% | % with analogue at 80% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `event_day` | 1130 | 159 | 99.82% | 99.82% | 99.47% |
| `entry_window` | 679 | 610 | 99.85% | 99.41% | 98.53% |
| `holding_period` | 292 | 997 | 98.97% | 98.29% | 96.58% |
| `full_to_expiration` | 1 | 1288 | 0.00% | 0.00% | 0.00% |
| `fomc_only` | 263 | 1026 | 99.62% | 99.24% | 97.34% |
| `fomc_earnings` | 263 | 1026 | 99.62% | 99.24% | 97.34% |

## Interpretation

- At 70%, the largest component contains 1113 of 1130 days. Connected components do not form distinct market regimes at this threshold. 13.68% of pairs within components are directly similar.
- At 75%, the largest component contains 1113 of 1130 days. Connected components do not form distinct market regimes at this threshold. 9.56% of pairs within components are directly similar.
- At 80%, the largest component contains 1104 of 1130 days. Connected components do not form distinct market regimes at this threshold. 6.19% of pairs within components are directly similar.
- This is a descriptive, two-sided analysis: a day may match both earlier and later days, and standardization uses the whole sample. It is not a backtest and does not show predictive value.
- Rolling price features overlap for nearby days, so many analogues are neighbouring sessions. The separated-in-time column shows how much this matters.
- The similarity score is a transformed distance, not a probability. Its absolute meaning depends on the conversion formula.

## Reproduce

```bash
python scripts/similarity_stats.py
```

Settings: `config/similarity_stats.json`; data file and dates: the `historical` section of `config/feeder.json`. Each `membership_<threshold>.csv` lists every analyzed date, its component and its direct neighbours.

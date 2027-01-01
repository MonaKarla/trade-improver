# Similarity statistics on real market data

Primary feature mode: `price_vol`, saved in this directory. Comparison: `price_only`, saved in [price_only/](price_only/summary.md).

Both feature modes exclude SPECIAL event days and use no simulated inputs. `price_vol` is the default because it adds observed volatility-market information to the price features; `price_only` remains available as the baseline.

| Features | Criterion | Days | % with an analogue, components | % with an analogue, neighbour sets | Components | Largest component | Singletons | Median neighbour-set size | % with an analogue, separated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| price_vol | q 1% | 1130 | 95.04% | 95.04% | 110 | 844 | 56 | 8 | 65.22% |
| price_vol | q 2% | 1130 | 97.70% | 97.70% | 48 | 1036 | 26 | 14 | 75.93% |
| price_vol | q 5% | 1130 | 99.12% | 99.12% | 19 | 1087 | 10 | 35 | 89.47% |
| price_only | q 1% | 1130 | 90.09% | 90.09% | 171 | 823 | 112 | 8 | 75.93% |
| price_only | q 2% | 1130 | 94.96% | 94.96% | 83 | 979 | 57 | 17 | 84.42% |
| price_only | q 5% | 1130 | 99.29% | 99.29% | 18 | 1094 | 8 | 47 | 93.81% |

## Feature mode: price_vol

- Data: S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)
- File: `data/historical/spx_daily.csv`; 1338 trading days, 2021-08-31 to 2026-12-29.
- Excluded: 49 days without complete features (mostly the initial warm-up), then 159 SPECIAL days.
- Event filter: `event_day` — SPECIAL if any high-impact event falls on the entry day itself. Real calendar: `event_filter/data/us_macro_events.csv`.
- Analyzed: **1130 AVERAGE days**, 2021-11-09 to 2026-12-29.
- Simulated `market_context`, simulated events, sentiment and modeled option Greeks are **excluded**.
- Features (`price_vol`) and weights: `vol_20d` 1, `return_5d` 1, `return_20d` 1, `dist_ma_50` 1, `days_to_month_end` 1, `cboe_vix` 1, `vix3m_to_vix` 1, `vix9d_to_vix` 1, `cboe_skew` 1, `vix_minus_realized_vol` 1, `cboe_vvix` 1.

### Volatility data

Each market day uses the volatility index close of the same date. If that date is missing, the latest earlier observation is used, up to 5 calendar days earlier. Later observations are never used to fill an earlier day.

| Index | Source | Available history | Same-day values | Forward-filled | Missing |
| --- | --- | --- | ---: | --- | ---: |
| VIX | [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) | 1990-01-02 to 2026-12-31 (9349 rows) | 1338 / 1338 | 0 | 0 |
| VIX3M | [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv) | 2009-09-18 to 2026-12-31 (4348 rows) | 1338 / 1338 | 0 | 0 |
| VIX9D | [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv) | 2011-01-04 to 2026-12-31 (4022 rows) | 1338 / 1338 | 0 | 0 |
| SKEW | [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv) | 1990-01-02 to 2026-12-31 (9302 rows) | 1337 / 1338 | 2024-11-29 | 0 |
| VVIX | [Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv) | 2006-03-06 to 2026-12-31 (5179 rows) | 1338 / 1338 | 0 | 0 |

`vix_minus_realized_vol` is VIX minus 100 × trailing 20-day realized volatility, in annualized percentage points. Term-structure features are VIX3M / VIX and VIX9D / VIX.

### Definitions

Price features come from `trade_improver.condor_usecase.prepare_features`. All features are standardized (population standard deviation) over all retained AVERAGE days.
The distance is the weighted RMS distance used by `AnalogueMatcher`: `d = sqrt(sum(w * difference**2) / sum(w))`.
Quantile mode links two distinct days when their distance is within the nearest q of all distinct unordered pairs of retained days. The cutoff is calibrated separately for each feature mode. With N pairs, k = floor(q × N); the k-th smallest distance is the cutoff, and all distances equal to it are included. Quantiles are global: an unusual day can have no neighbours, while a typical day can have many.

- **Connected components** (primary partition): each day belongs to exactly one set. Days are in the same set if connected by a chain of links. Chaining can put two dissimilar days in one component.
- **Neighbour sets**: one overlapping set per day, containing that day and every other day directly linked to it. This matches how an analogue search selects days.
- The percentage of dates in sets with more than one member is identical under both definitions: it counts days with at least one analogue other than themselves. The denominator is the number of analyzed AVERAGE days.

| Criterion | Distance cutoff | Equivalent similarity | % of all day pairs linked | % of links less than 20 trading days apart |
| --- | ---: | ---: | ---: | ---: |
| q 1% | 0.4472 | 83.33% | 1.00% | 36.05% |
| q 2% | 0.5128 | 79.18% | 2.00% | 24.45% |
| q 5% | 0.6174 | 72.40% | 5.00% | 14.79% |

### Connected components

| Criterion | Days | Days with an analogue | % | Sets | Singletons | 2–5 | 6–20 | >20 | Largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 1130 | 1074 | 95.04% | 110 | 56 | 46 | 6 | 2 | 844 |
| q 2% | 1130 | 1104 | 97.70% | 48 | 26 | 19 | 2 | 1 | 1036 |
| q 5% | 1130 | 1120 | 99.12% | 19 | 10 | 7 | 1 | 1 | 1087 |

### Neighbour sets

Each neighbour set includes its own day. There is one such set per analyzed day.

| Criterion | % of dates in sets > 1 | Sets | Singletons | 2–5 | 6–20 | >20 | Largest | Median size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 95.04% | 1130 | 56 | 382 | 454 | 238 | 60 | 8 |
| q 2% | 97.70% | 1130 | 26 | 254 | 381 | 469 | 119 | 14 |
| q 5% | 99.12% | 1130 | 10 | 109 | 310 | 701 | 237 | 35 |

### Only days at least 20 trading days apart

This diagnostic keeps the cutoff from the main analysis and removes links between days fewer than 20 trading days apart.

| Criterion | Days | % with an analogue | Components | Largest component | Singletons | Neighbour sets > 1: % | Largest neighbour set | Median neighbour-set size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 1130 | 65.22% | 413 | 673 | 393 | 65.22% | 53 | 4 |
| q 2% | 1130 | 75.93% | 281 | 834 | 272 | 75.93% | 102 | 9 |
| q 5% | 1130 | 89.47% | 124 | 998 | 119 | 89.47% | 223 | 28.5 |

### Largest components

| Criterion | Days | First date | Last date | Days by year | Mean realized vol | Mean VIX | Mean VIX3M / VIX |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| q 1% | 844 | 2021-11-09 | 2026-12-29 | 2021: 21, 2022: 59, 2023: 198, 2024: 206, 2025: 177, 2026: 183 | 12.66% | 17.05 | 1.141 |
| q 1% | 44 | 2022-05-13 | 2022-10-31 | 2022: 44 | 30.25% | 28.05 | 1.049 |
| q 1% | 16 | 2022-09-07 | 2023-03-08 | 2022: 4, 2023: 12 | 17.77% | 21.37 | 1.072 |
| q 2% | 1036 | 2021-11-09 | 2026-12-29 | 2021: 23, 2022: 178, 2023: 218, 2024: 215, 2025: 196, 2026: 206 | 14.60% | 18.51 | 1.126 |
| q 2% | 9 | 2022-11-17 | 2022-11-30 | 2022: 9 | 27.36% | 21.80 | 1.121 |
| q 2% | 7 | 2021-12-22 | 2021-12-31 | 2021: 7 | 18.92% | 17.62 | 1.277 |
| q 5% | 1087 | 2021-11-09 | 2026-12-29 | 2021: 33, 2022: 202, 2023: 219, 2024: 220, 2025: 201, 2026: 212 | 14.92% | 18.84 | 1.122 |
| q 5% | 9 | 2022-11-17 | 2022-11-30 | 2022: 9 | 27.36% | 21.80 | 1.121 |
| q 5% | 5 | 2025-04-16 | 2025-04-23 | 2025: 5 | 48.93% | 31.03 | 0.965 |

### Other event-filter modes

Features are restandardized and quantile cutoffs recalculated within each retained set.

| Event mode | AVERAGE days | Excluded SPECIAL | % with analogue at q 1% | % with analogue at q 2% | % with analogue at q 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `event_day` | 1130 | 159 | 95.04% | 97.70% | 99.12% |
| `entry_window` | 679 | 610 | 93.52% | 95.88% | 98.38% |
| `holding_period` | 292 | 997 | 90.07% | 94.18% | 96.58% |
| `full_to_expiration` | 1 | 1288 | 0.00% | 0.00% | 0.00% |
| `fomc_only` | 263 | 1026 | 81.75% | 90.49% | 96.58% |
| `fomc_earnings` | 263 | 1026 | 81.75% | 90.49% | 96.58% |

### Interpretation

- At q 1%, the largest component contains 844 of 1130 days (74.69%). 1.79% of pairs within components are directly similar.
- At q 2%, the largest component contains 1036 of 1130 days (91.68%). 2.38% of pairs within components are directly similar.
- At q 5%, the largest component contains 1087 of 1130 days (96.19%). 5.40% of pairs within components are directly similar.
- Connected components still chain together through intermediate days, so they do not form distinct market regimes. Quantile calibration reduces the number of links and makes each day's direct neighbour set smaller, but it does not remove this chaining.
- This is a descriptive, two-sided analysis: a day may match both earlier and later days, and standardization uses the whole sample. It is not a backtest and does not show predictive value.
- Quantile cutoffs also use the whole sample. They make the share of linked pairs comparable across feature modes; they do not establish that the linked days behave alike in the future.
- Cboe volatility indices can continue to update for up to about 15 minutes after the 4:00 p.m. ET stock-market close. Same-day closing values are used here; a decision made exactly at 4:00 p.m. may not yet have the final index close.

### Reproduce

```bash
python scripts/similarity_stats.py
```

Settings: `config/similarity_stats.json`; data file and dates: the `historical` section of `config/feeder.json`. Each `membership_<criterion>.csv` lists every analyzed date, its component and its direct neighbours. Quantile files are named `membership_q_<percent>.csv`.

## Feature mode: price_only

- Data: S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)
- File: `data/historical/spx_daily.csv`; 1338 trading days, 2021-08-31 to 2026-12-29.
- Excluded: 49 days without complete features (mostly the initial warm-up), then 159 SPECIAL days.
- Event filter: `event_day` — SPECIAL if any high-impact event falls on the entry day itself. Real calendar: `event_filter/data/us_macro_events.csv`.
- Analyzed: **1130 AVERAGE days**, 2021-11-09 to 2026-12-29.
- Simulated `market_context`, simulated events, sentiment and modeled option Greeks are **excluded**.
- Features (`price_only`) and weights: `vol_20d` 1, `return_5d` 1, `return_20d` 1, `dist_ma_50` 1, `days_to_month_end` 1.

### Definitions

Price features come from `trade_improver.condor_usecase.prepare_features`. All features are standardized (population standard deviation) over all retained AVERAGE days.
The distance is the weighted RMS distance used by `AnalogueMatcher`: `d = sqrt(sum(w * difference**2) / sum(w))`.
Quantile mode links two distinct days when their distance is within the nearest q of all distinct unordered pairs of retained days. The cutoff is calibrated separately for each feature mode. With N pairs, k = floor(q × N); the k-th smallest distance is the cutoff, and all distances equal to it are included. Quantiles are global: an unusual day can have no neighbours, while a typical day can have many.

- **Connected components** (primary partition): each day belongs to exactly one set. Days are in the same set if connected by a chain of links. Chaining can put two dissimilar days in one component.
- **Neighbour sets**: one overlapping set per day, containing that day and every other day directly linked to it. This matches how an analogue search selects days.
- The percentage of dates in sets with more than one member is identical under both definitions: it counts days with at least one analogue other than themselves. The denominator is the number of analyzed AVERAGE days.

| Criterion | Distance cutoff | Equivalent similarity | % of all day pairs linked | % of links less than 20 trading days apart |
| --- | ---: | ---: | ---: | ---: |
| q 1% | 0.3058 | 91.45% | 1.00% | 18.17% |
| q 2% | 0.3677 | 88.09% | 2.00% | 13.47% |
| q 5% | 0.4749 | 81.59% | 5.00% | 9.02% |

### Connected components

| Criterion | Days | Days with an analogue | % | Sets | Singletons | 2–5 | 6–20 | >20 | Largest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 1130 | 1018 | 90.09% | 171 | 112 | 52 | 6 | 1 | 823 |
| q 2% | 1130 | 1073 | 94.96% | 83 | 57 | 22 | 3 | 1 | 979 |
| q 5% | 1130 | 1122 | 99.29% | 18 | 8 | 9 | 0 | 1 | 1094 |

### Neighbour sets

Each neighbour set includes its own day. There is one such set per analyzed day.

| Criterion | % of dates in sets > 1 | Sets | Singletons | 2–5 | 6–20 | >20 | Largest | Median size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 90.09% | 1130 | 112 | 349 | 385 | 284 | 47 | 8 |
| q 2% | 94.96% | 1130 | 57 | 254 | 303 | 516 | 87 | 17 |
| q 5% | 99.29% | 1130 | 8 | 149 | 214 | 759 | 200 | 47 |

### Only days at least 20 trading days apart

This diagnostic keeps the cutoff from the main analysis and removes links between days fewer than 20 trading days apart.

| Criterion | Days | % with an analogue | Components | Largest component | Singletons | Neighbour sets > 1: % | Largest neighbour set | Median neighbour-set size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q 1% | 1130 | 75.93% | 303 | 773 | 272 | 75.93% | 43 | 6 |
| q 2% | 1130 | 84.42% | 196 | 900 | 176 | 84.42% | 79 | 14 |
| q 5% | 1130 | 93.81% | 76 | 1043 | 70 | 93.81% | 182 | 42.5 |

### Largest components

| Criterion | Days | First date | Last date | Days by year | Mean realized vol | Mean VIX | Mean VIX3M / VIX |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| q 1% | 823 | 2021-11-11 | 2026-12-29 | 2021: 31, 2022: 41, 2023: 203, 2024: 207, 2025: 168, 2026: 173 | 12.54% | — | — |
| q 1% | 11 | 2022-02-28 | 2026-03-31 | 2022: 6, 2025: 4, 2026: 1 | 20.57% | — | — |
| q 1% | 10 | 2022-02-01 | 2026-11-13 | 2022: 4, 2024: 2, 2026: 4 | 20.90% | — | — |
| q 2% | 979 | 2021-11-09 | 2026-12-29 | 2021: 33, 2022: 114, 2023: 219, 2024: 220, 2025: 196, 2026: 197 | 13.62% | — | — |
| q 2% | 19 | 2022-03-07 | 2026-12-16 | 2022: 12, 2025: 1, 2026: 6 | 27.47% | — | — |
| q 2% | 7 | 2022-06-01 | 2026-12-03 | 2022: 4, 2026: 3 | 31.17% | — | — |
| q 5% | 1094 | 2021-11-09 | 2026-12-29 | 2021: 33, 2022: 206, 2023: 219, 2024: 221, 2025: 201, 2026: 214 | 14.99% | — | — |
| q 5% | 5 | 2025-04-16 | 2025-04-23 | 2025: 5 | 48.93% | — | — |
| q 5% | 5 | 2025-04-24 | 2025-04-30 | 2025: 5 | 50.25% | — | — |

### Other event-filter modes

Features are restandardized and quantile cutoffs recalculated within each retained set.

| Event mode | AVERAGE days | Excluded SPECIAL | % with analogue at q 1% | % with analogue at q 2% | % with analogue at q 5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| `event_day` | 1130 | 159 | 90.09% | 94.96% | 99.29% |
| `entry_window` | 679 | 610 | 87.48% | 92.93% | 98.23% |
| `holding_period` | 292 | 997 | 80.14% | 87.33% | 96.23% |
| `full_to_expiration` | 1 | 1288 | 0.00% | 0.00% | 0.00% |
| `fomc_only` | 263 | 1026 | 79.85% | 89.73% | 97.34% |
| `fomc_earnings` | 263 | 1026 | 79.85% | 89.73% | 97.34% |

### Interpretation

- At q 1%, the largest component contains 823 of 1130 days (72.83%). 1.88% of pairs within components are directly similar.
- At q 2%, the largest component contains 979 of 1130 days (86.64%). 2.66% of pairs within components are directly similar.
- At q 5%, the largest component contains 1094 of 1130 days (96.81%). 5.33% of pairs within components are directly similar.
- Connected components still chain together through intermediate days, so they do not form distinct market regimes. Quantile calibration reduces the number of links and makes each day's direct neighbour set smaller, but it does not remove this chaining.
- This is a descriptive, two-sided analysis: a day may match both earlier and later days, and standardization uses the whole sample. It is not a backtest and does not show predictive value.
- Quantile cutoffs also use the whole sample. They make the share of linked pairs comparable across feature modes; they do not establish that the linked days behave alike in the future.

### Reproduce

```bash
python scripts/similarity_stats.py
```

Settings: `config/similarity_stats.json`; data file and dates: the `historical` section of `config/feeder.json`. Each `membership_<criterion>.csv` lists every analyzed date, its component and its direct neighbours. Quantile files are named `membership_q_<percent>.csv`.

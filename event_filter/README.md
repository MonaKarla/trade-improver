# Event filter: AVERAGE / SPECIAL routing

`event_filter/` classifies each day or trade window as **AVERAGE** or
**SPECIAL** using scheduled events. The current pipeline only handles average
days: **only AVERAGE proceeds**. SPECIAL days and windows are excluded and
routed to a separate special-day path, which is an interface stub only.
Special days need different parsing and evaluation rules; that is future work.

The principle behind it: behavior near major events is a different world, so
fit the trade between the major events.

## Event model

| Field | Meaning |
| --- | --- |
| `date` | Event date. |
| `type` | `FOMC`, `CPI`, `NFP` (Employment Situation / jobs report), `EARNINGS`, or any other label. |
| `impact` | `high`, `medium` or `low`. |
| `ticker` | `None` = market-wide. A symbol = single-stock event, applied only to that underlying. Index ETFs in the scanner (SPY, IWM, MDY, IJR, ...) are treated as market-wide. |
| `source` | Where the date came from (URL or provider name). |
| `is_simulated` | `True` for artificial dates. |
| `known_on` | Optional. The event is used only for decisions on or after this date. |

## Providers

* `SimulatedEventProvider(seed=...)`: deterministic ARTIFICIAL calendar with
  FOMC-like, CPI-like, NFP-like and optional quarterly earnings dates from a
  seeded hash. For testing the wiring only.
* `CsvEventProvider(path)`: reads `date,type` and optional `impact,ticker,
  source,is_simulated,name,known_on`.
* `bundled_macro_events()`: the official calendar below.

## Bundled official calendar

`data/us_macro_events.csv` holds **203 real dates**: 51 FOMC decision days,
76 CPI releases and 76 Employment Situation releases, from August 2021 to
December 2027. Each row carries its source URL and retrieval date
(2026-12-30).

* FOMC: <https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm>.
  The date is the decision day (second day of each scheduled meeting).
  The August 22, 2025 notation vote is not a scheduled meeting and is left out.
  2027 dates are marked tentative by the Fed until confirmed.
* CPI and Employment Situation: BLS yearly schedules,
  <https://www.bls.gov/schedule/2021/home.htm> through
  <https://www.bls.gov/schedule/2027/home.htm>. The October 2025 CPI and
  October 2025 Employment Situation were not published (2025 lapse in
  appropriations), so they are absent; the September 2025 releases appear on
  their delayed dates.

No earnings dates are bundled: these official sources have no earnings
calendar. Add them to a CSV with a `ticker` column.

## Classification

A trade window is `[entry, exit/expiration]`. The **checked horizon** is
either the full window (`horizon="full"`) or only the entry neighborhood
(`horizon="entry"`: entry through entry + `entry_window_days`), and is widened
by `buffer_before_days` / `buffer_after_days` (calendar days).

Two further horizons are used by named modes: `day` (the entry day only) and
`holding` (entry through entry + `holding_trading_days` weekdays).

A window is SPECIAL if a major event falls inside the checked horizon, applies
to the ticker, is at or above `min_impact`, and was known by the entry date.
Otherwise it is AVERAGE. A single day is classified as a window from that day
to itself (`classify_day`).

| Function | Purpose |
| --- | --- |
| `classify_window`, `classify_day` | AVERAGE or SPECIAL, with the major events named. |
| `route_windows` | Split windows into `(average, special)`. |
| `SpecialDayPath`, `UnimplementedSpecialDayPath` | Stub interface for the future special-day path; `handle` raises `NotImplementedError`. |
| `EventFilter.filter` | Older split into `kept` (AVERAGE) and `rejected` (SPECIAL). |
| `latest_end_before_next_event` | Latest end date or listed expiration before the next major event. |
| `event_distances` | Trading days to the next and since the previous major event (weekday counts, as in the condor use case). |

### Defaults

| Setting | Default |
| --- | --- |
| major events (`block_types`) | `None` = every event at or above `min_impact` (strict) |
| `min_impact` | `high` (FOMC, CPI, NFP and earnings in the bundled calendar) |
| `horizon` | `full` |
| `entry_window_days` | 5 (only used with `horizon="entry"`) |
| buffers | 0 / 0 days |

`EventFilterConfig.fomc_earnings_only()` is a looser, explicit option: only
FOMC and single-stock earnings are major, CPI and the jobs report are listed
as warnings.

### How many are SPECIAL

**The strict rule over the full 15-40 DTE window excludes nearly everything.**
A window of that length almost always contains a monthly CPI or jobs report.
This is reported as is; the default is not loosened silently. The checked
horizon is configurable so the entry neighborhood can be compared.

Scanner candidates (SYNTHETIC chains, scan date 2026-12-29, official dates):

| Setting | SPECIAL |
| --- | --- |
| strict, full window to expiration (default) | 67 of 67 |
| strict, entry neighborhood 5 days | 0 of 67 |
| FOMC/earnings only, full window | 42 of 67 |

On this scan date the next major release is the jobs report on 2027-01-08, so
the 5-day entry neighborhood is clear.

Trade Improver historical days (feasibility sample, five years to 2026-06-30,
official dates):

| Setting | SPECIAL |
| --- | --- |
| strict, the day itself | 153 of 1293 |
| strict, entry neighborhood 5 days | 594 of 1293 |
| strict, window to final exit (12 trading days) | 1132 of 1293 |
| strict, window to expiration (35 calendar days) | 1290 of 1293 |
| FOMC/earnings only, window to expiration | 1011 of 1293 |

## Selectable modes

Modes are named presets defined in [../config/event_filter.json](../config/event_filter.json).
Each has a description and a `config` object with the fields of
`EventFilterConfig`. None of these modes is the recommended rule; they are
alternatives to compare. List the current definitions with
`python scanner/run_scan.py --list-event-modes`.

| Mode | SPECIAL when |
| --- | --- |
| `event_day` | Any high-impact event falls on the entry day. |
| `entry_window` | Any high-impact event falls within 5 calendar days after entry, including entry. |
| `holding_period` | Any high-impact event falls within 9 weekdays after entry, including entry. |
| `full_to_expiration` | Any high-impact event falls between entry and expiration. |
| `fomc_only` | A high-impact FOMC decision falls between entry and expiration. |
| `fomc_earnings` | FOMC or the underlying's earnings fall between entry and expiration; CPI and NFP warn. |

Use the same mode name everywhere:

```python
from event_filter import EventFilter

f = EventFilter(events, mode="entry_window")
kept, special = average_only(index, days, f)          # pipeline hook
profile = event_profile(day, events, f)               # similarity gate
ranked = rerank_by_event_similarity(index, today, days, events, f)
```

The pipeline hooks, `event_profile` and `rerank_by_event_similarity` also
accept `mode="entry_window"`. With a named mode and no explicit horizon, a day
starts a window of 35 calendar days to expiration. Short horizons are capped
at expiration. Holding periods count weekdays, not exchange holidays.

```bash
python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv --event-mode entry_window
python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv --compare-event-modes
python scanner/run_scan.py --event-filter simulated --compare-event-modes event_day,fomc_only
python examples/event_filter_demo.py --modes
```
In Python, `event_filter.compare.compare_modes(windows, events, modes=None)`
returns the AVERAGE and SPECIAL counts for each mode on the same windows.

To add or change a mode, edit the configuration file. Omit fields to use the
defaults of `EventFilterConfig`, or set `based_on` to an earlier mode to copy
its settings. New modes can also be registered in Python with
`register_mode(name, EventFilterConfig(...), description)`.
`load_modes(path)` adds modes from a file; `load_modes(path, reset=True)`
replaces the registry. The scanner's `--event-modes-file PATH` adds modes from
another file. To use a different complete configuration, set
`TRADE_IMPROVER_CONFIG_EVENT_FILTER=PATH`. Unknown fields and invalid values
are errors.

**Fallback.** Event filtering itself remains opt-in. When it is enabled without
a mode, `fallback_mode` in the configuration file is used; it is set to
`full_to_expiration`, matching the previous strict default. Existing calls
that do not select a mode keep their previous day-level behavior: the pipeline
and similarity hooks classify only the day itself (plus buffers) when no
horizon is given. Select `mode="full_to_expiration"` to apply that mode's
window consistently to days too. An explicit `EventFilterConfig` can still be
passed to `EventFilter`. Legacy scanner flags `--event-policy strict` and
`--event-policy fomc-earnings` select `full_to_expiration` and `fomc_earnings`;
the older horizon and buffer flags override the selected mode.

## Pipeline hook

`event_filter/pipeline.py`:

* `average_only(index, days, event_filter, horizon_...)` keeps AVERAGE days
  and returns SPECIAL ones separately. Use it for today's candidates and for
  the historical analogue pool, so special days never enter analogue matching.
* `classify_days(...)` returns the classification of each day.
* `filter_candidate_days(...)` older kept/rejected split.
* `event_distance_columns(index, event_filter)` builds
  `days_to_next_event` / `days_since_event` from an event calendar.

All are opt-in; the existing pipeline and demos are unchanged.

## Scanner

```bash
python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv
python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv --event-horizon entry --event-entry-days 5
python scanner/run_scan.py --event-filter csv:event_filter/data/us_macro_events.csv --event-policy fomc-earnings
python scanner/run_scan.py --event-filter simulated
```

Only AVERAGE candidates are printed. `--event-buffer-before` and
`--event-buffer-after` set the buffers. Simulated events (or a CSV whose rows
are marked simulated) are refused together with a real ThinkorSwim CSV
(`--tos-csv`). Simulated calendars print a banner.

## Event similarity among AVERAGE days

`event_filter/similarity.py` adds explicit event-similarity criteria for
analogue matching. The existing similarity step already weights
`days_to_next_event` and `days_since_event` most heavily; this score extends
that idea and does not replace it.

It applies **only among AVERAGE days**. SPECIAL days are dropped before
scoring, and if today is SPECIAL nothing is returned, because today then
belongs to the future special-day path. No criterion compares high-impact
event types inside the window.

| Criterion | Similarity |
| --- | --- |
| `regime` | Hard gate: 0 if either day is SPECIAL under the selected mode (without a mode: the day itself plus buffers). |
| `nearest_event_type` | 1 if the nearest major event (previous or next) has the same type. |
| `phase` | Same side of the nearest major event (before vs after), times `1 / (1 + gap / 5)` for the trading-day distance gap. |
| `impact` | 1 if the nearest major event has the same impact level. |
| `minor_density` | `1 / (1 + gap / 2)` for the difference in the count of minor (below `min_impact`) events in the 35-calendar-day window. |

The score is the weighted mean of criteria 2-5, in [0, 1], returned with the
per-criterion breakdown. Default weights: `nearest_event_type` 1,
`phase` 2, `impact` 0.5, `minor_density` 0.5. **These weights and scales are
initial assumptions to be validated, not fitted values.**

Only information known at the entry date is used: scheduled dates are fine;
an event whose `known_on` is after the entry date is ignored; realized
surprises or outcomes of future events are never used.

`rerank_by_event_similarity(index, today, analogues, events, event_filter)`
is the opt-in hook for the similarity step. The bundled calendar has no minor
events, so `minor_density` is 1 for every pair until such events are added.

Example (feasibility sample, as of 2026-06-30, an AVERAGE day two trading days
before the jobs report): of the 50 existing similar days, 42 are AVERAGE; the
top matches share the nearest event type (NFP) and the "before" phase.

Prior art for this part: the score follows Gower's similarity for mixed
features (Gower 1971): each feature gets a similarity in [0, 1] (equality for
categorical features, range-scaled difference for numeric ones) and the
result is a weighted average. The `gower` package (MIT) implements this, but
is not added, to keep dependencies unchanged; the criteria are computed
directly. Regime gating before neighbour search is the standard way to keep
different regimes apart.

## Descriptive event-day moves

`event_filter/impact.py` compares the absolute close-to-close move on event
days with days that have no listed event, using `data/historical/spx_daily.csv`
and the official dates. It is **descriptive only**, not an event study with a
market model and not a forecast. It refuses simulated events.

| Group | Days | Mean abs. move | Median abs. move |
| --- | --- | --- | --- |
| CPI | 63 | 0.974% | 0.725% |
| FOMC | 43 | 0.963% | 0.850% |
| NFP | 61 | 0.951% | 0.793% |
| No listed event | 1171 | 0.744% | 0.554% |

In this sample CPI and jobs-report days moved about as much as FOMC days,
which supports treating them as major events in the strict default.

## Example

```bash
python examples/event_filter_demo.py
```

## Prior art

* **Exchange trading calendars.** `exchange_calendars` (Apache-2.0) and
  `pandas_market_calendars` (MIT) are the maintained libraries for trading
  sessions and holidays. They are not added as dependencies: trading-day
  distances here use `numpy.busday_count` (weekdays), the same convention the
  condor use case already uses, which keeps dependencies unchanged.
* **Event windows / blackouts.** Backtesting frameworks expose events as
  windows around a date (for example Zipline's event-window pipeline factors).
  The buffer-widened horizon test here follows that established pattern.
* **Event studies.** Python event-study packages exist (for example
  `eventstudy`, GPL-3.0, which does not fit this MIT project). The descriptive
  comparison follows the basic event-study idea of comparing event days with
  non-event days, without abnormal-return modeling.
* **Economic calendars.** No maintained library ships verified official
  FOMC/BLS dates, so the dates were taken from the official pages into a CSV.
* **Custom glue:** the event model, the AVERAGE/SPECIAL routing, ticker
  scoping and the adapters to the scanner and pipeline.

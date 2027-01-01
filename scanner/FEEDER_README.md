# Scanner feeder (data adapter)

The vertical credit-spread scanner keeps its **logic** separate from its
**data**. The screening rules in `scanner/scanner.py` never fetch quotes; they
only read option-chain rows handed to them by a *feeder*, an object that
implements the `ChainProvider` interface in `scanner/providers.py`.

Why: free data feeds give underlying prices and history, but not
ThinkorSwim-accurate option chains (bid/ask, open interest, volume, greeks).
Rather than invent quotes, the scanner runs on clearly labeled **synthetic**
chains while the logic is developed, and on a **ThinkorSwim CSV export** when
real chains are needed.

| File | Contents |
| --- | --- |
| `scanner/providers.py` | `ChainRow`, `ChainProvider`, `SyntheticChainProvider`, `TosCsvProvider` |
| `scanner/scanner.py` | Filters, spread construction, sizing, ranking, `MarketContext` |
| `scanner/run_scan.py` | Runnable scan (synthetic by default, `--tos-csv` for an export) |
| `config/feeder.json`, `src/trade_improver/feeder.py` | Validated feeder settings and historical daily-data loading |
| `src/trade_improver/scanner.py` | Thin re-export of the `scanner` package |
| `tests/test_scanner.py` | Unit tests |

## Configuration

`config/feeder.json` holds the feeder settings. The checked-in values reproduce
the previous defaults. The shared loader rejects unknown keys, duplicate keys,
wrong types and invalid values.

| Setting | Meaning |
| --- | --- |
| `mode` | `synthetic` (default) or `tos_csv`. |
| `synthetic` | Seed, as-of date, symbols with price, IV and liquidity, expiration days, strike bands and ranges, volatility skew, liquidity and spread parameters. These prices remain synthetic. |
| `tos_csv` | CSV path, as-of date, fallback underlying and price, encoding, delimiter, default IV, grid header depth, date formats, missing-value markers and flat-layout column aliases. |
| `historical` | Historical daily data: symbol (a label), CSV path, source description, and inclusive `start_date` / `end_date`. Used by the SPX examples and `examples/event_filter_demo.py`. |

Null dates and fallbacks keep the previous behavior: a null ThinkorSwim
`as_of` means today, and null historical dates load the whole file. A null
`tos_csv.path` requires a path from the CLI or constructor.
Relative paths **in the configuration file** are resolved against the repository
root. A path passed directly to the CLI or constructor remains relative to the
current working directory. Column aliases are normalized to lowercase letters
only (for example `openint`).

```bash
python scanner/run_scan.py --feeder-config my_feeder.json
python scanner/run_scan.py --feeder synthetic --feeder-config my_feeder.json
TRADE_IMPROVER_CONFIG_FEEDER=my_feeder.json PYTHONPATH=src python examples/spx_condor_usecase.py
```

Explicit constructor arguments and CLI options take precedence. `--tos-csv PATH`
selects the ThinkorSwim CSV mode. `--feeder synthetic` or `--feeder tos_csv`
overrides the configured mode. As before, the CLI `--as-of` applies only to
ThinkorSwim CSV; set `synthetic.as_of` for synthetic chains.
Configured ThinkorSwim CSV input also refuses simulated market context and
simulated events.

```python
from scanner import provider_from_config
from trade_improver.feeder import load_feeder_config, load_historical_ohlcv

provider = provider_from_config("my_feeder.json")
history = load_historical_ohlcv(load_feeder_config("my_feeder.json"))
```

## Row schema: `ChainRow`

Every feeder yields a list of `ChainRow`, one row per option contract:

| Field | Type | Meaning |
| --- | --- | --- |
| `underlying` | str | Symbol, e.g. `IWM` |
| `underlying_price` | float | Underlying price at the time of the chain |
| `expiration` | date | Expiration date |
| `dte` | int | Calendar days to expiration |
| `right` | str | `put` or `call` |
| `strike` | float | Strike |
| `bid` | float | Bid |
| `ask` | float | Ask |
| `mid` | float | Mid, `(bid + ask) / 2` if not supplied |
| `delta` | float | Signed delta (calls positive, puts negative) |
| `iv` | float | Implied volatility (0 if unknown; not used by the filters) |
| `open_interest` | int | Open interest |
| `volume` | int | Volume |

## Interface: `ChainProvider`

```python
class ChainProvider(Protocol):
    is_synthetic: bool
    def rows(self) -> list[ChainRow]: ...
```

`is_synthetic` tells the runner whether to print the SYNTHETIC banner. Any
object with these two members works, so a new feed is added by writing one
class that returns `ChainRow`s.

## `SyntheticChainProvider`

A deterministic, seeded generator (`seed=20261229` by default) of
plausible-but-synthetic chains. Prices and deltas come from zero-rate
Black-Scholes with a mild skew; bid/ask, open interest and volume come from
simple liquidity curves plus seeded noise. The default universe is `IWM`,
`IJR`, `MDY`, `XLF`, `EEM`, `TLT`, `XLE`, with expirations at 9, 17, 24, 31, 38
and 52 days from a fixed as-of date (2026-12-29), so some symbols and
expirations fall outside the filters on purpose.

**The symbol prices are made up, not current market prices.** Every run on
synthetic data prints a banner saying the data is SYNTHETIC and the output is
NOT trade advice. Use it only to test and tune the logic.

## `TosCsvProvider`

Reads a ThinkorSwim option-chain export saved as CSV. It downloads nothing.

How to get the file: in ThinkorSwim open the option chain on the **Trade**
tab, make sure the grid shows the **Bid, Ask, Delta, Impl Vol, Open Int** and
**Volume** columns, then export the grid or copy it into a spreadsheet and
save it as CSV.

Two layouts are accepted.

### 1. Flat layout (one contract per row)

Header names are case-insensitive. Required:

```text
underlying,underlying_price,expiration,right,strike,bid,ask,delta,open_interest,volume
IWM,221.40,2027-01-29,put,207.5,1.07,1.09,-0.21,8481,1703
```

Optional columns: `mid` (defaults to `(bid + ask) / 2`), `iv` (defaults to 0),
`dte` (defaults to `expiration - as_of`). `underlying` and `underlying_price`
may be left out of the file if passed to the constructor.

Accepted aliases: `right` / `type` / `putcall`; values `put`, `p`, `call`,
`c`. `open_interest` / `open int` / `oi`. `volume` / `vol`. `iv` / `impl vol`.
`underlying_price` / `spot`. Dates: `YYYY-MM-DD`, `MM/DD/YYYY`, `MM/DD/YY`,
`DD MON YY` (e.g. `29 JAN 27`).

### 2. ThinkorSwim "Option Chain" grid layout

Calls on the left and puts on the right of a shared `Strike` column, with an
expiration line before each block:

```text
Underlying,IWM
Last,221.40
,CALLS,,,,,,PUTS
Exp,Delta,Open.Int,Volume,Bid,Ask,Strike,Bid,Ask,Volume,Open.Int,Delta
29 JAN 27,(31) 31,,,,,,,,,,
,0.20,5000,500,1.20,1.24,235,1.07,1.09,1703,8481,-0.21
```

The symbol and price are read from an `Underlying` / `Symbol` line and a
`Last` / `Mark` line if present; otherwise pass them in:

```python
from datetime import date
from scanner import TosCsvProvider, ScanConfig, scan

provider = TosCsvProvider("iwm_chain.csv", as_of=date(2026, 12, 29),
                          underlying="IWM", underlying_price=221.40)
for c in scan(provider, ScanConfig())[:10]:
    print(c.spread_type, c.underlying, c.short_strike, c.long_strike, c.expiration)
```

Or from the command line:

```bash
python scanner/run_scan.py --tos-csv iwm_chain.csv --underlying IWM --price 221.40 --as-of 2026-12-29
```

Rows missing bid, ask or delta, or with `ask < bid`, are skipped and counted
in `provider.skipped_rows`. One file holds one underlying; scan several
underlyings by concatenating their rows (flat layout) or by calling the
scanner on the combined list with `find_spreads`.

**Caveat:** ThinkorSwim export layouts differ between versions and between
export routes. The grid reader was tested on hand-built files in this layout,
not on a real export. Check the parsed rows against the platform the first
time you use a real file.

## Wiring a real data feed later

1. Pick a source with historical and current option chains including bid/ask,
   open interest, volume and greeks (for example a paid market-data vendor or
   broker API).
2. Write a class with `is_synthetic = False` and a `rows()` method that maps
   the source's fields onto `ChainRow`.
3. Pass it to `scan(provider, ScanConfig(), MarketContext(...))`. Nothing in
   the screening logic changes.
4. `MarketContext` (greed/fear index, small-cap vs large-cap relative
   strength, put/call ratio) is filled only with real numbers supplied by the
   caller. Left empty, it is neutral and does not tilt bull puts vs bear calls.
   `market_context/` can supply these values; its current provider is a
   simulator with artificial numbers, enabled with `--context simulated` on
   synthetic chains only (see `market_context/README.md`).

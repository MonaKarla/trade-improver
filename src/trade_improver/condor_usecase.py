"""SPX iron-condor use case: similar historical days -> shift actions -> consistency.

HONESTY
-------
* Index levels (SPX daily OHLCV) and the similar-day search use REAL historical data.
* There is no free historical SPX option-chain data, so every option price and every
  P&L below is MODELED with the toy Black-Scholes pricer in pricing.py, using the
  trailing 20-day realized volatility as a stand-in for implied volatility.
  Nothing printed by this module is real trading performance.
* The similarity metric is a deliberately simple PLACEHOLDER, meant to be extended.

Flow (the project author's use case):
1. Today's signal: sell an SPX iron condor (anchored to the latest close).
2. Look ~5 years back and find the days most similar to today.
3. Run the condor scanner on each similar day to get the condor it would have signaled.
4. For each past signal, try entry shifts (wait T+1/T+2, strikes up/down,
   limit raise/lower, combinations) and model the outcome of each.
5. Surface the shift that gives the most consistent improvement as today's candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pandas as pd

from config.loader import load_settings, require

from .actions import UNCHANGED, Action, Leg, Stage, Trade, apply_action, enumerate_actions
from .backtest import DEFAULT_EXIT, FINAL_EXIT
from .data import MarketCalendar
from .pricing import limit_fills, mark

def load_condor_config(path=None) -> dict:
    def validate(c):
        for key in ("strike_grid", "wing_width", "short_sigma", "strike_step", "limit_step"):
            require(c[key] > 0, f"{key} must be positive")
        require(c["scan_min_vol"] <= c["scan_max_vol"],
                "scan_min_vol must be <= scan_max_vol")
        require(c["expiry_calendar_days"] > 0, "expiry_calendar_days must be positive")

    return load_settings(
        "condor_usecase",
        {
            "expiry_calendar_days": 35,
            "strike_grid": 5.0,
            "wing_width": 50.0,
            "short_sigma": 1.0,
            "strike_step": 5.0,
            "limit_step": 0.50,
            "cost_per_leg": 0.01,
            "vol_window": 20,
            "scan_min_vol": 0.08,
            "scan_max_vol": 0.30,
            "scan_max_abs_return_20d": 0.06,
            "n_similar": 50,
            "years": 5,
            "min_beat_unchanged": 0.5,
        },
        path,
        bounds={
            "expiry_calendar_days": (1, None),
            "cost_per_leg": (0, None),
            "vol_window": (2, None),
            "scan_min_vol": (0, None),
            "scan_max_vol": (0, None),
            "scan_max_abs_return_20d": (0, None),
            "n_similar": (1, None),
            "years": (1, None),
            "min_beat_unchanged": (0, 1),
        },
        validate=validate,
    )


_CONFIG = load_condor_config()

# Lifecycle follows backtest.py: the signal is known at the close of day t, the
# entry order is attempted at the close of t + 1 + delay, and the position is
# closed at the close of t + DEFAULT_EXIT (9 trading days after the signal).
EXPIRY_CALENDAR_DAYS = _CONFIG["expiry_calendar_days"]  # must fall after t + FINAL_EXIT
STRIKE_GRID = _CONFIG["strike_grid"]         # SPX strikes are listed in 5-point increments
WING_WIDTH = _CONFIG["wing_width"]         # long wings 50 points beyond the short strikes
SHORT_SIGMA = _CONFIG["short_sigma"]         # short strikes ~1 expected standard deviation OTM
STRIKE_STEP = _CONFIG["strike_step"]         # one "strike shift" moves the whole condor by 5 points
LIMIT_STEP = _CONFIG["limit_step"]         # one "limit shift" changes the minimum credit by 0.50
COST_PER_LEG = _CONFIG["cost_per_leg"]       # same toy cost as BacktestConfig, per share per leg
VOL_WINDOW = _CONFIG["vol_window"]
SIMILARITY_FEATURES = (
    "vol_20d",          # annualized 20-day realized volatility
    "return_5d",        # 5-day close-to-close return
    "return_20d",       # 20-day close-to-close return
    "dist_ma_50",       # close / 50-day moving average - 1
    "days_to_month_end",  # trading days left in the calendar month
)
# Scanner rule (simple placeholder): signal a condor only in a calm, non-trending market.
SCAN_MIN_VOL = _CONFIG["scan_min_vol"]
SCAN_MAX_VOL = _CONFIG["scan_max_vol"]
SCAN_MAX_ABS_RETURN_20D = _CONFIG["scan_max_abs_return_20d"]


@dataclass(frozen=True)
class CondorSignal:
    day: int
    date: pd.Timestamp
    spot: float
    volatility: float
    trade: Trade
    credit: float  # modeled credit at the signal close, per share


GREEK_FEATURES = ("delta", "gamma", "theta", "vega")
EVENT_FEATURES = ("days_to_next_event", "days_since_event")
# Optional columns supplied by a market_context provider (opt-in).
MARKET_CONTEXT_FEATURES = (
    "ctx_fear_greed",
    "ctx_small_cap_rotation",
    "ctx_institutional_positioning",
    "ctx_put_call_ratio",
)
ENRICHED_SIMILARITY_FEATURES = (
    SIMILARITY_FEATURES + GREEK_FEATURES + ("greed_index",) + EVENT_FEATURES
)


def event_distances(index: pd.DatetimeIndex, calendar: MarketCalendar) -> pd.DataFrame:
    """Business days to the next event and since the previous event.

    Only events whose schedule was known by that day's close are used.
    On an event day, days_since_event is 0 and the next event is a later one.
    """
    dates = pd.DatetimeIndex(index).to_numpy(dtype="datetime64[D]")
    events = sorted(calendar.events, key=lambda e: e.date)
    to_next = np.full(len(dates), np.nan)
    since = np.full(len(dates), np.nan)
    for i, day in enumerate(pd.DatetimeIndex(index)):
        known = [
            pd.Timestamp(e.date).normalize()
            for e in events
            if pd.Timestamp(e.known_on) <= day
        ]
        future = [e for e in known if e > day]
        past = [e for e in known if e <= day]
        if future:
            to_next[i] = np.busday_count(dates[i], np.datetime64(future[0], "D"))
        if past:
            since[i] = np.busday_count(np.datetime64(past[-1], "D"), dates[i])
    return pd.DataFrame(
        {"days_to_next_event": to_next, "days_since_event": since}, index=index
    )


def prepare_features(
    data: pd.DataFrame, *, calendar: MarketCalendar | None = None
) -> pd.DataFrame:
    """Add point-in-time features; row i uses only rows up to i.

    Supplying a calendar enables the enriched state: stored Greeks and greed
    index plus event proximity derived from that calendar.
    """
    f = pd.DataFrame(index=data.index)
    close = data["close"]
    logret = np.log(close).diff()
    f["vol_20d"] = logret.rolling(VOL_WINDOW).std(ddof=1) * sqrt(252.0)
    f["return_5d"] = close.pct_change(5)
    f["return_20d"] = close.pct_change(20)
    f["dist_ma_50"] = close / close.rolling(50).mean() - 1.0
    dates = pd.Series(pd.DatetimeIndex(data.index), index=data.index)
    month = dates.dt.to_period("M")
    # Trading days remaining in the month, counted on the observed calendar.
    f["days_to_month_end"] = month.groupby(month).transform("size") - month.groupby(month).cumcount() - 1
    # Modeled implied volatility proxy: trailing realized vol (never below 5%).
    f["iv_proxy"] = f["vol_20d"].clip(lower=0.05)
    if calendar is not None:
        required = list(GREEK_FEATURES) + ["greed_index"]
        missing = [c for c in required if c not in data.columns]
        # Real index data has no stored Greeks or greed index. If none of those
        # columns is present, use the calendar only for event proximity.
        if missing and len(missing) < len(required):
            raise ValueError("Missing enriched state columns: " + ", ".join(missing))
        for c in required:
            if c not in missing:
                f[c] = data[c].astype(float)
        distances = event_distances(pd.DatetimeIndex(data.index), calendar)
        for c in EVENT_FEATURES:
            f[c] = distances[c].to_numpy()
        # Optional market-context columns (see market_context/), used only as
        # comparability dimensions. Absent by default, so nothing changes.
        for c in MARKET_CONTEXT_FEATURES:
            if c in data.columns:
                f[c] = data[c].astype(float)
        # Complete the final, possibly partial month using known weekdays.
        last = pd.Timestamp(data.index[-1])
        month_end = last + pd.offsets.MonthEnd(0)
        future = pd.bdate_range(last + pd.Timedelta(days=1), month_end) if last < month_end else []
        holidays = {pd.Timestamp(h) for h in calendar.holidays}
        remaining = sum(pd.Timestamp(day) not in holidays for day in future)
        f.loc[(month == month.iloc[-1]).to_numpy(), "days_to_month_end"] += remaining
    return f


def with_iv_proxy(data: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    out["implied_volatility"] = features["iv_proxy"].fillna(0.20)
    return out


def _round_to(x: float, grid: float, mode: str) -> float:
    n = x / grid
    n = np.floor(n + 1e-9) if mode == "down" else np.ceil(n - 1e-9)
    return float(n * grid)


def build_condor(data: pd.DataFrame, features: pd.DataFrame, day: int) -> CondorSignal:
    """Construct the SPX iron condor a scanner would propose at the close of 'day'."""
    date = pd.Timestamp(data.index[day])
    spot = float(data["close"].iloc[day])
    vol = float(features["iv_proxy"].iloc[day])
    expiry = date + pd.Timedelta(days=EXPIRY_CALENDAR_DAYS)
    expected_sd = spot * vol * sqrt(EXPIRY_CALENDAR_DAYS / 365.0)
    short_put = _round_to(spot - SHORT_SIGMA * expected_sd, STRIKE_GRID, "down")
    short_call = _round_to(spot + SHORT_SIGMA * expected_sd, STRIKE_GRID, "up")
    legs = (
        Leg("put", short_put - WING_WIDTH, 1),
        Leg("put", short_put, -1),
        Leg("call", short_call, -1),
        Leg("call", short_call + WING_WIDTH, 1),
    )
    value, _ = mark(legs, expiry, date, data.iloc[day])
    credit = -value  # opening a short condor receives -value
    trade = Trade(
        legs,
        expiry,
        round(max(credit, 0.01), 2),
        side="credit",
        # The unchanged seed is filled at the modeled price on the entry day.
        # A limit shift turns it into a limit order at credit +/- LIMIT_STEP.
        market=True,
    )
    return CondorSignal(day, date, spot, vol, trade, credit)


def scan_condor(data: pd.DataFrame, features: pd.DataFrame, day: int) -> CondorSignal | None:
    """Placeholder condor scanner: returns the day's condor signal, or None.

    Rule: signal only when 20-day realized volatility is between SCAN_MIN_VOL and
    SCAN_MAX_VOL and the 20-day return is within +/- SCAN_MAX_ABS_RETURN_20D.
    """
    row = features.iloc[day]
    if not np.isfinite(row[list(SIMILARITY_FEATURES)]).all():
        return None
    if not (SCAN_MIN_VOL <= row["vol_20d"] <= SCAN_MAX_VOL):
        return None
    if abs(row["return_20d"]) > SCAN_MAX_ABS_RETURN_20D:
        return None
    return build_condor(data, features, day)


def find_similar_days(
    features: pd.DataFrame,
    today: int,
    candidates: list[int],
    n: int = _CONFIG["n_similar"],
    *,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """PLACEHOLDER similarity: Euclidean distance on z-scored SIMILARITY_FEATURES.

    Standardization uses the candidate days plus today. To be extended later
    (option greeks, sentiment, calendar/events, learned weights).
    """
    cols = list(SIMILARITY_FEATURES) if weights is None else list(weights)
    if weights is not None:
        w = np.asarray([weights[c] for c in cols], dtype=float)
        if not len(w) or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Similarity weights must be finite and positive.")
    pool = features.iloc[candidates][cols].to_numpy(dtype=float)
    target = features.iloc[today][cols].to_numpy(dtype=float)
    both = np.vstack([pool, target])
    mean = both.mean(axis=0)
    scale = both.std(axis=0)
    scale[scale < 1e-12] = 1.0
    squared = ((pool - target) / scale) ** 2
    if weights is not None:
        squared = squared * w
    dist = np.sqrt(squared.sum(axis=1))
    order = np.argsort(dist, kind="stable")[:n]
    return [(candidates[int(i)], float(dist[i])) for i in order]


def simulate_entry_shift(
    data: pd.DataFrame,
    signal: CondorSignal,
    action: Action,
    *,
    limit_step: float = LIMIT_STEP,
    strike_step: float = STRIKE_STEP,
    execution=None,
) -> tuple[float, bool]:
    """Model one entry shift of a past signal. Returns (P&L per share, filled).

    Same conventions as backtest.py: enter at the close of t + 1 + delay if the
    modeled credit meets the limit, otherwise no trade (P&L 0); close at the
    close of t + DEFAULT_EXIT. Toy costs per leg on open and close.

    execution: optional execution.ExecutionConfig. None or model="mid" keeps
    the behavior above. model="realistic" uses the spread, commission and
    trade-through fill rules in execution.py; "filled" is then True only if
    every leg filled.
    """
    if execution is not None and execution.model == "realistic":
        from .execution import simulate_realistic_entry

        res = simulate_realistic_entry(
            data, signal, action, execution, limit_step=limit_step, strike_step=strike_step
        )
        return res.pnl, res.filled
    t = signal.day
    seed = signal.trade
    order = apply_action(seed, action, limit_step=limit_step, strike_step=strike_step)
    i = t + 1 + order.delay
    exit_i = t + DEFAULT_EXIT
    if exit_i >= len(data):
        raise ValueError("Signal lifecycle extends past the end of the data.")

    def value(legs: tuple, k: int) -> float:
        return mark(legs, seed.expiration, pd.Timestamp(data.index[k]), data.iloc[k])[0]

    cash = -value(order.legs, i)
    if not limit_fills(order, cash):
        return 0.0, False
    fees = COST_PER_LEG * sum(abs(leg.quantity) for leg in order.legs)
    pnl = cash - fees + value(order.legs, exit_i) - fees
    return float(pnl), True


@dataclass
class UseCaseResult:
    today: CondorSignal
    today_scanned: bool
    similar: list[tuple[int, float]]
    signals: list[CondorSignal]
    table: pd.DataFrame
    decision: Action | None
    candidate_days: int


def select_shift(table: pd.DataFrame) -> Action:
    """Consistency rule used to pick one shift from a table of past-signal outcomes.

    An action must beat the unchanged signal on a majority of the past signals
    AND improve the mean modeled P&L. Among those, pick the highest
    "beat unchanged" share, then the highest mean P&L, then the simplest.
    Returns UNCHANGED when no action qualifies.
    """
    base_mean = float(table.loc[table["action"] == "unchanged", "mean_pnl"].iloc[0])
    eligible = table[
        (table["action"] != "unchanged")
        & (table["beat_unchanged"] > _CONFIG["min_beat_unchanged"])
        & (table["mean_pnl"] > base_mean)
    ]
    if eligible.empty:
        return UNCHANGED
    ranked = sorted(
        (row for _, row in eligible.iterrows()),
        key=lambda r: (-r["beat_unchanged"], -r["mean_pnl"], r["_action"].complexity),
    )
    return ranked[0]["_action"]


def run_usecase(
    raw: pd.DataFrame,
    *,
    n_similar: int = _CONFIG["n_similar"],
    years: int = _CONFIG["years"],
    individual_legs: bool = False,
    calendar: MarketCalendar | None = None,
    similarity_weights: dict[str, float] | None = None,
    extra_features: pd.DataFrame | None = None,
) -> UseCaseResult:
    features = prepare_features(raw, calendar=calendar)
    if extra_features is not None:
        for col in extra_features.columns:
            features[col] = extra_features[col].reindex(features.index).to_numpy()
    if calendar is not None and similarity_weights is None:
        raise ValueError("Provide similarity_weights together with calendar.")
    cols = list(SIMILARITY_FEATURES) if similarity_weights is None else list(similarity_weights)
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise ValueError("Missing similarity features: " + ", ".join(missing))
    data = with_iv_proxy(raw, features)
    today = len(data) - 1
    today_date = pd.Timestamp(data.index[today])

    today_signal = build_condor(data, features, today)
    today_scanned = scan_condor(data, features, today) is not None

    start = today_date - pd.DateOffset(years=years)
    candidates = [
        i
        for i in range(today)
        if pd.Timestamp(data.index[i]) >= start
        and i + FINAL_EXIT < today + 1  # lifecycle fully observed before today
        and np.isfinite(features.iloc[i][cols].to_numpy(dtype=float)).all()
    ]
    similar = find_similar_days(features, today, candidates, n_similar, weights=similarity_weights)
    signals = [s for s in (scan_condor(data, features, i) for i, _ in similar) if s is not None]

    actions = enumerate_actions(Stage.ENTRY, individual_legs=4 if individual_legs else 0)
    rows = []
    for action in actions:
        pnls, filled, improved = [], [], []
        for s in signals:
            base, _ = simulate_entry_shift(data, s, UNCHANGED)
            pnl, fill = simulate_entry_shift(data, s, action)
            pnls.append(pnl)
            filled.append(fill)
            improved.append(pnl > base + 1e-12)
        arr = np.array(pnls) if pnls else np.array([np.nan])
        rows.append(
            {
                "action": action.name,
                "signals": len(signals),
                "fill_rate": float(np.mean(filled)) if filled else np.nan,
                "mean_pnl": float(np.mean(arr)),
                "median_pnl": float(np.median(arr)),
                "win_rate": float(np.mean(arr > 0)) if pnls else np.nan,
                "beat_unchanged": float(np.mean(improved)) if improved else np.nan,
                "_action": action,
            }
        )
    table = pd.DataFrame(rows)

    decision = select_shift(table) if signals else None
    return UseCaseResult(
        today_signal, today_scanned, similar, signals, table, decision, len(candidates)
    )


def format_report(
    data: pd.DataFrame,
    result: UseCaseResult,
    source_note: str,
    *,
    synthetic: bool = False,
    similarity_weights: dict[str, float] | None = None,
) -> str:
    t = result.today
    legs = t.trade.legs
    lines = []
    p = lines.append
    if synthetic:
        p("SYNTHETIC IRON CONDOR FEASIBILITY DEMO")
        p("HONESTY: SYNTHETIC illustrative sample data with a DELIBERATELY EMBEDDED pattern.")
        p("         Prices, events, Greeks and greed index are synthetic; NOT real market data.")
        p("         All option prices, credits and P&L are MODELED with toy Black-Scholes")
        p("         (IV proxy = trailing 20-day realized volatility). NOT real trading performance.")
    else:
        p("SPX IRON CONDOR USE CASE - RESEARCH DEMO")
        p("HONESTY: SPX index levels and the similar-day search use REAL historical data.")
        p("         All option prices, credits and P&L are MODELED with toy Black-Scholes")
        p("         (IV proxy = trailing 20-day realized volatility). NOT real trading performance.")
    p(f"Data: {source_note}")
    p("")
    p("1) TODAY'S SIGNAL: SELL SPX IRON CONDOR")
    p(f"   Date (latest close): {t.date:%Y-%m-%d}    {'Synthetic index close' if synthetic else 'SPX close'}: {t.spot:,.2f}")
    p(f"   IV proxy (20d realized vol): {t.volatility:.2%}")
    p(f"   Expiration: {t.trade.expiration:%Y-%m-%d} ({EXPIRY_CALENDAR_DAYS} calendar days)")
    p(
        f"   Long put {legs[0].strike:.0f} / Short put {legs[1].strike:.0f} / "
        f"Short call {legs[2].strike:.0f} / Long call {legs[3].strike:.0f}   "
        f"(wing width {WING_WIDTH:.0f})"
    )
    p(f"   Modeled net credit (limit): {t.credit:.2f} per share")
    p(
        "   Scanner check for today: "
        + ("signal confirmed" if result.today_scanned else "scanner rule would NOT signal today")
    )
    p("")
    if similarity_weights is None:
        p("2) SIMILAR DAYS (placeholder similarity: z-scored "
          + ", ".join(SIMILARITY_FEATURES) + ")")
    else:
        p("2) SIMILAR DAYS (weighted similarity of z-scored features; weights multiply squared distances)")
        p("   " + ", ".join(f"{c}={w:g}" for c, w in similarity_weights.items()))
    p(f"   Candidate days in the ~5-year window: {result.candidate_days}")
    p(f"   Most similar days selected: {len(result.similar)}")
    if result.similar:
        ds = [pd.Timestamp(data.index[i]).strftime("%Y-%m-%d") for i, _ in result.similar]
        p("   Nearest 10: " + ", ".join(ds[:10]))
    p("")
    p("3) SCANNER ON THE SIMILAR DAYS")
    p(
        f"   Rule: {SCAN_MIN_VOL:.0%} <= 20d vol <= {SCAN_MAX_VOL:.0%} and "
        f"|20d return| <= {SCAN_MAX_ABS_RETURN_20D:.0%}"
    )
    p(f"   Similar days that produced a condor signal: {len(result.signals)} of {len(result.similar)}")
    p("")
    p("4) SHIFT ACTIONS ON THE PAST SIGNALS (modeled P&L per share)")
    p(
        f"   Entry at close of signal+1+delay; exit at close of signal+{DEFAULT_EXIT}; "
        f"strike step {STRIKE_STEP:.0f}; limit step {LIMIT_STEP:.2f}"
    )
    show = result.table.drop(columns=["_action"]).sort_values(
        ["beat_unchanged", "mean_pnl"], ascending=False
    )
    p(
        show.to_string(
            index=False,
            formatters={
                "fill_rate": lambda x: f"{x:.0%}",
                "win_rate": lambda x: f"{x:.0%}",
                "beat_unchanged": lambda x: f"{x:.0%}",
                "mean_pnl": lambda x: f"{x:+.2f}",
                "median_pnl": lambda x: f"{x:+.2f}",
            },
        )
    )
    p("")
    p("5) TODAY'S CANDIDATE DECISION")
    if result.decision is None:
        p("   No past signals in the similar-day set: no decision.")
    elif result.decision == UNCHANGED:
        p("   unchanged - no shift beat the raw signal consistently; take the signal as is.")
    else:
        r = result.table[result.table["action"] == result.decision.name].iloc[0]
        p(f"   {result.decision.name}")
        shifted = apply_action(
            t.trade, result.decision, limit_step=LIMIT_STEP, strike_step=STRIKE_STEP
        )
        entry_desc = "next close (T+1)" if shifted.delay == 0 else f"T+{1 + shifted.delay} close"
        price_desc = (
            f"limit: minimum credit {shifted.limit_price:.2f}"
            if not shifted.market
            else f"at the modeled price (signal-day modeled credit {t.credit:.2f})"
        )
        p(
            f"   Applied to today: enter at {entry_desc}; strikes "
            + "/".join(f"{leg.strike:.0f}" for leg in shifted.legs)
            + f"; {price_desc}"
        )
        p(
            f"   Across {int(r.signals)} past signals: beat unchanged {r.beat_unchanged:.0%}, "
            f"mean modeled P&L {r.mean_pnl:+.2f}, win rate {r.win_rate:.0%}, fill rate {r.fill_rate:.0%}"
        )
    p("")
    p("Reminder: modeled prices only; validate with real historical option quotes.")
    return "\n".join(lines)

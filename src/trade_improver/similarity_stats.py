"""Descriptive similarity statistics for real historical trading days."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

from config.loader import load_settings, require
from event_filter.events import CsvEventProvider
from event_filter.modes import filter_for_mode, get_mode, list_modes
from event_filter.pipeline import average_only

from .condor_usecase import SIMILARITY_FEATURES, prepare_features
from .event_sources import load_event_sources_config, load_vix, vix_feature
from .feeder import ROOT, get_feeder_config, historical_path, load_historical_ohlcv, resolve_path
from .volatility import MISSING_MODES, VOL_FEATURES, add_volatility_features

FEATURE_MODES = ("price_vol", "price_only", "real_events", "real_events_vix")
THRESHOLD_MODES = ("quantile", "fixed")
DISTANCE_MODES = ("weighted_rms", "euclidean")

DEFAULTS = {
    "threshold_mode": "quantile",
    "quantiles_percent": [1.0, 2.0, 5.0],
    "thresholds_percent": [70.0, 75.0, 80.0],
    "feature_mode": "price_vol",
    "compare_feature_modes": True,
    "volatility": {
        "paths": {
            symbol: f"data/historical/cboe_{symbol}_History.csv"
            for symbol in ("VIX", "VIX9D", "VIX3M", "SKEW", "VVIX")
        },
        "missing_data": "forward_fill",
        "max_fill_calendar_days": 5,
        "weights": {name: 1.0 for name in VOL_FEATURES},
    },
    "distance_mode": "weighted_rms",
    "event_mode": "event_day",
    "events_path": "event_filter/data/us_macro_events.csv",
    "output_dir": "results/similarity_stats",
    "min_separation_trading_days": 20,
    "compare_event_modes": True,
}


def load_similarity_stats_config(path=None) -> dict:
    def validate(c):
        t = c["thresholds_percent"]
        require(bool(t) and all(0 < x <= 100 for x in t),
                "thresholds_percent must contain values in (0, 100]")
        require(len(set(t)) == len(t), "thresholds_percent must not contain duplicates")
        require(c["threshold_mode"] in THRESHOLD_MODES,
                f"threshold_mode must be one of {THRESHOLD_MODES}")
        q = c["quantiles_percent"]
        require(bool(q) and all(0 < x <= 100 for x in q),
                "quantiles_percent must contain values in (0, 100]")
        require(len(set(q)) == len(q), "quantiles_percent must not contain duplicates")
        v = c["volatility"]
        require(v["missing_data"] in MISSING_MODES, f"volatility.missing_data must be one of {MISSING_MODES}")
        require(v["max_fill_calendar_days"] >= 0, "volatility.max_fill_calendar_days must be >= 0")
        require(all(w >= 0 for w in v["weights"].values()) and any(w > 0 for w in v["weights"].values()),
                "volatility.weights must be non-negative with at least one positive weight")
        require(all(path.strip() for path in v["paths"].values()),
                "volatility.paths must not be empty")
        require(c["feature_mode"] in FEATURE_MODES, f"feature_mode must be one of {FEATURE_MODES}")
        require(c["distance_mode"] in DISTANCE_MODES,
                f"distance_mode must be one of {DISTANCE_MODES}")
        get_mode(c["event_mode"])
        require(c["min_separation_trading_days"] >= 0,
                "min_separation_trading_days must be >= 0")
        for key in ("events_path", "output_dir"):
            require(bool(c[key].strip()), f"{key} must not be empty")

    return load_settings("similarity_stats", copy.deepcopy(DEFAULTS), path, validate=validate)


def distance_matrix(features: pd.DataFrame, weights: dict[str, float],
                    distance_mode: str = "weighted_rms") -> np.ndarray:
    """Symmetric all-pairs version of condor_usecase.find_similar_days.

    Features are standardized once over all retained days.
    """
    if distance_mode not in DISTANCE_MODES:
        raise ValueError(f"distance_mode must be one of {DISTANCE_MODES}")
    cols = list(weights)
    w = np.asarray([weights[c] for c in cols], dtype=float)
    if not len(w) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Similarity weights must be finite and positive.")
    x = features[cols].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Similarity features must be finite.")
    n = len(x)
    if n == 0:
        return np.empty((0, 0), dtype=float)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - x.mean(axis=0)) / scale
    squared = squareform(pdist(z * np.sqrt(w), metric="sqeuclidean"))
    if distance_mode == "weighted_rms":
        squared = squared / w.sum()
    return np.sqrt(squared)


def similarity_matrix(features: pd.DataFrame, weights: dict[str, float],
                      distance_mode: str = "weighted_rms") -> np.ndarray:
    """Convert distance to similarity with AnalogueMatcher's 1 / (1 + d**2)."""
    d = distance_matrix(features, weights, distance_mode)
    return 1.0 / (1.0 + d ** 2)


def quantile_cutoff(distances: np.ndarray, quantile_percent: float) -> float:
    """Distance cutoff for the nearest share of distinct unordered day pairs.

    k = floor(q * number of pairs). The k-th smallest distance is the cutoff;
    all pairs tied at that distance are included.
    """
    pairs = np.asarray(distances, dtype=float)[np.triu_indices(len(distances), k=1)]
    k = int(np.floor(len(pairs) * quantile_percent / 100.0 + 1e-9))
    if k <= 0:
        return -1.0
    k = min(k, len(pairs))
    return float(np.partition(pairs, k - 1)[k - 1])


def adjacency(similarity: np.ndarray, threshold: float,
              positions: np.ndarray | None = None, min_separation: int = 0) -> np.ndarray:
    """Edges where similarity >= threshold; a day is never its own analogue."""
    sim = np.asarray(similarity, dtype=float)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError("Similarity matrix must be square.")
    if not np.isfinite(sim).all() or not np.allclose(sim, sim.T):
        raise ValueError("Similarity matrix must be finite and symmetric.")
    a = sim >= threshold
    np.fill_diagonal(a, False)
    if min_separation > 0:
        pos = np.arange(len(sim)) if positions is None else np.asarray(positions)
        if len(pos) != len(sim):
            raise ValueError("positions must match the number of days.")
        a &= np.abs(pos[:, None] - pos[None, :]) >= min_separation
    return a


def components(a: np.ndarray) -> list[list[int]]:
    """Disjoint connected components, ordered by their earliest member."""
    n = len(a)
    if n == 0:
        return []
    _, labels = connected_components(csr_matrix(a), directed=False)
    groups: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        groups.setdefault(int(label), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def size_summary(sizes) -> dict:
    sizes = np.asarray(list(sizes), dtype=int)
    return {
        "number_of_sets": int(len(sizes)),
        "singletons": int((sizes == 1).sum()),
        "size_2_5": int(((sizes >= 2) & (sizes <= 5)).sum()),
        "size_6_20": int(((sizes >= 6) & (sizes <= 20)).sum()),
        "size_over_20": int((sizes > 20).sum()),
        "largest_set": int(sizes.max()) if len(sizes) else 0,
    }


def group_days(similarity: np.ndarray, threshold: float,
               positions: np.ndarray | None = None, min_separation: int = 0):
    return _group_adjacency(adjacency(similarity, threshold, positions, min_separation), threshold)


def group_nearest(distances: np.ndarray, cutoff: float,
                  positions: np.ndarray | None = None, min_separation: int = 0):
    """Link distinct days whose distance is <= cutoff."""
    a = distances <= cutoff
    np.fill_diagonal(a, False)
    if min_separation > 0:
        pos = np.arange(len(a)) if positions is None else np.asarray(positions)
        a &= np.abs(pos[:, None] - pos[None, :]) >= min_separation
    threshold = 1.0 / (1.0 + cutoff ** 2) if cutoff >= 0 else 1.0
    return _group_adjacency(a, threshold)


def _group_adjacency(a: np.ndarray, threshold: float):
    groups = components(a)
    n = len(a)
    degrees = a.sum(axis=1).astype(int)
    matched = int((degrees > 0).sum())
    pairs = int(np.triu(a, k=1).sum())
    coherent = 0
    internal_pairs = 0
    internal_similar = 0
    for g in groups:
        m = len(g)
        total = m * (m - 1) // 2
        similar = int(np.triu(a[np.ix_(g, g)], k=1).sum())
        internal_pairs += total
        internal_similar += similar
        if total == similar:
            coherent += 1
    summary = {
        "threshold_percent": float(round(threshold * 100, 10)),
        "total_days": n,
        "days_in_sets_over_1": matched,
        "percent_in_sets_over_1": float(100.0 * matched / n) if n else 0.0,
        "connected_components": {
            **size_summary(len(g) for g in groups),
            "fully_similar_sets": coherent,
            "internal_pair_percent_similar": (
                float(100.0 * internal_similar / internal_pairs) if internal_pairs else None
            ),
        },
        "neighbour_sets": {
            **size_summary(degrees + 1),
            "median_size": float(np.median(degrees + 1)) if n else 0.0,
        },
        "similar_pairs": pairs,
        "percent_of_all_pairs_similar": (
            float(100.0 * pairs / (n * (n - 1) / 2)) if n > 1 else 0.0
        ),
    }
    return summary, groups, a


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _display(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _day(x) -> str:
    return pd.Timestamp(x).date().isoformat()


def _label(t: float) -> str:
    return f"{t:g}".replace(".", "_")


def analyze(config: dict | None = None, feeder_config: dict | None = None):
    c = load_similarity_stats_config() if config is None else config
    fc = get_feeder_config() if feeder_config is None else feeder_config
    data_path = historical_path(fc)
    if data_path.resolve().is_relative_to((ROOT / "data/sample").resolve()):
        raise ValueError("Similarity statistics require real market data, not data/sample files.")

    loaded = load_historical_ohlcv(fc)
    # Keep only observed OHLCV; optional sentiment and other inputs are excluded.
    data = loaded[["open", "high", "low", "close", "volume"]].copy()

    events_path = resolve_path(c["events_path"])
    provider = CsvEventProvider(events_path)
    if provider.is_simulated:
        raise ValueError("Real market data cannot be filtered with simulated events.")
    events = provider.events()
    if not events:
        raise ValueError("The event calendar is empty.")
    if events[0].date > data.index[0].date():
        raise ValueError("The event calendar starts after the market data; filtering would be incomplete.")

    sources = load_event_sources_config()
    feature_mode = c["feature_mode"]
    inputs = {"market_data": data_path, "events": events_path}
    calendar = None
    if feature_mode in ("real_events", "real_events_vix"):
        from .data import Event, MarketCalendar

        real_path = resolve_path(sources["real_events_path"])
        real = CsvEventProvider(real_path)
        if real.is_simulated:
            raise ValueError("Simulated events cannot be used as similarity features.")
        selected = [e for e in real.events() if e.type in set(sources["event_types"])]
        if not selected:
            raise ValueError("No real events available for similarity features.")
        calendar = MarketCalendar(events=tuple(
            Event(pd.Timestamp(e.date),
                  pd.Timestamp(e.known_on) if e.known_on is not None else pd.Timestamp("1900-01-01"),
                  e.type)
            for e in selected
        ))
        inputs["similarity_events"] = real_path

    features = prepare_features(data, calendar=calendar)
    weights = {name: 1.0 for name in SIMILARITY_FEATURES}
    if calendar is not None:
        weights = {name: sources["similarity_weights"][name]
                   for name in (*SIMILARITY_FEATURES, "days_to_next_event", "days_since_event")}
    if feature_mode == "real_events_vix":
        vix_path = resolve_path(sources["vix_path"])
        vix = vix_feature(pd.DatetimeIndex(data.index), load_vix(str(vix_path)))
        features["vix_close"] = vix["vix_close"].to_numpy()
        weights["vix_close"] = sources["similarity_weights"]["vix_close"]
        inputs["vix"] = vix_path

    coverage = {}
    if feature_mode == "price_vol":
        features, vol_weights, paths, coverage = add_volatility_features(features, c["volatility"])
        weights.update(vol_weights)
        for symbol, path in paths.items():
            inputs[f"volatility_{symbol}"] = path

    cols = list(weights)
    finite = np.isfinite(features[cols].to_numpy(dtype=float)).all(axis=1)
    valid = [int(i) for i in np.flatnonzero(finite)]
    ef = filter_for_mode(events, c["event_mode"])
    ticker = fc["historical"]["symbol"]
    kept, special = average_only(pd.DatetimeIndex(data.index), valid, ef, ticker=ticker)
    if not kept:
        raise ValueError("No AVERAGE days with complete features remain.")
    positions = np.asarray(kept, dtype=int)
    retained = features.iloc[positions]
    dates = [_day(d) for d in retained.index]
    quantile = c["threshold_mode"] == "quantile"
    other_mode = "euclidean" if c["distance_mode"] == "weighted_rms" else "weighted_rms"
    if quantile:
        sim = distance_matrix(retained, weights, c["distance_mode"])
        other_sim = None
        thresholds = sorted(float(t) for t in c["quantiles_percent"])
    else:
        sim = similarity_matrix(retained, weights, c["distance_mode"])
        other_sim = similarity_matrix(retained, weights, other_mode)
        thresholds = sorted(float(t) for t in c["thresholds_percent"])
    results = []
    membership = {}
    separation = c["min_separation_trading_days"]

    def cutoff_for(matrix, t):
        return quantile_cutoff(matrix, t) if quantile else t / 100.0

    def group(matrix, cutoff, pos=None, sep=0):
        if quantile:
            return group_nearest(matrix, cutoff, pos, sep)
        return group_days(matrix, cutoff, pos, sep)

    for t in thresholds:
        threshold = cutoff_for(sim, t)
        summary, groups, links = group(sim, threshold)
        if quantile:
            summary["quantile_percent"] = t
            summary["distance_cutoff"] = threshold if threshold >= 0 else None
            if threshold < 0:
                summary["threshold_percent"] = None
        else:
            alt, _, _ = group_days(other_sim, threshold)
            summary["alternative_distance"] = {
                "distance_mode": other_mode,
                "percent_in_sets_over_1": alt["percent_in_sets_over_1"],
                "connected_components": alt["connected_components"],
                "neighbour_sets": alt["neighbour_sets"],
            }
        ii, jj = np.nonzero(np.triu(links, k=1))
        if len(ii):
            summary["percent_links_within_20_trading_days"] = float(
                100.0 * np.mean(np.abs(positions[jj] - positions[ii]) < 20))
        else:
            summary["percent_links_within_20_trading_days"] = None
        if separation > 0:
            sep, _, _ = group(sim, threshold, positions, separation)
            summary["separated"] = {
                "min_separation_trading_days": separation,
                "percent_in_sets_over_1": sep["percent_in_sets_over_1"],
                "connected_components": sep["connected_components"],
                "neighbour_sets": sep["neighbour_sets"],
            }
        summary["largest_components"] = []
        profile_cols = [col for col in ("vol_20d", "return_20d", "cboe_vix", "vix3m_to_vix",
                                        "cboe_skew") if col in retained.columns]
        for g in sorted(groups, key=lambda g: (-len(g), g[0]))[:3]:
            sub = retained.iloc[g]
            summary["largest_components"].append({
                "size": len(g),
                "first_date": dates[g[0]],
                "last_date": dates[g[-1]],
                "years": {str(y): int(n) for y, n in
                          pd.Series(sub.index.year).value_counts().sort_index().items()},
                "mean": {col: float(sub[col].mean()) for col in profile_cols},
            })
        rows = [None] * len(dates)
        for set_id, g in enumerate(groups, start=1):
            for i in g:
                neighbours = [dates[int(j)] for j in np.flatnonzero(links[i])]
                rows[i] = {
                    "date": dates[i],
                    "component_id": set_id,
                    "component_size": len(g),
                    "neighbour_set_size": len(neighbours) + 1,
                    "neighbours": ";".join(neighbours),
                }
        membership[("q_" if quantile else "") + _label(t)] = pd.DataFrame(rows)
        results.append(summary)

    comparisons = []
    if c["compare_event_modes"]:
        for mode in list_modes():
            k, sp = average_only(
                pd.DatetimeIndex(data.index), valid, filter_for_mode(events, mode.name),
                ticker=ticker,
            )
            row = {"event_mode": mode.name, "average_days": len(k),
                   "excluded_special": len(sp), "percent_in_sets_over_1": {}}
            ms = None
            if k:
                if mode.name == c["event_mode"]:
                    ms = sim
                elif quantile:
                    ms = distance_matrix(features.iloc[k], weights, c["distance_mode"])
                else:
                    ms = similarity_matrix(features.iloc[k], weights, c["distance_mode"])
            for t in thresholds:
                key = ("q " if quantile else "") + f"{t:g}"
                if ms is None:
                    value = None
                elif quantile:
                    aa = ms <= cutoff_for(ms, t)
                    np.fill_diagonal(aa, False)
                    value = float(100.0 * aa.any(axis=1).mean())
                else:
                    value = float(100.0 * adjacency(ms, t / 100.0).any(axis=1).mean())
                row["percent_in_sets_over_1"][key] = value
            comparisons.append(row)

    result = {
        "data": {
            "symbol": fc["historical"]["symbol"],
            "source": fc["historical"]["source"],
            "path": _display(data_path),
            "loaded_days": len(data),
            "loaded_start": _day(data.index[0]),
            "loaded_end": _day(data.index[-1]),
            "excluded_incomplete_features": int(len(data) - len(valid)),
            "excluded_special": len(special),
            "analyzed_days": len(kept),
            "analyzed_start": dates[0],
            "analyzed_end": dates[-1],
            "sha256": {key: {"path": _display(path), "sha256": _sha(path)}
                       for key, path in inputs.items()},
        },
        "event_filter": {
            "mode": c["event_mode"],
            "description": get_mode(c["event_mode"]).description,
            "events_path": _display(events_path),
        },
        "similarity": {
            "threshold_mode": c["threshold_mode"],
            "feature_mode": feature_mode,
            "distance_mode": c["distance_mode"],
            "weights": weights,
            "simulated_inputs": "excluded",
        },
        "volatility_coverage": coverage,
        "volatility_alignment": {
            "missing_data": c["volatility"]["missing_data"],
            "max_fill_calendar_days": c["volatility"]["max_fill_calendar_days"],
        } if coverage else None,
        "thresholds": results,
        "event_mode_comparison": comparisons,
    }
    return result, membership



def _criterion(t: dict) -> str:
    if "quantile_percent" in t:
        return f"q {t['quantile_percent']:g}%"
    return f"{t['threshold_percent']:g}%"


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.2f}%"


def render_markdown(r: dict) -> str:
    d, ef, s = r["data"], r["event_filter"], r["similarity"]
    quantile = s.get("threshold_mode") == "quantile"
    lines = [
        "# Similarity statistics on real market data",
        "",
        f"- Data: {d['source']}",
        f"- File: @{d['path']}@; {d['loaded_days']} trading days, "
        f"{d['loaded_start']} to {d['loaded_end']}.",
        f"- Excluded: {d['excluded_incomplete_features']} days without complete features "
        "(mostly the initial warm-up), "
        f"then {d['excluded_special']} SPECIAL days.",
        f"- Event filter: @{ef['mode']}@ — {ef['description']} "
        f"Real calendar: @{ef['events_path']}@.",
        f"- Analyzed: **{d['analyzed_days']} AVERAGE days**, "
        f"{d['analyzed_start']} to {d['analyzed_end']}.",
        "- Simulated @market_context@, simulated events, sentiment and modeled option Greeks "
        "are **excluded**.",
        f"- Features (@{s['feature_mode']}@) and weights: "
        + ", ".join(f"@{k}@ {v:g}" for k, v in s["weights"].items()) + ".",
        "",
    ]
    coverage = r.get("volatility_coverage") or {}
    if coverage:
        al = r["volatility_alignment"]
        lines += [
            "## Volatility data",
            "",
            "Each market day uses the volatility index close of the same date. "
            + (
                f"If that date is missing, the latest earlier observation is used, up to "
                f"{al['max_fill_calendar_days']} calendar days earlier. "
                if al["missing_data"] == "forward_fill" else
                "If that date is missing, the day is excluded. "
            )
            + "Later observations are never used to fill an earlier day.",
            "",
            "| Index | Source | Available history | Same-day values | Forward-filled | Missing |",
            "| --- | --- | --- | ---: | --- | ---: |",
        ]
        for symbol, info in coverage.items():
            src = info.get("source") or {}
            source = (f"[{src.get('provider', 'source')}]({src['url']})"
                      if src.get("url") else f"@{info['path']}@")
            filled = ", ".join(info["forward_filled_dates"]) or "0"
            lines.append(
                f"| {symbol} | {source} | {info['source_start']} to {info['source_end']} "
                f"({info['source_rows']} rows) | {info['same_day']} / {info['market_days']} | "
                f"{filled} | {info['missing_days']} |"
            )
        lines += [
            "",
            "@vix_minus_realized_vol@ is VIX minus 100 × trailing 20-day realized volatility, "
            "in annualized percentage points. Term-structure features are VIX3M / VIX and "
            "VIX9D / VIX.",
            "",
        ]

    lines += [
        "## Definitions",
        "",
        "Price features come from @trade_improver.condor_usecase.prepare_features@. "
        "All features are standardized (population standard deviation) over all retained "
        "AVERAGE days.",
    ]
    if s["distance_mode"] == "weighted_rms":
        lines.append(
            "The distance is the weighted RMS distance used by @AnalogueMatcher@: "
            "@d = sqrt(sum(w * difference**2) / sum(w))@."
        )
    else:
        lines.append(
            "The distance is the weighted Euclidean distance used by @find_similar_days@: "
            "@d = sqrt(sum(w * difference**2))@."
        )
    if quantile:
        lines += [
            "Quantile mode links two distinct days when their distance is within the nearest "
            "q of all distinct unordered pairs of retained days. The cutoff is calibrated "
            "separately for each feature mode. With N pairs, k = floor(q × N); the k-th "
            "smallest distance is the cutoff, and all distances equal to it are included. "
            "Quantiles are global: an unusual day can have no neighbours, while a typical "
            "day can have many.",
            "",
        ]
    else:
        lines += [
            "Fixed mode converts distance to @similarity = 1 / (1 + d**2)@, as in "
            "@AnalogueMatcher@. Two distinct days are linked when similarity is greater "
            "than or equal to the threshold.",
            "",
        ]
    lines += [
        "- **Connected components** (primary partition): each day belongs to exactly one set. "
        "Days are in the same set if connected by a chain of links. Chaining can put two "
        "dissimilar days in one component.",
        "- **Neighbour sets**: one overlapping set per day, containing that day and every "
        "other day directly linked to it. This matches how an analogue search selects days.",
        "- The percentage of dates in sets with more than one member is identical under both "
        "definitions: it counts days with at least one analogue other than themselves. "
        "The denominator is the number of analyzed AVERAGE days.",
        "",
    ]
    if quantile:
        lines += [
            "| Criterion | Distance cutoff | Equivalent similarity | % of all day pairs linked | % of links less than 20 trading days apart |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for t in r["thresholds"]:
            cut = t["distance_cutoff"]
            eq = t["threshold_percent"]
            lines.append(
                f"| {_criterion(t)} | {'n/a' if cut is None else f'{cut:.4f}'} | "
                f"{'n/a' if eq is None else f'{eq:.2f}%'} | "
                f"{t['percent_of_all_pairs_similar']:.2f}% | "
                f"{_pct(t['percent_links_within_20_trading_days'])} |"
            )
        lines.append("")

    lines += [
        "## Connected components",
        "",
        "| Criterion | Days | Days with an analogue | % | Sets | Singletons | 2–5 | 6–20 | >20 | Largest |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def dist(x):
        return (f"{x['singletons']} | {x['size_2_5']} | {x['size_6_20']} | "
                f"{x['size_over_20']} | {x['largest_set']}")

    for t in r["thresholds"]:
        g = t["connected_components"]
        lines.append(
            f"| {_criterion(t)} | {t['total_days']} | {t['days_in_sets_over_1']} | "
            f"{t['percent_in_sets_over_1']:.2f}% | {g['number_of_sets']} | {dist(g)} |"
        )
    lines += [
        "",
        "## Neighbour sets",
        "",
        "Each neighbour set includes its own day. There is one such set per analyzed day.",
        "",
        "| Criterion | % of dates in sets > 1 | Sets | Singletons | 2–5 | 6–20 | >20 | Largest | Median size |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in r["thresholds"]:
        g = t["neighbour_sets"]
        lines.append(
            f"| {_criterion(t)} | {t['percent_in_sets_over_1']:.2f}% | "
            f"{g['number_of_sets']} | {dist(g)} | {g['median_size']:g} |"
        )

    if any("separated" in t for t in r["thresholds"]):
        sep_days = next(t["separated"]["min_separation_trading_days"]
                        for t in r["thresholds"] if "separated" in t)
        lines += [
            "",
            f"## Only days at least {sep_days} trading days apart",
            "",
            "This diagnostic keeps the cutoff from the main analysis and removes links "
            f"between days fewer than {sep_days} trading days apart.",
            "",
            "| Criterion | Days | % with an analogue | Components | Largest component | Singletons | Neighbour sets > 1: % | Largest neighbour set | Median neighbour-set size |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for t in r["thresholds"]:
            sep = t.get("separated")
            if sep:
                g, n = sep["connected_components"], sep["neighbour_sets"]
                lines.append(
                    f"| {_criterion(t)} | {t['total_days']} | "
                    f"{sep['percent_in_sets_over_1']:.2f}% | {g['number_of_sets']} | "
                    f"{g['largest_set']} | {g['singletons']} | "
                    f"{sep['percent_in_sets_over_1']:.2f}% | {n['largest_set']} | "
                    f"{n['median_size']:g} |"
                )

    lines += [
        "",
        "## Largest components",
        "",
        "| Criterion | Days | First date | Last date | Days by year | Mean realized vol | Mean VIX | Mean VIX3M / VIX |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for t in r["thresholds"]:
        for g in t.get("largest_components", []):
            if g["size"] == 1:
                continue
            m = g["mean"]
            vix = f"{m['cboe_vix']:.2f}" if "cboe_vix" in m else "—"
            slope = f"{m['vix3m_to_vix']:.3f}" if "vix3m_to_vix" in m else "—"
            years = ", ".join(f"{y}: {n}" for y, n in g["years"].items())
            lines.append(
                f"| {_criterion(t)} | {g['size']} | {g['first_date']} | {g['last_date']} | "
                f"{years} | {100 * m['vol_20d']:.2f}% | {vix} | {slope} |"
            )

    if not quantile:
        lines += [
            "",
            "## Alternative distance",
            "",
            "| Criterion | Days with an analogue, alternative distance | Largest component |",
            "| --- | ---: | ---: |",
        ]
        for t in r["thresholds"]:
            alt = t["alternative_distance"]
            lines.append(
                f"| {_criterion(t)} | {alt['percent_in_sets_over_1']:.2f}% "
                f"(@{alt['distance_mode']}@) | {alt['connected_components']['largest_set']} |"
            )

    if r["event_mode_comparison"]:
        ts = list(r["event_mode_comparison"][0]["percent_in_sets_over_1"])
        lines += [
            "",
            "## Other event-filter modes",
            "",
            "Features are restandardized"
            + (" and quantile cutoffs recalculated" if quantile else "")
            + " within each retained set.",
            "",
            "| Event mode | AVERAGE days | Excluded SPECIAL | "
            + " | ".join(f"% with analogue at {t}%" for t in ts) + " |",
            "| --- | ---: | ---: | " + " | ".join("---:" for _ in ts) + " |",
        ]
        for row in r["event_mode_comparison"]:
            vals = [_pct(row["percent_in_sets_over_1"][t]) for t in ts]
            lines.append(
                f"| @{row['event_mode']}@ | {row['average_days']} | {row['excluded_special']} | "
                + " | ".join(vals) + " |"
            )

    lines += ["", "## Interpretation", ""]
    giant = False
    for t in r["thresholds"]:
        g = t["connected_components"]
        n = t["total_days"]
        internal = _pct(g["internal_pair_percent_similar"])
        if g["largest_set"] > 0.5 * n:
            giant = True
            lines.append(
                f"- At {_criterion(t)}, the largest component contains "
                f"{g['largest_set']} of {n} days ({100 * g['largest_set'] / n:.2f}%). "
                f"{internal} of pairs within components are directly similar."
            )
        elif g["singletons"] > 0.5 * n:
            lines.append(
                f"- At {_criterion(t)}, most days ({g['singletons']} of {n}) "
                "are singletons."
            )
        else:
            lines.append(
                f"- At {_criterion(t)}, the largest component contains "
                f"{g['largest_set']} of {n} days. {internal} of pairs within components "
                "are directly similar."
            )
    if giant:
        lines.append(
            "- Connected components still chain together through intermediate days, so they "
            "do not form distinct market regimes."
            + (" Quantile calibration reduces the number of links and makes each day's direct "
               "neighbour set smaller, but it does not remove this chaining." if quantile else "")
        )
    lines += [
        "- This is a descriptive, two-sided analysis: a day may match both earlier and later "
        "days, and standardization uses the whole sample. It is not a backtest and does not "
        "show predictive value.",
    ]
    if quantile:
        lines.append(
            "- Quantile cutoffs also use the whole sample. They make the share of linked pairs "
            "comparable across feature modes; they do not establish that the linked days "
            "behave alike in the future."
        )
    else:
        lines.append(
            "- The similarity score is a transformed distance, not a probability. Its absolute "
            "meaning depends on the conversion formula."
        )
    if coverage:
        lines.append(
            "- Cboe volatility indices can continue to update for up to about 15 minutes after "
            "the 4:00 p.m. ET stock-market close. Same-day closing values are used here; a "
            "decision made exactly at 4:00 p.m. may not yet have the final index close."
        )
    lines += [
        "",
        "## Reproduce",
        "",
        "@@@bash",
        "python scripts/similarity_stats.py",
        "@@@",
        "",
        "Settings: @config/similarity_stats.json@; data file and dates: the @historical@ "
        "section of @config/feeder.json@. Each @membership_<criterion>.csv@ lists every "
        "analyzed date, its component and its direct neighbours. Quantile files are named "
        "@membership_q_<percent>.csv@.",
        "",
    ]
    return "\n".join(lines).replace("@", chr(96))


def save(result: dict, membership: dict, output_dir: str | Path) -> Path:
    import json
    import re

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("membership_*.csv"):
        # Remove stale membership files written by previous runs of this script.
        if re.fullmatch(r"membership_(q_)?[0-9_]+\.csv", old.name):
            old.unlink()
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    for label, frame in membership.items():
        frame.to_csv(out / f"membership_{label}.csv", index=False, lineterminator="\n")
    return out


def save_comparison(runs: list, output_dir: str | Path) -> Path:
    """Save the primary run at the top level and other feature modes beside it."""
    out = resolve_path(output_dir)
    primary, membership = runs[0]
    save(primary, membership, out)
    modes = list(FEATURE_MODES)
    wanted = {r["similarity"]["feature_mode"] for r, _ in runs[1:]}
    for mode in modes:
        sub = out / mode
        if sub.is_dir() and mode not in wanted and (sub / "summary.json").exists():
            import re
            for old in sub.iterdir():
                if old.is_file() and (old.name in ("summary.json", "summary.md") or
                                      re.fullmatch(r"membership_(q_)?[0-9_]+\.csv", old.name)):
                    old.unlink()
            if not any(sub.iterdir()):
                sub.rmdir()
    if len(runs) == 1:
        return out

    first = primary["similarity"]["feature_mode"]
    lines = [
        "# Similarity statistics on real market data",
        "",
        f"Primary feature mode: @{first}@, saved in this directory. "
        + "Comparison: " + ", ".join(
            f"@{r['similarity']['feature_mode']}@, saved in "
            f"[{r['similarity']['feature_mode']}/]({r['similarity']['feature_mode']}/summary.md)"
            for r, _ in runs[1:]
        ) + ".",
        "",
        "Both feature modes exclude SPECIAL event days and use no simulated inputs. "
        "@price_vol@ is the default because it adds observed volatility-market information "
        "to the price features; @price_only@ remains available as the baseline.",
        "",
        "| Features | Criterion | Days | % with an analogue, components | % with an analogue, neighbour sets | Components | Largest component | Singletons | Median neighbour-set size | % with an analogue, separated |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    combined = ["\n".join(lines).replace("@", chr(96))]
    table = []
    for r, _ in runs:
        for t in r["thresholds"]:
            g, n = t["connected_components"], t["neighbour_sets"]
            sep = t.get("separated")
            table.append(
                f"| {r['similarity']['feature_mode']} | {_criterion(t)} | {t['total_days']} | "
                f"{t['percent_in_sets_over_1']:.2f}% | {t['percent_in_sets_over_1']:.2f}% | "
                f"{g['number_of_sets']} | {g['largest_set']} | {g['singletons']} | "
                f"{n['median_size']:g} | "
                f"{_pct(sep['percent_in_sets_over_1']) if sep else 'n/a'} |"
            )
    combined.append("\n".join(table))
    for i, (r, m) in enumerate(runs):
        if i > 0:
            save(r, m, out / r["similarity"]["feature_mode"])
        body = render_markdown(r).splitlines()
        body = body[1:]
        shifted = []
        in_code = False
        for line in body:
            if line.startswith(chr(96) * 3):
                in_code = not in_code
            if line.startswith("#") and not in_code:
                line = "#" + line
            shifted.append(line)
        combined += [
            "",
            f"## Feature mode: {r['similarity']['feature_mode']}",
            "\n".join(shifted),
        ]
    (out / "summary.md").write_text("\n".join(combined).rstrip() + "\n", encoding="utf-8")
    return out

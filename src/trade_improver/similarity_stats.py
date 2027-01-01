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

FEATURE_MODES = ("price_only", "real_events", "real_events_vix")
DISTANCE_MODES = ("weighted_rms", "euclidean")

DEFAULTS = {
    "thresholds_percent": [70.0, 75.0, 80.0],
    "feature_mode": "price_only",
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
        require(c["feature_mode"] in FEATURE_MODES, f"feature_mode must be one of {FEATURE_MODES}")
        require(c["distance_mode"] in DISTANCE_MODES,
                f"distance_mode must be one of {DISTANCE_MODES}")
        get_mode(c["event_mode"])
        require(c["min_separation_trading_days"] >= 0,
                "min_separation_trading_days must be >= 0")
        for key in ("events_path", "output_dir"):
            require(bool(c[key].strip()), f"{key} must not be empty")

    return load_settings("similarity_stats", copy.deepcopy(DEFAULTS), path, validate=validate)


def similarity_matrix(features: pd.DataFrame, weights: dict[str, float],
                      distance_mode: str = "weighted_rms") -> np.ndarray:
    """Symmetric all-pairs version of condor_usecase.find_similar_days.

    Features are standardized once over all retained days. Distance to
    similarity uses AnalogueMatcher's 1 / (1 + d**2).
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
    return 1.0 / (1.0 + squared)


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
    a = adjacency(similarity, threshold, positions, min_separation)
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
    sim = similarity_matrix(retained, weights, c["distance_mode"])
    other_mode = "euclidean" if c["distance_mode"] == "weighted_rms" else "weighted_rms"
    other_sim = similarity_matrix(retained, weights, other_mode)

    thresholds = sorted(float(t) for t in c["thresholds_percent"])
    results = []
    membership = {}
    separation = c["min_separation_trading_days"]
    for t in thresholds:
        threshold = t / 100.0
        summary, groups, a = group_days(sim, threshold)
        alt, _, _ = group_days(other_sim, threshold)
        summary["alternative_distance"] = {
            "distance_mode": other_mode,
            "percent_in_sets_over_1": alt["percent_in_sets_over_1"],
            "connected_components": alt["connected_components"],
            "neighbour_sets": alt["neighbour_sets"],
        }
        if separation > 0:
            sep, _, _ = group_days(sim, threshold, positions, separation)
            summary["separated"] = {
                "min_separation_trading_days": separation,
                "percent_in_sets_over_1": sep["percent_in_sets_over_1"],
                "connected_components": sep["connected_components"],
                "neighbour_sets": sep["neighbour_sets"],
            }
        rows = [None] * len(dates)
        for set_id, g in enumerate(groups, start=1):
            for i in g:
                neighbours = [dates[int(j)] for j in np.flatnonzero(a[i])]
                rows[i] = {
                    "date": dates[i],
                    "component_id": set_id,
                    "component_size": len(g),
                    "neighbour_set_size": len(neighbours) + 1,
                    "neighbours": ";".join(neighbours),
                }
        membership[_label(t)] = pd.DataFrame(rows)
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
                ms = sim if mode.name == c["event_mode"] else similarity_matrix(
                    features.iloc[k], weights, c["distance_mode"])
            for t in thresholds:
                row["percent_in_sets_over_1"][f"{t:g}"] = (
                    float(100.0 * adjacency(ms, t / 100.0).any(axis=1).mean())
                    if ms is not None else None
                )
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
            "feature_mode": feature_mode,
            "distance_mode": c["distance_mode"],
            "weights": weights,
            "simulated_inputs": "excluded",
        },
        "thresholds": results,
        "event_mode_comparison": comparisons,
    }
    return result, membership



def render_markdown(r: dict) -> str:
    d, ef, s = r["data"], r["event_filter"], r["similarity"]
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
        "## Definitions",
        "",
        "Features come from @trade_improver.condor_usecase.prepare_features@ and are "
        "standardized (population standard deviation) over all retained AVERAGE days.",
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
    lines += [
        "The SPX search itself returns only distances and picks the nearest days. "
        "To express a percentage, this analysis converts distance with the existing "
        "@AnalogueMatcher@ formula @similarity = 1 / (1 + d**2)@. "
        "Two distinct days are linked when similarity is greater than or equal to the threshold.",
        "",
        "- **Connected components** (primary partition): each day belongs to exactly one set. "
        "Days are in the same set if connected by a chain of links. Chaining can put two "
        "dissimilar days in one component.",
        "- **Neighbour sets**: one overlapping set per day, containing that day and every "
        "other day directly linked to it. This matches how an analogue search selects days.",
        "- The percentage of dates in sets with more than one member is identical under both "
        "definitions: it counts days with at least one analogue other than themselves. "
        "The denominator is the number of analyzed AVERAGE days.",
        "",
        "## Connected components",
        "",
        "| Threshold | Days | Days with an analogue | % | Sets | Singletons | 2–5 | 6–20 | >20 | Largest |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def dist(x):
        return (f"{x['singletons']} | {x['size_2_5']} | {x['size_6_20']} | "
                f"{x['size_over_20']} | {x['largest_set']}")

    for t in r["thresholds"]:
        g = t["connected_components"]
        lines.append(
            f"| {t['threshold_percent']:g}% | {t['total_days']} | {t['days_in_sets_over_1']} | "
            f"{t['percent_in_sets_over_1']:.2f}% | {g['number_of_sets']} | {dist(g)} |"
        )
    lines += [
        "",
        "## Neighbour sets",
        "",
        "Each neighbour set includes its own day. There is one such set per analyzed day.",
        "",
        "| Threshold | Sets | Singletons | 2–5 | 6–20 | >20 | Largest | Median size | % of all day pairs that are similar |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in r["thresholds"]:
        g = t["neighbour_sets"]
        lines.append(
            f"| {t['threshold_percent']:g}% | {g['number_of_sets']} | {dist(g)} | "
            f"{g['median_size']:g} | {t['percent_of_all_pairs_similar']:.2f}% |"
        )

    lines += [
        "",
        "## Sensitivity",
        "",
        "| Threshold | % of component pairs directly similar | Days with an analogue, separated in time | "
        "Days with an analogue, alternative distance | Largest component, alternative distance |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for t in r["thresholds"]:
        internal = t["connected_components"]["internal_pair_percent_similar"]
        internal_s = "n/a" if internal is None else f"{internal:.2f}%"
        sep = t.get("separated")
        sep_s = (f"{sep['percent_in_sets_over_1']:.2f}% "
                 f"(≥ {sep['min_separation_trading_days']} trading days)") if sep else "n/a"
        alt = t["alternative_distance"]
        lines.append(
            f"| {t['threshold_percent']:g}% | {internal_s} | {sep_s} | "
            f"{alt['percent_in_sets_over_1']:.2f}% (@{alt['distance_mode']}@) | "
            f"{alt['connected_components']['largest_set']} |"
        )

    if r["event_mode_comparison"]:
        ts = [f"{t['threshold_percent']:g}" for t in r["thresholds"]]
        lines += [
            "",
            "Comparison of event-filter modes (features restandardized within each retained set):",
            "",
            "| Event mode | AVERAGE days | Excluded SPECIAL | "
            + " | ".join(f"% with analogue at {t}%" for t in ts) + " |",
            "| --- | ---: | ---: | " + " | ".join("---:" for _ in ts) + " |",
        ]
        for row in r["event_mode_comparison"]:
            vals = [
                "n/a" if row["percent_in_sets_over_1"][t] is None
                else f"{row['percent_in_sets_over_1'][t]:.2f}%"
                for t in ts
            ]
            lines.append(
                f"| @{row['event_mode']}@ | {row['average_days']} | {row['excluded_special']} | "
                + " | ".join(vals) + " |"
            )

    lines += ["", "## Interpretation", ""]
    for t in r["thresholds"]:
        g = t["connected_components"]
        n = t["total_days"]
        if g["largest_set"] > 0.5 * n:
            internal = g["internal_pair_percent_similar"]
            intra = "" if internal is None else (
                f" {internal:.2f}% of pairs within components are directly similar."
            )
            lines.append(
                f"- At {t['threshold_percent']:g}%, the largest component contains "
                f"{g['largest_set']} of {n} days. Connected components do not form "
                f"distinct market regimes at this threshold.{intra}"
            )
        elif g["singletons"] > 0.5 * n:
            lines.append(
                f"- At {t['threshold_percent']:g}%, most days ({g['singletons']} of {n}) "
                "are singletons: this threshold rarely finds an analogue with the chosen metric."
            )
    lines += [
        "- This is a descriptive, two-sided analysis: a day may match both earlier and later "
        "days, and standardization uses the whole sample. It is not a backtest and does not "
        "show predictive value.",
        "- Rolling price features overlap for nearby days, so many analogues are neighbouring "
        "sessions. The separated-in-time column shows how much this matters.",
        "- The similarity score is a transformed distance, not a probability. Its absolute "
        "meaning depends on the conversion formula.",
        "",
        "## Reproduce",
        "",
        "@@@bash",
        "python scripts/similarity_stats.py",
        "@@@",
        "",
        "Settings: @config/similarity_stats.json@; data file and dates: the @historical@ "
        "section of @config/feeder.json@. Each @membership_<threshold>.csv@ lists every "
        "analyzed date, its component and its direct neighbours.",
        "",
    ]
    return "\n".join(lines).replace("@", chr(96))


def save(result: dict, membership: dict, output_dir: str | Path) -> Path:
    import json

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("membership_*.csv"):
        # Remove stale membership files written by previous runs of this script.
        suffix = old.name[len("membership_"):-len(".csv")]
        if suffix and all(ch.isdigit() or ch == "_" for ch in suffix):
            old.unlink()
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(result), encoding="utf-8")
    for label, frame in membership.items():
        frame.to_csv(out / f"membership_{label}.csv", index=False, lineterminator="\n")
    return out

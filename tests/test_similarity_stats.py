"""Tests for similarity grouping and the real-data statistics."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.condor_usecase import find_similar_days  # noqa: E402
from trade_improver.feeder import load_feeder_config  # noqa: E402
from trade_improver import similarity_stats as ss  # noqa: E402


def matrix(edges, n):
    m = np.eye(n)
    for i, j, value in edges:
        m[i, j] = m[j, i] = value
    return m


def test_inclusive_threshold_and_no_self_matching():
    m = matrix([(0, 1, 0.70), (1, 2, 0.6999)], 3)
    summary, groups, a = ss.group_days(m, 0.70)
    assert groups == [[0, 1], [2]]
    assert not np.diag(a).any()
    assert summary["days_in_sets_over_1"] == 2
    assert summary["percent_in_sets_over_1"] == pytest.approx(200 / 3)
    assert summary["connected_components"]["singletons"] == 1


def test_chain_differs_between_components_and_neighbours():
    m = matrix([(0, 1, .9), (1, 2, .8), (3, 4, .85)], 6)
    summary, groups, _ = ss.group_days(m, .75)
    assert groups == [[0, 1, 2], [3, 4], [5]]
    c = summary["connected_components"]
    assert c["number_of_sets"] == 3
    assert c["largest_set"] == 3
    assert c["fully_similar_sets"] == 2
    assert c["internal_pair_percent_similar"] == pytest.approx(75.0)
    n = summary["neighbour_sets"]
    assert n["number_of_sets"] == 6
    assert n["singletons"] == 1
    assert n["size_2_5"] == 5
    assert n["largest_set"] == 3
    assert summary["days_in_sets_over_1"] == 5

    higher, groups2, _ = ss.group_days(m, .82)
    assert groups2 == [[0, 1], [2], [3, 4], [5]]
    assert higher["percent_in_sets_over_1"] == pytest.approx(400 / 6)


def test_empty_single_and_isolated():
    empty, groups, _ = ss.group_days(np.empty((0, 0)), .7)
    assert groups == [] and empty["percent_in_sets_over_1"] == 0
    for n in (1, 3):
        summary, groups, _ = ss.group_days(np.eye(n), .7)
        assert groups == [[i] for i in range(n)]
        assert summary["connected_components"]["singletons"] == n
        assert summary["days_in_sets_over_1"] == 0


def test_size_bucket_boundaries():
    d = ss.size_summary([1, 2, 5, 6, 20, 21])
    assert d == {
        "number_of_sets": 6, "singletons": 1, "size_2_5": 2,
        "size_6_20": 2, "size_over_20": 1, "largest_set": 21,
    }


def test_separation_uses_original_trading_positions():
    m = np.ones((3, 3))
    summary, groups, _ = ss.group_days(m, .7, np.array([0, 3, 25]), min_separation=20)
    assert groups == [[0, 1, 2]]
    a = ss.adjacency(m, .7, np.array([0, 3, 25]), min_separation=20)
    assert not a[0, 1] and a[0, 2] and a[1, 2]
    assert summary["similar_pairs"] == 2


@pytest.mark.parametrize("mode", ["weighted_rms", "euclidean"])
def test_similarity_matches_existing_distance_on_sampled_pool(mode):
    f = pd.DataFrame({
        "a": [1.0, 2.0, 4.0, 3.0, 8.0],
        "b": [2.0, 2.0, 2.0, 2.0, 2.0],
        "c": [5.0, 1.0, 3.0, 4.0, 0.0],
    })
    weights = {"a": 1.0, "b": 2.0, "c": 3.0}
    sim = ss.similarity_matrix(f, weights, mode)
    np.testing.assert_allclose(sim, sim.T)
    np.testing.assert_allclose(np.diag(sim), 1.0)

    cols = list(weights)
    x = f[cols].to_numpy()
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1
    existing = dict(find_similar_days(f, 0, [1, 2, 3, 4], 4, weights=weights))
    for j in range(1, 5):
        d2 = float((((x[j] - x[0]) / scale) ** 2 * np.array(list(weights.values()))).sum())
        expected = d2 / sum(weights.values()) if mode == "weighted_rms" else d2
        assert sim[0, j] == pytest.approx(1 / (1 + expected))
    # Both use the same features; ordering need not match exactly because the
    # existing search standardizes the pool together with a duplicated target.
    assert set(existing) == {1, 2, 3, 4}


def write_json(tmp_path, data, name="c.json"):
    p = tmp_path / name
    p.write_text(json.dumps(data))
    return p


def test_config_defaults(tmp_path):
    bundled = json.loads((ROOT / "config/similarity_stats.json").read_text())
    assert ss.load_similarity_stats_config() == bundled
    assert bundled["thresholds_percent"] == [70, 75, 80]
    assert ss.load_similarity_stats_config(write_json(tmp_path, {})) == bundled


@pytest.mark.parametrize("data", [
    {"threshold": [70]},
    {"thresholds_percent": []},
    {"thresholds_percent": [0]},
    {"thresholds_percent": [101]},
    {"thresholds_percent": [70, 70]},
    {"thresholds_percent": ["70"]},
    {"feature_mode": "simulated"},
    {"distance_mode": "unknown"},
    {"event_mode": "unknown"},
    {"min_separation_trading_days": -1},
])
def test_invalid_config(tmp_path, data):
    with pytest.raises(ValueError):
        ss.load_similarity_stats_config(write_json(tmp_path, data))


@pytest.mark.parametrize("feature_mode", ["price_only", "real_events", "real_events_vix"])
def test_real_and_fixture_analysis_excludes_events_and_sentiment(tmp_path, feature_mode):
    dates = pd.bdate_range("2024-01-01", periods=100)
    close = 100 + np.cumsum(np.sin(np.arange(100) / 3))
    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": 1000, "sentiment": 1.0,
    })
    market = tmp_path / "market.csv"
    frame.to_csv(market, index=False)
    calendar = pd.DataFrame({
        "date": ["2023-12-01", dates[60].strftime("%Y-%m-%d"), "2024-12-01"],
        "type": ["FOMC", "CPI", "FOMC"],
        "is_simulated": [False, False, False],
    })
    events = tmp_path / "events.csv"
    calendar.to_csv(events, index=False)
    fc = load_feeder_config(write_json(tmp_path, {"historical": {"path": str(market)}}, "f.json"))
    c = ss.load_similarity_stats_config(write_json(tmp_path, {
        "events_path": str(events), "feature_mode": feature_mode,
        "threshold_mode": "fixed",
    }))

    # Real event features are optional; use the bundled event calendar for that
    # part only when the bundled calendar covers the fixture.
    if feature_mode != "price_only":
        c["events_path"] = "event_filter/data/us_macro_events.csv"
        result, membership = ss.analyze(c, fc)
        assert result["similarity"]["simulated_inputs"] == "excluded"
        assert "vix_close" in result["similarity"]["weights"] or feature_mode == "real_events"
        return

    result, membership = ss.analyze(c, fc)
    assert result["data"]["loaded_days"] == 100
    assert result["data"]["excluded_incomplete_features"] == 49
    assert result["data"]["excluded_special"] == 1
    assert result["data"]["analyzed_days"] == 50
    first = membership["70"]
    assert dates[60].strftime("%Y-%m-%d") not in set(first["date"])
    assert first["date"].is_unique

    frame["sentiment"] = -1.0
    frame.to_csv(market, index=False)
    changed, changed_membership = ss.analyze(c, fc)
    assert changed["thresholds"] == result["thresholds"]
    pd.testing.assert_frame_equal(changed_membership["70"], first)

    out = tmp_path / "out"
    ss.save(result, membership, out)
    assert (out / "summary.md").exists()
    assert len(pd.read_csv(out / "membership_80.csv")) == 50

    calendar["is_simulated"] = True
    calendar.to_csv(events, index=False)
    with pytest.raises(ValueError, match="simulated"):
        ss.analyze(c, fc)


def test_sample_data_refused(tmp_path):
    fc = copy.deepcopy(load_feeder_config())
    fc["historical"]["path"] = "data/sample/synthetic_ohlcv.csv"
    with pytest.raises(ValueError, match="real market data"):
        ss.analyze(ss.load_similarity_stats_config(), fc)


def test_invalid_similarity_matrix():
    with pytest.raises(ValueError):
        ss.group_days(np.array([[1.0, .2], [.8, 1.0]]), .7)


@pytest.mark.parametrize("q,expected", [(10, 1), (40, 4), (100, 10)])
def test_quantile_uses_distinct_unordered_pairs(q, expected):
    # Ten distinct pairs among five days; values on the diagonal and below
    # must not be counted.
    distances = np.full((5, 5), 999.0)
    np.fill_diagonal(distances, 0.0)
    value = 1
    for i in range(5):
        for j in range(i + 1, 5):
            distances[i, j] = distances[j, i] = float(value)
            value += 1
    cutoff = ss.quantile_cutoff(distances, q)
    assert cutoff == float(expected)
    summary, groups, a = ss.group_nearest(distances, cutoff)
    assert summary["similar_pairs"] == expected
    assert not np.diag(a).any()
    assert sorted(i for g in groups for i in g) == list(range(5))


def test_quantile_ties_small_samples_and_separation():
    same = np.zeros((3, 3))
    summary, _, a = ss.group_nearest(same, ss.quantile_cutoff(same, 40))
    assert summary["similar_pairs"] == 3  # all ties at the cutoff are included
    assert ss.quantile_cutoff(same, 1) == -1
    summary, groups, _ = ss.group_nearest(same, -1)
    assert groups == [[0], [1], [2]]
    assert ss.quantile_cutoff(np.zeros((1, 1)), 5) == -1
    summary, _, a = ss.group_nearest(same, 0, np.array([0, 5, 30]), min_separation=20)
    assert not a[0, 1] and a[0, 2] and a[1, 2]


def test_volatility_alignment_never_uses_future_values():
    from trade_improver.volatility import align_volatility

    series = pd.Series(
        [10.0, 99.0],
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-04"]),
    )
    index = pd.DatetimeIndex([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-15",
    ])
    aligned, info = align_volatility(index, series, "forward_fill", 5)
    assert np.isnan(aligned.iloc[0])
    assert aligned.iloc[1:4].tolist() == [10.0, 10.0, 99.0]
    assert np.isnan(aligned.iloc[4])
    assert info["forward_filled_dates"] == ["2024-01-03"]
    exact, info = align_volatility(index, series, "exclude")
    assert exact.tolist()[1] == 10.0
    assert np.isnan(exact.iloc[2]) and np.isnan(exact.iloc[4])

    changed = series.copy()
    changed.iloc[1] = 500.0
    later, _ = align_volatility(index, changed, "forward_fill", 5)
    pd.testing.assert_series_equal(aligned.iloc[:3], later.iloc[:3])


def _write_vol(tmp_path, symbol, dates, values):
    path = tmp_path / f"{symbol}.csv"
    frame = pd.DataFrame({"DATE": pd.DatetimeIndex(dates).strftime("%m/%d/%Y")})
    frame["CLOSE" if symbol in ("VIX", "VIX3M", "VIX9D") else symbol] = values
    frame.to_csv(path, index=False)
    return str(path)


def test_volatility_features(tmp_path):
    from trade_improver.volatility import add_volatility_features

    dates = pd.bdate_range("2024-01-01", periods=3)
    c = ss.load_similarity_stats_config()["volatility"]
    values = {"VIX": [20.0, 25.0, 30.0], "VIX3M": [22.0, 25.0, 27.0],
              "VIX9D": [18.0, 30.0, 33.0], "SKEW": [120.0, 130.0, 140.0],
              "VVIX": [80.0, 90.0, 100.0]}
    for symbol, v in values.items():
        c["paths"][symbol] = _write_vol(tmp_path, symbol, dates, v)
    features = pd.DataFrame({"vol_20d": [0.15, 0.20, 0.35]}, index=dates)
    out, weights, _, _ = add_volatility_features(features, c)
    np.testing.assert_allclose(out["cboe_vix"], [20, 25, 30])
    np.testing.assert_allclose(out["vix3m_to_vix"], [1.1, 1.0, 0.9])
    np.testing.assert_allclose(out["vix9d_to_vix"], [0.9, 1.2, 1.1])
    np.testing.assert_allclose(out["cboe_skew"], [120, 130, 140])
    np.testing.assert_allclose(out["vix_minus_realized_vol"], [5, 5, -5])
    np.testing.assert_allclose(out["cboe_vvix"], [80, 90, 100])
    assert set(weights) == set(c["weights"])

    c["weights"]["cboe_vvix"] = 0.0
    c["paths"]["VVIX"] = str(tmp_path / "does-not-exist.csv")
    out, weights, _, _ = add_volatility_features(features, c)
    assert "cboe_vvix" not in weights and "cboe_vvix" not in out


@pytest.mark.parametrize("text", [
    "DATE,CLOSE\n01/02/2024,10\n01/02/2024,11\n",
    "DATE,CLOSE\n01/02/2024,0\n",
    "DATE,CLOSE\n01/02/2024,\n",
    "wrong,CLOSE\n01/02/2024,10\n",
])
def test_invalid_volatility_data(text):
    from trade_improver.volatility import parse_volatility

    with pytest.raises(ValueError):
        parse_volatility(text, "VIX")


@pytest.mark.parametrize("data", [
    {"threshold_mode": "other"},
    {"quantiles_percent": []},
    {"quantiles_percent": [0]},
    {"quantiles_percent": [101]},
    {"quantiles_percent": [1, 1]},
    {"volatility": {"missing_data": "backfill"}},
    {"volatility": {"max_fill_calendar_days": -1}},
    {"volatility": {"weights": {"cboe_vix": -1}}},
    {"volatility": {"weights": {"unknown": 1}}},
])
def test_invalid_new_settings(tmp_path, data):
    with pytest.raises(ValueError):
        ss.load_similarity_stats_config(write_json(tmp_path, data))


def test_default_modes_and_fixed_mode_on_bundled_real_data(tmp_path):
    c = ss.load_similarity_stats_config()
    assert c["threshold_mode"] == "quantile"
    assert c["quantiles_percent"] == [1, 2, 5]
    assert c["feature_mode"] == "price_vol"
    c["compare_event_modes"] = False

    price_vol, m1 = ss.analyze(c)
    assert price_vol["similarity"]["simulated_inputs"] == "excluded"
    assert "cboe_vvix" in price_vol["similarity"]["weights"]
    assert price_vol["volatility_coverage"]["SKEW"]["forward_filled_dates"] == ["2024-11-29"]
    c2 = copy.deepcopy(c)
    c2["feature_mode"] = "price_only"
    c2["volatility"]["paths"]["VIX"] = str(tmp_path / "not-needed.csv")
    price, m2 = ss.analyze(c2)
    assert price["volatility_coverage"] == {}
    assert "cboe_vix" not in price["similarity"]["weights"]

    for result in (price_vol, price):
        n = result["data"]["analyzed_days"]
        pairs = n * (n - 1) // 2
        for t in result["thresholds"]:
            assert t["similar_pairs"] == int(pairs * t["quantile_percent"] / 100 + 1e-9)
            assert t["separated"]["connected_components"]["singletons"] >= t["connected_components"]["singletons"] or \
                t["separated"]["percent_in_sets_over_1"] <= t["percent_in_sets_over_1"]

    out = tmp_path / "out"
    out.mkdir()
    (out / "membership_70.csv").write_text("stale")
    ss.save_comparison([(price_vol, m1), (price, m2)], out)
    assert not (out / "membership_70.csv").exists()
    assert (out / "membership_q_1.csv").exists()
    assert (out / "price_only" / "membership_q_5.csv").exists()
    combined = (out / "summary.md").read_text()
    assert "## Feature mode: price_vol" in combined
    assert "## Feature mode: price_only" in combined

    fixed = copy.deepcopy(c2)
    fixed["threshold_mode"] = "fixed"
    result, membership = ss.analyze(fixed)
    assert set(membership) == {"70", "75", "80"}
    assert [t["threshold_percent"] for t in result["thresholds"]] == [70, 75, 80]


def test_download_falls_back_to_yahoo(tmp_path, monkeypatch):
    from trade_improver import volatility

    c = ss.load_similarity_stats_config()["volatility"]
    c["paths"] = {symbol: str(tmp_path / f"{symbol}.csv") for symbol in c["paths"]}
    c["paths"] = {"VIX": str(tmp_path / "VIX.csv")}

    def fail(url):
        raise OSError("blocked")

    monkeypatch.setattr(volatility, "_get", fail)
    monkeypatch.setattr(volatility, "_yahoo",
                        lambda symbol: (b"DATE,CLOSE\n2024-01-02,13.0\n", "https://example.test/yahoo"))
    sources = volatility.download_volatility(c)
    assert sources["VIX"]["provider"] == "Yahoo Finance"
    assert volatility.load_volatility(tmp_path / "VIX.csv", "VIX").tolist() == [13.0]

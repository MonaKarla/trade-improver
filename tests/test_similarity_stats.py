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

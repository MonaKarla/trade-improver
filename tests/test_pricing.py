"""Tests for Cboe vol-surface interpolation, smile, and option pricer."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.feeder import load_historical_ohlcv  # noqa: E402
from trade_improver.vol_surface import (  # noqa: E402
    SURFACE_COLUMNS,
    TENOR_VIX,
    TENOR_VIX3M,
    TENOR_VIX9D,
    attach_vol_surface,
    interpolate_atm_iv,
)


def test_interpolate_atm_iv_exact_tenors_and_clamping():
    assert interpolate_atm_iv(TENOR_VIX9D, 14.0, 18.0, 21.0) == pytest.approx(0.14)
    assert interpolate_atm_iv(TENOR_VIX, 14.0, 18.0, 21.0) == pytest.approx(0.18)
    assert interpolate_atm_iv(TENOR_VIX3M, 14.0, 18.0, 21.0) == pytest.approx(0.21)
    # Clamping below 9d and above 93d.
    assert interpolate_atm_iv(0.0, 14.0, 18.0, 21.0) == pytest.approx(0.14)
    assert interpolate_atm_iv(5.0, 14.0, 18.0, 21.0) == pytest.approx(0.14)
    assert interpolate_atm_iv(180.0, 14.0, 18.0, 21.0) == pytest.approx(0.21)


def test_interpolate_atm_iv_contango_and_backwardation():
    # Contango: monotone increasing between tenors.
    iv20 = interpolate_atm_iv(20.0, 15.0, 18.0, 21.0)
    assert 0.15 < iv20 < 0.18
    iv60 = interpolate_atm_iv(60.0, 15.0, 18.0, 21.0)
    assert 0.18 < iv60 < 0.21
    # Verify total-variance linearity at midpoint between 9d and 30d (19.5d).
    w9 = 0.15**2 * 9.0
    w30 = 0.18**2 * 30.0
    expected = math.sqrt(0.5 * (w9 + w30) / 19.5)
    assert interpolate_atm_iv(19.5, 15.0, 18.0, 21.0) == pytest.approx(expected)

    # Backwardation: monotone decreasing between tenors.
    iv_back = interpolate_atm_iv(20.0, 32.0, 26.0, 22.0)
    assert 0.26 < iv_back < 0.32
    iv_back2 = interpolate_atm_iv(60.0, 32.0, 26.0, 22.0)
    assert 0.22 < iv_back2 < 0.26


@pytest.mark.parametrize(
    "args",
    [
        (-1.0, 15.0, 18.0, 21.0),
        (20.0, 0.0, 18.0, 21.0),
        (20.0, 15.0, -2.0, 21.0),
        (20.0, 15.0, 18.0, float("nan")),
    ],
)
def test_interpolate_atm_iv_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        interpolate_atm_iv(*args)


def test_attach_vol_surface_on_real_spx_data():
    data = load_historical_ohlcv()
    surf, coverage = attach_vol_surface(data)
    for col in SURFACE_COLUMNS:
        assert col in surf.columns
        assert np.isfinite(surf[col].to_numpy()).all()
        assert (surf[col] > 0).all()
    assert np.allclose(surf["implied_volatility"], surf["cboe_vix"] / 100.0)
    assert coverage["VIX"]["missing_days"] == 0
    assert coverage["SKEW"]["forward_filled_dates"] == ["2024-11-29"]


def test_attach_vol_surface_no_lookahead(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=4)
    ohlcv = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0},
        index=dates,
    )
    paths = {}
    for sym, col in (("VIX", "CLOSE"), ("VIX9D", "CLOSE"), ("VIX3M", "CLOSE"), ("SKEW", "SKEW")):
        p = tmp_path / f"{sym}.csv"
        # Omit the 3rd date (2024-01-04) so it must forward-fill from 2024-01-03, not 2024-01-05.
        vals = [15.0, 16.0, 99.0] if sym != "SKEW" else [125.0, 130.0, 180.0]
        df = pd.DataFrame({"DATE": [dates[0], dates[1], dates[3]], col: vals})
        df["DATE"] = pd.to_datetime(df["DATE"]).dt.strftime("%m/%d/%Y")
        df.to_csv(p, index=False)
        paths[sym] = str(p)
    surf, _ = attach_vol_surface(ohlcv, paths=paths)
    assert surf["cboe_vix"].iloc[2] == pytest.approx(16.0)
    assert surf["cboe_skew"].iloc[2] == pytest.approx(130.0)


def test_skew_to_risk_neutral_skewness():
    from trade_improver.vol_surface import skew_to_risk_neutral_skewness

    assert skew_to_risk_neutral_skewness(100.0) == pytest.approx(0.0)
    assert skew_to_risk_neutral_skewness(135.0) == pytest.approx(-3.5)
    with pytest.raises(ValueError):
        skew_to_risk_neutral_skewness(0.0)


def test_strike_iv_atm_put_skew_and_clamping():
    from trade_improver.vol_surface import strike_iv

    spot = 5000.0
    atm = 0.18
    dte = 30.0
    # ATM strike equals atm_iv regardless of SKEW.
    assert strike_iv(atm, spot, spot, dte, 135.0) == pytest.approx(atm)
    # SKEW = 100 produces a symmetric smile around ATM in log-moneyness.
    put_sym = strike_iv(atm, spot, spot * math.exp(-0.05), dte, 100.0)
    call_sym = strike_iv(atm, spot, spot * math.exp(0.05), dte, 100.0)
    assert put_sym == pytest.approx(call_sym)
    assert put_sym > atm
    # SKEW > 100 lifts OTM put IV above OTM call IV.
    put_135 = strike_iv(atm, spot, spot * math.exp(-0.05), dte, 135.0)
    call_135 = strike_iv(atm, spot, spot * math.exp(0.05), dte, 135.0)
    assert put_135 > atm > call_135
    # Higher SKEW steepens the put skew.
    put_150 = strike_iv(atm, spot, spot * math.exp(-0.05), dte, 150.0)
    assert put_150 > put_135
    # Clamping prevents non-positive or absurd IV on extreme strikes.
    far_call = strike_iv(atm, spot, spot * 2.0, dte, 180.0, min_iv=0.05, max_iv=2.0)
    far_put = strike_iv(atm, spot, spot * 0.5, dte, 180.0, min_iv=0.05, max_iv=2.0)
    assert 0.05 <= far_call <= 2.0
    assert 0.05 <= far_put <= 2.0

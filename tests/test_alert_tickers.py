"""Kiểm thử: cảnh báo gọi tên mã và bảng rủi ro từng mã (``core/alerts.py``).

    pytest tests/test_alert_tickers.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import alerts
from core import upgrade_api as api

TICKERS = ["AAPL", "MSFT", "NVDA", "JNJ", "XOM", "KO"]


@pytest.fixture(scope="module")
def data():
    px = api.synthetic_prices(TICKERS + ["SPY"], "2018-01-01", "2024-12-31")
    rets = api.to_returns(px[TICKERS])
    spy = api.to_returns(px[["SPY"]])["SPY"]
    w = pd.Series([0.10, 0.11, 0.05, 0.29, 0.17, 0.28], index=TICKERS)
    port = pd.Series(rets.to_numpy() @ w.to_numpy(), index=rets.index)
    return rets, spy, w, port


def test_concentration_alert_names_every_ticker_over_limit(data):
    rets, spy, w, port = data
    ctx = alerts.build_context(port, w, rets, spy)
    fired = alerts.run_checks(ctx, alerts.build_default_rules(concentration_limit=0.20))
    conc = [a for a in fired if a.code == "CONCENTRATION"]
    assert len(conc) == 1
    msg = conc[0].message
    assert "JNJ (29.0%)" in msg and "KO (28.0%)" in msg
    assert "XOM" not in msg                       # 17% dưới ngưỡng 20%
    assert msg.index("JNJ") < msg.index("KO")     # mã lớn nhất đứng trước


def test_concentration_single_ticker_wording(data):
    rets, spy, w, port = data
    ctx = alerts.build_context(port, w, rets, spy)
    fired = alerts.run_checks(ctx, alerts.build_default_rules(concentration_limit=0.285))
    msg = next(a.message for a in fired if a.code == "CONCENTRATION")
    assert msg.startswith("Mã JNJ (29.0%) vượt ngưỡng")


def test_concentration_falls_back_without_weights():
    ok, value, detail = alerts._concentration_check({"max_weight": 0.5}, 0.4)
    assert ok and value == 0.5 and detail.startswith("Một mã chiếm 50.0%")


def test_rules_without_detail_still_format(data):
    rets, spy, w, port = data
    ctx = alerts.build_context(port, w, rets, spy)
    fired = alerts.run_checks(ctx, alerts.build_default_rules(vol_limit=0.01))
    vol = next(a for a in fired if a.code == "VOLATILITY")
    assert "vượt ngưỡng 1.0%" in vol.message


def test_asset_risk_table_shape_and_contributions(data):
    rets, spy, w, _ = data
    table, flags = alerts.asset_risk_table(rets, w, spy, concentration_limit=0.20)
    assert set(table["Mã"]) == set(TICKERS)
    assert table.shape == flags.shape
    assert table["Góp vào rủi ro"].sum() == pytest.approx(1.0)
    assert table["Góp vào rủi ro"].is_monotonic_decreasing


def test_asset_risk_table_flags_match_thresholds(data):
    rets, spy, w, _ = data
    table, flags = alerts.asset_risk_table(rets, w, spy, concentration_limit=0.20,
                                           vol_limit=0.30)
    by = table.set_index("Mã")
    fl = flags.set_index(table["Mã"])
    assert fl.loc["JNJ", "Tỷ trọng"] and fl.loc["KO", "Tỷ trọng"]
    assert not fl.loc["XOM", "Tỷ trọng"]
    for tk in TICKERS:
        assert fl.loc[tk, "Biến động 20 phiên"] == (by.loc[tk, "Biến động 20 phiên"] > 0.30)
        assert ("tỷ trọng" in by.loc[tk, "Vượt ngưỡng"]) == fl.loc[tk, "Tỷ trọng"]


def test_asset_risk_table_without_benchmark(data):
    rets, _, w, _ = data
    table, _ = alerts.asset_risk_table(rets, w, None)
    assert table["Beta"].isna().all()
    assert np.isfinite(table["Góp vào rủi ro"]).all()

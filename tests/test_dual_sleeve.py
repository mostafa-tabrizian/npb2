import numpy as np
import pandas as pd
import pytest

from npb2.costs import CostModel
from npb2.dual_backtest import run_dual_suite
from npb2.dual_signal import append_dual_ledger, compute_dual_snapshot, format_dual_telegram


def _synth_pair(
    idx: pd.DatetimeIndex,
    rets: np.ndarray,
    start_px: float,
    qvol: float,
    half_range: float = 0.006,
) -> pd.DataFrame:
    close = start_px * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[start_px], close[:-1]])
    return pd.DataFrame(
        {
            "open": open_px,
            "high": np.maximum(open_px, close) * (1.0 + half_range),
            "low": np.minimum(open_px, close) * (1.0 - half_range),
            "close": close,
            "volume": qvol / close,
            "quote_asset_volume": np.full(len(idx), qvol),
        },
        index=idx,
    )


def test_dual_sleeve_invests_in_gold_while_btc_is_in_bear_cash():
    idx = pd.date_range("2020-09-01", periods=400, freq="D", tz="UTC")
    btc_df = _synth_pair(idx, np.full(400, -0.002), 50_000.0, 1_500_000_000.0, half_range=0.015)
    paxg_df = _synth_pair(idx, np.full(400, +0.0015), 2_000.0, 60_000_000.0, half_range=0.006)

    res, diag = run_dual_suite(
        btc_df=btc_df,
        paxg_df=paxg_df,
        start_date="2021-03-01",
        end_date="2021-09-30",
        cost_model=CostModel.default(),
        initial_capital=10_000.0,
        split_name="dev_gold",
    )

    assert res["BTC_Only_Hyst2"].summary.trade_count == 0
    assert res["BTC_Only_Hyst2"].summary.final_equity == pytest.approx(10_000.0)
    assert res["Dual_BTC_PAXG_Hyst2"].summary.final_equity > 10_500.0
    assert diag["pct_days_paxg_active_while_btc_cash"] > 90.0

    eq = res["Dual_BTC_PAXG_Hyst2"].equity_curve
    assert (eq["cash"] >= -1e-9).all()
    assert eq["exposure"].max() <= 0.42


def test_dual_sleeve_zero_lookahead_invariance():
    rng = np.random.default_rng(19)
    idx = pd.date_range("2020-09-01", periods=420, freq="D", tz="UTC")
    btc_a = _synth_pair(idx, rng.normal(0.001, 0.03, 420), 30_000.0, 1_500_000_000.0, half_range=0.015)
    paxg_a = _synth_pair(idx, rng.normal(0.0006, 0.01, 420), 1_900.0, 60_000_000.0, half_range=0.006)

    btc_b = btc_a.copy()
    paxg_b = paxg_a.copy()
    cutoff = pd.Timestamp("2021-06-15", tz="UTC")
    for df in (btc_b, paxg_b):
        mask = df.index > cutoff
        for col in ("open", "high", "low", "close"):
            df.loc[mask, col] = df.loc[mask, col] * 4.0

    res_a, _ = run_dual_suite(btc_a, paxg_a, "2021-03-01", "2021-09-30")
    res_b, _ = run_dual_suite(btc_b, paxg_b, "2021-03-01", "2021-09-30")

    eq_a = res_a["Dual_BTC_PAXG_Hyst2"].equity_curve.loc[:cutoff, "equity"]
    eq_b = res_b["Dual_BTC_PAXG_Hyst2"].equity_curve.loc[:cutoff, "equity"]
    assert np.allclose(eq_a.to_numpy(), eq_b.to_numpy(), atol=1e-12)


def test_dual_signal_snapshot_telegram_and_dedup_ledger(tmp_path):
    idx = pd.date_range("2025-01-01", periods=250, freq="D", tz="UTC")
    btc_df = _synth_pair(idx, np.full(250, -0.002), 80_000.0, 1_500_000_000.0, half_range=0.015)
    paxg_calm = _synth_pair(idx, np.full(250, +0.0015), 2_800.0, 60_000_000.0, half_range=0.006)

    dual = compute_dual_snapshot(
        btc_df=btc_df,
        paxg_df=paxg_calm,
        total_equity_usdt=100.0,
        current_btc_usdt=0.0,
        current_paxg_usdt=0.0,
    )
    assert dual["btc"]["regime_active"] is False
    assert dual["paxg"]["regime_active"] is True
    assert dual["paxg"]["action"] == "ENTER_PAXG_NEW_REGIME"
    assert dual["paxg"]["delta_usdt"] == pytest.approx(40.0, rel=0.02)
    assert dual["total_target_invested_pct"] <= 0.401

    paxg_vol = _synth_pair(idx, np.full(250, +0.0015), 2_800.0, 60_000_000.0, half_range=0.015)
    dual_vol = compute_dual_snapshot(btc_df=btc_df, paxg_df=paxg_vol, total_equity_usdt=100.0)
    assert 20.0 < dual_vol["paxg"]["delta_usdt"] < 32.0

    msg = format_dual_telegram(dual, toman_rate=291700.0)
    assert "BTCUSDT" in msg and "PAXGUSDT" in msg and "ENTER_PAXG_NEW_REGIME" in msg

    ledger = tmp_path / "dual_ledger.csv"
    assert append_dual_ledger(ledger, dual, toman_rate=291700.0, notes="day1") is True
    assert append_dual_ledger(ledger, dual, toman_rate=291700.0, notes="dup") is False
    assert len(ledger.read_text(encoding="utf-8").strip().splitlines()) == 2
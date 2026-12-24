from __future__ import annotations

import json
import urllib.error
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from npb2.core_strategy import compute_core_indicators, compute_hysteresis_regime
from npb2.costs import CostModel
from npb2.daily_signal import (
    assert_fresh,
    compute_signal_snapshot,
    fetch_closed_binance_daily,
    format_telegram_message,
)
from npb2.dual_backtest import run_dual_suite
from npb2.dual_signal import (
    _normalize_to_toman,
    compute_dual_snapshot,
    format_dual_telegram,
    main as dual_signal_main,
)
from npb2.state import (
    PortfolioState,
    append_csv_checked,
    load_state,
    process_lock,
    record_cashflow,
    record_fill,
    save_state,
)


def _make_df(closes: list[float], start: str = "2025-01-01", half_range: float = 0.01) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="D", tz="UTC")
    c = np.asarray(closes, dtype="float64")
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame(
        {
            "open": o,
            "high": np.maximum(o, c) * (1.0 + half_range),
            "low": np.minimum(o, c) * (1.0 - half_range),
            "close": c,
            "volume": np.full(len(c), 1000.0),
            "quote_asset_volume": np.full(len(c), 100_000_000.0),
        },
        index=idx,
    )


def test_five_day_outage_recovery_forces_immediate_exit():
    """Active -> Day-1 outage drops < 0.98*EMA -> Day-5 recovers into deadband -> MUST EXIT."""
    closes = list(np.linspace(80.0, 110.0, 130))
    df_pre = _make_df(closes, half_range=0.005)
    ind_pre = compute_core_indicators(df_pre)
    ema_pre = float(ind_pre["ema_100"].iloc[-1])
    assert bool(compute_hysteresis_regime(ind_pre).iloc[-1]) is True

    day1_crash = ema_pre * 0.90
    closes_outage = closes + [day1_crash, ema_pre * 0.99,
                              ema_pre * 1.00, ema_pre * 1.005, ema_pre * 1.01]
    df_day5 = _make_df(closes_outage, half_range=0.005)

    snap = compute_signal_snapshot(
        df=df_day5,
        total_equity_usdt=159.0,
        current_btc_notional_usdt=60.0,
        eval_date_utc=pd.Timestamp("2025-06-01", tz="UTC"),
    )
    assert snap["regime_active"] is False
    assert snap["action"] == "REGIME_OFF_EXIT_ALL_BTC"
    assert snap["delta_usdt"] == pytest.approx(-60.0)


def test_missed_monday_catchup_fires_on_tuesday_and_stops_after_ack():
    df = _make_df(list(np.linspace(80.0, 120.0, 160)), half_range=0.008)

    tue = pd.Timestamp("2026-12-22", tz="UTC")  # ISO 2026-W52
    snap_tue = compute_signal_snapshot(
        df=df,
        total_equity_usdt=1000.0,
        current_btc_notional_usdt=200.0,
        eval_date_utc=tue,
        last_rebalance_week="2026-W51",
    )
    assert snap_tue["missed_monday_catchup"] is True
    assert snap_tue["action"] == "MONDAY_BUY_ADD"
    assert snap_tue["delta_usdt"] > 100.0

    wed = pd.Timestamp("2026-12-23", tz="UTC")
    snap_wed = compute_signal_snapshot(
        df=df,
        total_equity_usdt=1000.0,
        current_btc_notional_usdt=200.0,
        eval_date_utc=wed,
        last_rebalance_week="2026-W52",
    )
    assert snap_wed["missed_monday_catchup"] is False
    assert snap_wed["action"] == "HOLD_BTC_POSITION"
    assert snap_wed["delta_usdt"] == 0.0


def test_dust_handling_on_regime_on_and_regime_off():
    bear_df = _make_df(list(np.linspace(120.0, 70.0, 150)), half_range=0.01)
    snap_off = compute_signal_snapshot(
        df=bear_df, total_equity_usdt=159.0, current_btc_notional_usdt=0.80
    )
    assert snap_off["action"] == "HOLD_CASH"
    assert snap_off["delta_usdt"] == 0.0

    bull_df = _make_df(list(np.linspace(70.0, 120.0, 150)), half_range=0.01)
    snap_on = compute_signal_snapshot(
        df=bull_df,
        total_equity_usdt=159.0,
        current_btc_notional_usdt=1.50,
        eval_date_utc=pd.Timestamp("2026-12-22", tz="UTC"),
    )
    assert snap_on["action"] == "ENTER_BTC_NEW_REGIME"
    assert snap_on["delta_usdt"] > 20.0


def test_dual_cash_cap_updates_weight_and_uses_safe_headroom():
    btc_df = _make_df(list(np.linspace(70.0, 120.0, 160)), half_range=0.01)
    paxg_df = _make_df(
        list(np.linspace(2000.0, 2600.0, 160)), half_range=0.005)
    dual = compute_dual_snapshot(
        btc_df=btc_df,
        paxg_df=paxg_df,
        total_equity_usdt=159.0,
        current_btc_usdt=130.0,
        current_paxg_usdt=0.0,
        eval_date_utc=pd.Timestamp("2026-12-22", tz="UTC"),
    )
    g = dual["paxg"]
    assert g["delta_usdt"] == pytest.approx(28.79, abs=0.02)
    assert g["target_btc_notional_usdt"] == pytest.approx(28.79, abs=0.02)
    assert g["target_btc_weight"] == pytest.approx(
        round(28.79 / 159.0, 4), abs=1e-4)
    assert "cash limit" in g["skip_reason"]
    assert dual["total_target_invested_pct"] <= 1.0


def test_telegram_html_escaping_for_both_sleeves():
    btc_df = _make_df(list(np.linspace(70.0, 120.0, 160)), half_range=0.01)
    paxg_df = _make_df(
        list(np.linspace(2000.0, 2600.0, 160)), half_range=0.005)
    dual = compute_dual_snapshot(
        btc_df=btc_df, paxg_df=paxg_df, total_equity_usdt=159.0, current_btc_usdt=0.0, current_paxg_usdt=0.0
    )
    dual["btc"]["skip_reason"] = ""
    dual["paxg"]["skip_reason"] = "delta $3.20 < min $10.00"
    msg = format_dual_telegram(dual, toman_rate=293500.0)
    assert "PAXG: delta $3.20 &lt; min $10.00" in msg
    assert "delta $3.20 < min" not in msg
    assert "293,500" in msg

    single_msg = format_telegram_message(dual["paxg"], toman_rate=293500.0)
    assert "delta $3.20 &lt; min $10.00" in single_msg


def test_state_atomic_cashflows_fills_and_pnl_separation(tmp_path):
    st_path = tmp_path / "portfolio_state.json"
    cf_path = tmp_path / "cashflows.csv"
    fl_path = tmp_path / "fills.csv"

    save_state(st_path, PortfolioState(
        cash_usdt=159.24, net_deposited_usdt=159.24))
    record_cashflow(st_path, cf_path, "DEPOSIT", 51.45,
                    amount_toman=15_000_000, notes="month1")
    st = load_state(st_path)
    assert st.cash_usdt == pytest.approx(210.69)
    assert st.net_deposited_usdt == pytest.approx(210.69)

    record_fill(
        st_path, fl_path, "BTCUSDT", "BUY", quantity=0.001, fill_price=70_000.0,
        fee_usdt=0.10, signal_price=69_900.0, notes="entry"
    )
    st = load_state(st_path)
    assert st.btc_qty == pytest.approx(0.001)
    assert st.cash_usdt == pytest.approx(140.59)
    assert st.last_rebalance_week is not None

    mtm = st.mark_to_market(btc_price=80_000.0, paxg_price=3_600.0)
    assert mtm["total_equity_usdt"] == pytest.approx(220.59)
    assert mtm["strategy_pnl_usdt"] == pytest.approx(9.90)


def test_csv_schema_mismatch_and_process_lock(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        append_csv_checked(bad_csv, ["col_a", "col_c"], {
                           "col_a": 1, "col_c": 3})

    lock = tmp_path / ".run.lock"
    with process_lock(lock):
        with pytest.raises(RuntimeError):
            with process_lock(lock):
                pass
    assert not lock.exists()


def test_binance_retry_backoff_and_stale_guard():
    now = pd.Timestamp.now(tz="UTC").normalize()
    dates = pd.date_range(now - pd.Timedelta(days=130),
                          periods=130, freq="D", tz="UTC")
    klines = [
        [int(ts.timestamp() * 1000), "100", "102", "99", "101", "10",
         int((ts + pd.Timedelta(hours=23, minutes=59)).timestamp() * 1000), "1000"]
        for ts in dates
    ]

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return json.dumps(klines).encode("utf-8")

    calls = {"n": 0}

    class _FakeOpener:
        def open(self, req, timeout=20):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("transient")
            return _FakeResp()

    with patch("npb2.daily_signal._build_opener", return_value=_FakeOpener()):
        with patch("npb2.daily_signal.time.sleep", return_value=None):
            df = fetch_closed_binance_daily(
                "BTCUSDT", max_retries=3, backoff_sec=0.01)
    assert calls["n"] == 3
    assert len(df) == 130
    assert_fresh(df, "BTCUSDT", now_utc=now)

    with pytest.raises(RuntimeError):
        assert_fresh(df, "BTCUSDT", now_utc=now + pd.Timedelta(days=2))


def test_toman_normalizer_and_fail_loud_telegram_alert(tmp_path):
    assert _normalize_to_toman(2_937_830.0) == pytest.approx(293_783.0)
    assert _normalize_to_toman(293_900.0) == pytest.approx(293_900.0)

    with patch("npb2.dual_signal.send_telegram_error") as mock_err:
        with pytest.raises(SystemExit) as exc:
            dual_signal_main([
                "--state", str(tmp_path / "missing_state.json"),
                "--telegram",
                "--no-lock",
            ])
        assert exc.value.code == 1
        assert mock_err.call_count == 1


def test_live_runner_reproduces_backtest_orders_3_seeds():
    def _mk(seed, drift, vol, px, n=600):
        r = np.random.default_rng(seed).normal(drift, vol, n)
        c = px * np.cumprod(1 + r)
        o = np.r_[px, c[:-1]]
        idx = pd.date_range("2020-09-01", periods=n, freq="D", tz="UTC")
        return pd.DataFrame(
            {"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
             "close": c, "volume": 1.0, "quote_asset_volume": 1e9}, index=idx)

    for seed in (1, 2, 3):
        data = {"BTCUSDT": _mk(seed, 0.001, 0.035, 30000.0),
                "PAXGUSDT": _mk(seed + 50, 0.0005, 0.009, 1800.0)}
        free = (0.0, 0.0, 0.0)
        res, _ = run_dual_suite(*data.values(), "2021-03-01", "2022-04-01",
                                cost_model=CostModel(set(), free, 0, free, 0, free, free))
        bt = res["Dual_BTC_PAXG_Hyst2"]
        cash, qty, bad = 10_000.0, dict.fromkeys(data, 0.0), []
        for ts in bt.equity_curve.index:
            i = data["BTCUSDT"].index.get_loc(ts)
            val = {s: qty[s] * df["open"].iloc[i] for s, df in data.items()}
            live = compute_dual_snapshot(
                data["BTCUSDT"].iloc[:i], data["PAXGUSDT"].iloc[:i],
                total_equity_usdt=cash + sum(val.values()),
                current_btc_usdt=val["BTCUSDT"], current_paxg_usdt=val["PAXGUSDT"],
                eval_date_utc=ts)
            want = {s: 0.0 for s in data}
            today = bt.trades[bt.trades.timestamp == ts]
            for t in today.itertuples():
                sign = 1 if t.side == "BUY" else -1
                want[t.symbol] += sign * t.notional
                qty[t.symbol] += sign * t.quantity
                cash -= sign * t.notional
            for s, key in (("BTCUSDT", "btc"), ("PAXGUSDT", "paxg")):
                got = live[key]["delta_usdt"]
                if abs(got - want[s]) > max(0.5, 0.005 * abs(want[s])):
                    bad.append((str(ts.date()), s, round(want[s], 2), got))
        assert not bad, (seed, len(bad), bad[:5])

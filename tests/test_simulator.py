import numpy as np
import pandas as pd
import pytest

from npb2.cli_backtest import main as backtest_main
from npb2.costs import CostModel
from npb2.simulator import compute_hysteresis_regime, run_benchmark_suite


def _make_synthetic_universe(n_days: int = 500, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-06-01", periods=n_days, freq="D", tz="UTC")

    def _series(drift: float, vol: float, qvol: float) -> pd.DataFrame:
        r_up = rng.normal(drift, vol, size=320)
        r_dn = rng.normal(-drift * 1.3, vol * 1.2, size=n_days - 320)
        rets = np.concatenate([r_up, r_dn])
        close = 100.0 * np.cumprod(1.0 + rets)
        open_px = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_px, close) * 1.02
        low = np.minimum(open_px, close) * 0.98
        return pd.DataFrame(
            {
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "volume": qvol / close,
                "quote_asset_volume": np.full(n_days, qvol),
            },
            index=idx,
        )

    return {
        "BTCUSDT": _series(0.0035, 0.025, 1_500_000_000.0),
        "ETHUSDT": _series(0.0040, 0.032, 800_000_000.0),
        "SOLUSDT": _series(0.0055, 0.045, 250_000_000.0),
        "LINKUSDT": _series(0.0045, 0.040, 60_000_000.0),
        "ILLIQUSDT": _series(0.0080, 0.050, 5_000_000.0),
    }


def test_hysteresis_state_machine_eliminates_deadband_whipsaw():
    idx = pd.date_range("2026-01-01", periods=5, freq="D", tz="UTC")
    btc_dec = pd.DataFrame(
        {"close": [99.0, 101.0, 103.0, 99.0, 97.0], "ema_100": [100.0] * 5},
        index=idx,
    )
    states = compute_hysteresis_regime(btc_dec, band=0.02)
    assert states.tolist() == [False, False, True, True, False]


def test_full_suite_runs_cleanly_and_never_trades_illiquid_asset():
    uni = _make_synthetic_universe()
    res = run_benchmark_suite(
        symbol_ohlcv=uni,
        start_date="2019-01-01",
        end_date="2019-10-01",
        cost_model=CostModel.default(),
        initial_capital=10_000.0,
        split_name="dev",
    )
    expected_keys = {
        "USDT_100",
        "BTC_BuyHold",
        "BTC_Trend_100",
        "BTC_Trend_RiskMatched",
        "BTC_Trend_RiskMatched_Hyst2",
        "BTC_Trend_VolTarget_12",
        "M1_90d_TSM",
        "NPB2a_Core",
    }
    assert set(res.keys()) == expected_keys
    assert res["USDT_100"].summary.final_equity == pytest.approx(10_000.0)
    assert res["USDT_100"].summary.max_drawdown == pytest.approx(0.0)

    for strat in ("M1_90d_TSM", "NPB2a_Core"):
        tdf = res[strat].trades
        assert not tdf.empty
        assert "ILLIQUSDT" not in set(tdf["symbol"])
        eq = res[strat].equity_curve
        assert (eq["cash"] >= -1e-9).all()
        assert np.allclose(eq["equity"], eq["cash"] + eq["invested"], atol=1e-7)
        assert eq["exposure"].max() <= 0.85


def test_simulator_zero_lookahead_invariance():
    uni_a = _make_synthetic_universe(n_days=460, seed=11)
    uni_b = {k: v.copy() for k, v in uni_a.items()}

    cutoff = pd.Timestamp("2019-06-15", tz="UTC")
    for sym, df in uni_b.items():
        mask = df.index > cutoff
        for col in ("open", "high", "low", "close"):
            df.loc[mask, col] = df.loc[mask, col] * 5.0

    res_a = run_benchmark_suite(uni_a, "2019-01-01", "2019-08-31")
    res_b = run_benchmark_suite(uni_b, "2019-01-01", "2019-08-31")

    for strat in (
        "BTC_Trend_100",
        "BTC_Trend_RiskMatched",
        "BTC_Trend_RiskMatched_Hyst2",
        "BTC_Trend_VolTarget_12",
        "M1_90d_TSM",
        "NPB2a_Core",
    ):
        eq_a = res_a[strat].equity_curve.loc[:cutoff, "equity"]
        eq_b = res_b[strat].equity_curve.loc[:cutoff, "equity"]
        assert np.allclose(eq_a.to_numpy(), eq_b.to_numpy(), atol=1e-12), (
            f"Lookahead leaked in {strat}"
        )


def test_lockbox_cli_guard_blocks_without_explicit_flag():
    with pytest.raises(SystemExit) as exc:
        backtest_main(["--split", "lockbox"])
    assert exc.value.code == 2
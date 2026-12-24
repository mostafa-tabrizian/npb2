import numpy as np
import pandas as pd
import pytest

from npb2.costs import CostModel
from npb2.dual_backtest import run_dual_suite
from npb2.dual_signal import compute_dual_snapshot


def _mk(seed, drift, vol, px, n=600):
    r = np.random.default_rng(seed).normal(drift, vol, n)
    c = px * np.cumprod(1 + r)
    o = np.r_[px, c[:-1]]
    idx = pd.date_range("2020-09-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame(
        {"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
         "close": c, "volume": 1.0, "quote_asset_volume": 1e9}, index=idx)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_live_runner_reproduces_backtest_orders(seed):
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
    assert not bad, (len(bad), bad[:5])

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BINANCE_KLINES_URL = (
    "https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1d&limit={limit}"
)
LEDGER_COLUMNS = [
    "run_utc",
    "last_closed_candle_utc",
    "close_usdt",
    "ema100_usdt",
    "upper_band_usdt",
    "lower_band_usdt",
    "atr14_usdt",
    "regime_active",
    "target_btc_weight",
    "action",
    "total_equity_usdt",
    "target_btc_notional_usdt",
    "current_btc_notional_usdt",
    "delta_usdt",
    "open_market_usdt_toman",
    "total_equity_toman",
    "notes",
]


def fetch_closed_binance_daily(symbol: str = "BTCUSDT", limit: int = 1000) -> pd.DataFrame:
    """Fetch closed daily UTC candles from Binance public API (drops current open candle)."""
    url = BINANCE_KLINES_URL.format(symbol=symbol.upper(), limit=limit)
    req = urllib.request.Request(url, headers={"User-Agent": "npb2-daily-signal/0.3"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    rows = []
    for item in raw:
        open_ms = int(item[0])
        close_ms = int(item[6])
        if close_ms >= now_ms:
            continue  # Strictly ignore today's unfinished candle
        rows.append({
            "open_utc": pd.to_datetime(open_ms, unit="ms", utc=True),
            "open": float(item[1]),
            "high": float(item[2]),
            "low": float(item[3]),
            "close": float(item[4]),
            "volume": float(item[5]),
            "quote_asset_volume": float(item[7]),
        })
    if len(rows) < 120:
        raise ValueError(f"Expected >= 120 closed daily candles, got {len(rows)}")
    return pd.DataFrame(rows).sort_values("open_utc").set_index("open_utc")


def load_local_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["open_utc"] = pd.to_datetime(df["open_utc"], utc=True)
    return df.sort_values("open_utc").set_index("open_utc")


def compute_signal_snapshot(
    df: pd.DataFrame,
    hysteresis_band: float = 0.02,
    total_risk_budget: float = 0.02,
    stop_atr_mult: float = 2.5,
    max_weight: float = 0.60,
    rebalance_band_pct: float = 0.01,
    total_equity_usdt: float = 10_000.0,
    current_btc_notional_usdt: float = 0.0,
    eval_date_utc: pd.Timestamp | None = None,
) -> dict:
    """Evaluate frozen Path 2 winner: BTC_Trend_RiskMatched_Hyst2 (+/- 2% EMA100)."""
    close = df["close"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    ema_100 = close.ewm(span=100, adjust=False, min_periods=100).mean()

    # Walk full history causally so hysteresis state matches backtester bit-for-bit
    upper_mult = 1.0 + hysteresis_band
    lower_mult = 1.0 - hysteresis_band
    active = False
    prev_active = False
    for c_val, e_val in zip(close, ema_100):
        prev_active = active
        if not (np.isfinite(c_val) and np.isfinite(e_val)):
            active = False
        elif not active and float(c_val) > float(e_val) * upper_mult:
            active = True
        elif active and float(c_val) < float(e_val) * lower_mult:
            active = False

    last_ts = df.index[-1]
    c_last = float(close.iloc[-1])
    e_last = float(ema_100.iloc[-1])
    atr_last = float(atr_14.iloc[-1])
    upper_band = e_last * upper_mult
    lower_band = e_last * lower_mult

    today_utc = eval_date_utc or pd.Timestamp(datetime.now(timezone.utc).date(), tz="UTC")
    is_monday = today_utc.weekday() == 0

    stop_pct = (stop_atr_mult * atr_last) / c_last
    raw_weight = total_risk_budget / stop_pct if stop_pct > 0 else 0.0
    target_weight = min(max(raw_weight, 0.0), max_weight) if active else 0.0

    current_weight = (
        current_btc_notional_usdt / total_equity_usdt if total_equity_usdt > 0 else 0.0
    )
    target_notional = target_weight * total_equity_usdt
    delta_usdt = target_notional - current_btc_notional_usdt

    if not active:
        action = "REGIME_OFF_EXIT_ALL_BTC" if current_btc_notional_usdt > 1.0 else "HOLD_CASH"
    else:
        if current_btc_notional_usdt <= 1.0:
            action = "ENTER_BTC_NEW_REGIME"
        elif is_monday and abs(target_weight - current_weight) >= rebalance_band_pct:
            action = "MONDAY_BUY_ADD" if delta_usdt > 0 else "MONDAY_SELL_TRIM"
        else:
            action = "HOLD_BTC_POSITION"
            target_notional = current_btc_notional_usdt
            delta_usdt = 0.0

    return {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_closed_candle_utc": last_ts.strftime("%Y-%m-%d"),
        "eval_date_utc": today_utc.strftime("%Y-%m-%d"),
        "is_monday": is_monday,
        "close_usdt": round(c_last, 2),
        "ema100_usdt": round(e_last, 2),
        "upper_band_usdt": round(upper_band, 2),
        "lower_band_usdt": round(lower_band, 2),
        "atr14_usdt": round(atr_last, 2),
        "atr_pct": round((atr_last / c_last) * 100.0, 2),
        "regime_active": active,
        "regime_flipped_today": active != prev_active,
        "target_btc_weight": round(target_weight, 4),
        "current_btc_weight": round(current_weight, 4),
        "action": action,
        "total_equity_usdt": round(total_equity_usdt, 2),
        "target_btc_notional_usdt": round(target_notional, 2),
        "current_btc_notional_usdt": round(current_btc_notional_usdt, 2),
        "delta_usdt": round(delta_usdt, 2),
    }


def append_dry_run_ledger(
    ledger_path: Path,
    snap: dict,
    toman_rate: float | None,
    notes: str = "",
) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
    eq_toman = round(snap["total_equity_usdt"] * toman_rate, 0) if toman_rate else ""
    row = {
        "run_utc": snap["run_utc"],
        "last_closed_candle_utc": snap["last_closed_candle_utc"],
        "close_usdt": snap["close_usdt"],
        "ema100_usdt": snap["ema100_usdt"],
        "upper_band_usdt": snap["upper_band_usdt"],
        "lower_band_usdt": snap["lower_band_usdt"],
        "atr14_usdt": snap["atr14_usdt"],
        "regime_active": int(snap["regime_active"]),
        "target_btc_weight": snap["target_btc_weight"],
        "action": snap["action"],
        "total_equity_usdt": snap["total_equity_usdt"],
        "target_btc_notional_usdt": snap["target_btc_notional_usdt"],
        "current_btc_notional_usdt": snap["current_btc_notional_usdt"],
        "delta_usdt": snap["delta_usdt"],
        "open_market_usdt_toman": toman_rate if toman_rate is not None else "",
        "total_equity_toman": eq_toman,
        "notes": notes,
    }
    with ledger_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LEDGER_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Read-only daily signal check for BTC_Trend_RiskMatched_Hyst2 (+/- 2% EMA100)."
    )
    parser.add_argument("--equity", type=float, required=True, help="Total portfolio equity in USDT.")
    parser.add_argument(
        "--btc-value",
        type=float,
        default=0.0,
        help="Current BTC position market value in USDT (default: 0.0).",
    )
    parser.add_argument(
        "--risk-budget",
        type=float,
        default=0.02,
        help="Total ATR risk budget (0.02 = baseline ~4-9%% MaxDD; 0.04 = 2x ~8-18%% MaxDD).",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=0.60,
        help="Hard cap on BTC portfolio weight (default: 0.60).",
    )
    parser.add_argument(
        "--toman-rate",
        type=float,
        default=None,
        help="Optional current open-market USDT/Toman rate for dual-currency ledger tracking.",
    )
    parser.add_argument(
        "--local-csv",
        type=Path,
        default=None,
        help="Optional local BTCUSDT.csv instead of fetching live Binance public klines.",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("data/dry_run_ledger.csv"),
        help="Path to append daily dry-run signal log.",
    )
    parser.add_argument("--no-log", action="store_true", help="Do not append to dry_run_ledger.csv.")
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args(argv)

    df = load_local_csv(args.local_csv) if args.local_csv else fetch_closed_binance_daily("BTCUSDT")
    snap = compute_signal_snapshot(
        df=df,
        hysteresis_band=0.02,
        total_risk_budget=args.risk_budget,
        stop_atr_mult=2.5,
        max_weight=args.max_weight,
        total_equity_usdt=args.equity,
        current_btc_notional_usdt=args.btc_value,
    )

    if not args.no_log:
        append_dry_run_ledger(args.ledger, snap, args.toman_rate, args.notes)

    state_str = "ACTIVE (RISK-ON)" if snap["regime_active"] else "CASH (RISK-OFF)"
    print("=" * 62)
    print(f" NPB-2 v2 DAILY SIGNAL CARD  |  Closed Candle: {snap['last_closed_candle_utc']}")
    print("=" * 62)
    print(f" BTC Close      : ${snap['close_usdt']:,.2f}")
    print(f" EMA(100)       : ${snap['ema100_usdt']:,.2f}")
    print(f" +2% Entry Band : ${snap['upper_band_usdt']:,.2f}")
    print(f" -2% Exit Band  : ${snap['lower_band_usdt']:,.2f}")
    print(f" ATR(14)        : ${snap['atr14_usdt']:,.2f} ({snap['atr_pct']:.2f}%)")
    print("-" * 62)
    print(f" Regime State   : {state_str}")
    print(f" Action Today   : >>> {snap['action']} <<<")
    print(
        f" Target Weight  : {snap['target_btc_weight'] * 100:.2f}% "
        f"(${snap['target_btc_notional_usdt']:,.2f} of ${snap['total_equity_usdt']:,.2f})"
    )
    print(
        f" Current BTC    : {snap['current_btc_weight'] * 100:.2f}% "
        f"(${snap['current_btc_notional_usdt']:,.2f})"
    )
    print(f" Order Delta    : ${snap['delta_usdt']:+,.2f} USDT")
    if args.toman_rate:
        print(
            f" Equity (Toman) : {snap['total_equity_usdt'] * args.toman_rate:,.0f} Toman "
            f"(@ {args.toman_rate:,.0f} T/USDT)"
        )
    print("=" * 62)
    if not args.no_log:
        print(f"Logged to {args.ledger}")


if __name__ == "__main__":
    main()
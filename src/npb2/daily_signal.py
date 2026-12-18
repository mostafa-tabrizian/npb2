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
RISK_PROFILES: dict[str, tuple[float, float]] = {
    "defensive": (0.02, 0.60),   # ~10% MaxDD, ~11.5% hist CAGR
    "balanced": (0.04, 0.60),    # ~18% MaxDD, ~22.7% hist CAGR (recommended)
    "aggressive": (0.06, 0.80),  # ~27% MaxDD, ~33.0% hist CAGR
}
LEDGER_COLUMNS = [
    "run_utc",
    "last_closed_candle_utc",
    "profile",
    "risk_budget",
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
    req = urllib.request.Request(url, headers={"User-Agent": "npb2-daily-signal/0.4"})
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
    profile_name: str = "balanced",
    hysteresis_band: float = 0.02,
    total_risk_budget: float = 0.04,
    stop_atr_mult: float = 2.5,
    max_weight: float = 0.60,
    rebalance_band_pct: float = 0.01,
    min_order_usd: float = 10.0,
    total_equity_usdt: float = 100.0,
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
    skip_reason = ""

    if not active:
        # Full exit always executes regardless of min_order_usd
        action = "REGIME_OFF_EXIT_ALL_BTC" if current_btc_notional_usdt > 1.0 else "HOLD_CASH"
    else:
        if current_btc_notional_usdt <= 1.0:
            if target_notional >= min_order_usd:
                action = "ENTER_BTC_NEW_REGIME"
            else:
                action = "HOLD_CASH_BELOW_MIN_ORDER"
                skip_reason = f"target ${target_notional:.2f} < min ${min_order_usd:.2f}"
                delta_usdt = 0.0
        elif is_monday and abs(target_weight - current_weight) >= rebalance_band_pct:
            if abs(delta_usdt) >= min_order_usd:
                action = "MONDAY_BUY_ADD" if delta_usdt > 0 else "MONDAY_SELL_TRIM"
            else:
                action = "HOLD_BTC_BELOW_MIN_ORDER"
                skip_reason = f"delta ${abs(delta_usdt):.2f} < min ${min_order_usd:.2f}"
                target_notional = current_btc_notional_usdt
                delta_usdt = 0.0
        else:
            action = "HOLD_BTC_POSITION"
            target_notional = current_btc_notional_usdt
            delta_usdt = 0.0

    return {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_closed_candle_utc": last_ts.strftime("%Y-%m-%d"),
        "eval_date_utc": today_utc.strftime("%Y-%m-%d"),
        "profile": profile_name,
        "risk_budget": round(total_risk_budget, 4),
        "max_weight": round(max_weight, 4),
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
        "skip_reason": skip_reason,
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
    force: bool = False,
) -> bool:
    """Append snapshot to CSV; returns False and skips if candle date is already logged."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not ledger_path.exists() or ledger_path.stat().st_size == 0

    if not needs_header and not force:
        with ledger_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            for existing in reader:
                if existing.get("last_closed_candle_utc") == snap["last_closed_candle_utc"]:
                    return False

    combined_notes = "; ".join(x for x in (notes.strip(), snap.get("skip_reason", "")) if x)
    eq_toman = round(snap["total_equity_usdt"] * toman_rate, 0) if toman_rate else ""
    row = {
        "run_utc": snap["run_utc"],
        "last_closed_candle_utc": snap["last_closed_candle_utc"],
        "profile": snap["profile"],
        "risk_budget": snap["risk_budget"],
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
        "notes": combined_notes,
    }
    with ledger_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LEDGER_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    return True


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
        "--profile",
        choices=list(RISK_PROFILES.keys()),
        default="balanced",
        help="Spot risk preset: defensive (0.02/60%%), balanced (0.04/60%%), aggressive (0.06/80%%).",
    )
    parser.add_argument(
        "--risk-budget",
        type=float,
        default=None,
        help="Optional manual override for total ATR risk budget.",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        help="Optional manual override for max BTC spot weight cap.",
    )
    parser.add_argument(
        "--min-order-usd",
        type=float,
        default=10.0,
        help="Skip Monday trims/adds smaller than this USD amount (default: 10.0).",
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
        default=Path("data/dry_run_ledger_v2.csv"),
        help="Path to append daily dry-run signal log.",
    )
    parser.add_argument("--force", action="store_true", help="Log even if candle date already exists.")
    parser.add_argument("--no-log", action="store_true", help="Do not append to ledger CSV.")
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args(argv)

    preset_rb, preset_cap = RISK_PROFILES[args.profile]
    risk_budget = args.risk_budget if args.risk_budget is not None else preset_rb
    max_weight = args.max_weight if args.max_weight is not None else preset_cap

    df = load_local_csv(args.local_csv) if args.local_csv else fetch_closed_binance_daily("BTCUSDT")
    snap = compute_signal_snapshot(
        df=df,
        profile_name=args.profile,
        hysteresis_band=0.02,
        total_risk_budget=risk_budget,
        stop_atr_mult=2.5,
        max_weight=max_weight,
        min_order_usd=args.min_order_usd,
        total_equity_usdt=args.equity,
        current_btc_notional_usdt=args.btc_value,
    )

    logged = False
    if not args.no_log:
        logged = append_dry_run_ledger(
            args.ledger, snap, args.toman_rate, args.notes, force=args.force
        )

    state_str = "ACTIVE (RISK-ON)" if snap["regime_active"] else "CASH (RISK-OFF)"
    print("=" * 64)
    print(
        f" NPB-2 v2 [{snap['profile'].upper()} | RB={snap['risk_budget']:.2f} | Cap={snap['max_weight']*100:.0f}%] "
        f"| Candle: {snap['last_closed_candle_utc']}"
    )
    print("=" * 64)
    print(f" BTC Close      : ${snap['close_usdt']:,.2f}")
    print(f" EMA(100)       : ${snap['ema100_usdt']:,.2f}")
    print(f" +2% Entry Band : ${snap['upper_band_usdt']:,.2f}")
    print(f" -2% Exit Band  : ${snap['lower_band_usdt']:,.2f}")
    print(f" ATR(14)        : ${snap['atr14_usdt']:,.2f} ({snap['atr_pct']:.2f}%)")
    print("-" * 64)
    print(f" Regime State   : {state_str}")
    print(f" Action Today   : >>> {snap['action']} <<<")
    if snap["skip_reason"]:
        print(f" Order Guard    : {snap['skip_reason']}")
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
    print("=" * 64)
    if not args.no_log:
        if logged:
            print(f"Logged to {args.ledger}")
        else:
            print(f"Skipped duplicate log: {snap['last_closed_candle_utc']} already in {args.ledger}")


if __name__ == "__main__":
    main()
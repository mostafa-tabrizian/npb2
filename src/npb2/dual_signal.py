from __future__ import annotations
import html
import urllib.request
import statistics
import json

import argparse
import csv
import os
import sys
from pathlib import Path

from npb2.daily_signal import (
    _load_dotenv,
    assert_fresh,
    compute_signal_snapshot,
    fetch_closed_binance_daily,
    load_local_csv,
    send_telegram_notification,
)

# Balanced default: BTC 60% max + PAXG 40% max = 100% spot ceiling (0x leverage)
DUAL_PROFILES: dict[str, dict[str, float]] = {
    "defensive": {
        "btc_rb": 0.02, "btc_cap": 0.60,
        "paxg_rb": 0.015, "paxg_cap": 0.40,
    },
    "balanced": {
        "btc_rb": 0.04, "btc_cap": 0.60,
        "paxg_rb": 0.02, "paxg_cap": 0.40,
    },
    "aggressive": {
        "btc_rb": 0.06, "btc_cap": 0.60,
        "paxg_rb": 0.03, "paxg_cap": 0.40,
    },
}

DUAL_LEDGER_COLUMNS = [
    "run_utc",
    "candle_utc",
    "profile",
    "total_equity_usdt",
    "btc_close",
    "btc_ema100",
    "btc_regime_active",
    "btc_target_weight",
    "btc_action",
    "btc_delta_usdt",
    "paxg_close",
    "paxg_ema100",
    "paxg_regime_active",
    "paxg_target_weight",
    "paxg_action",
    "paxg_delta_usdt",
    "total_target_invested_pct",
    "target_cash_usdt",
    "open_market_usdt_toman",
    "total_equity_toman",
    "notes",
]


WALLEX_MARKETS_URL = "https://api.wallex.ir/v1/markets"
NOBITEX_USDT_OB_URL = "https://apiv2.nobitex.ir/v3/orderbook/USDTIRT"


def _normalize_to_toman(raw_price: float) -> float:
    """Convert Rial (IRR, ~2,935,000) to Toman (~293,500) automatically."""
    if raw_price <= 0:
        raise ValueError("Non-positive USDT/IRT price")
    return raw_price / 10.0 if raw_price > 1_000_000.0 else raw_price


def fetch_usdt_toman_rate(timeout: int = 8) -> float | None:
    """Read-only public fetch of live USDT/Toman median (Wallex + Nobitex).

    Uses a direct connection (no VPN proxy) and never raises on network failure
    so Toman lookup issues cannot block daily BTC/PAXG signals.
    """
    rates: list[float] = []
    # Bypass system/VPN proxy for domestic public endpoints
    direct_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))

    # Source 1: Wallex public markets (USDTTMN in Toman)
    try:
        req = urllib.request.Request(
            WALLEX_MARKETS_URL, headers={"User-Agent": "npb2-dual-signal/0.6"}
        )
        with direct_opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        val = float(data["result"]["symbols"]["USDTTMN"]["stats"]["lastPrice"])
        rates.append(_normalize_to_toman(val))
    except Exception:
        pass

    # Source 2: Nobitex public orderbook (USDTIRT in Rial -> divided by 10)
    try:
        req = urllib.request.Request(
            NOBITEX_USDT_OB_URL, headers={"User-Agent": "npb2-dual-signal/0.6"}
        )
        with direct_opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("lastTradePrice"):
            val = float(data["lastTradePrice"])
        else:
            val = (float(data["bids"][0][0]) + float(data["asks"][0][0])) / 2.0
        rates.append(_normalize_to_toman(val))
    except Exception:
        pass

    return round(statistics.median(rates), 0) if rates else None


def _rename_action(action: str, ticker: str) -> str:
    return action.replace("BTC", ticker.upper())


def compute_dual_snapshot(
    btc_df,
    paxg_df,
    profile_name: str = "balanced",
    btc_risk_budget: float = 0.04,
    btc_max_weight: float = 0.60,
    paxg_risk_budget: float = 0.02,
    paxg_max_weight: float = 0.40,
    min_order_usd: float = 10.0,
    total_equity_usdt: float = 100.0,
    current_btc_usdt: float = 0.0,
    current_paxg_usdt: float = 0.0,
    eval_date_utc=None,
) -> dict:
    """Evaluate BTC and PAXG independently on shared total equity (spot-only, <=100%)."""
    if btc_max_weight + paxg_max_weight > 1.0 + 1e-9:
        raise ValueError(
            "btc_max_weight + paxg_max_weight must not exceed 1.0 (spot only).")

    values = (total_equity_usdt, current_btc_usdt, current_paxg_usdt)
    if not all(0.0 <= v < float("inf") for v in values) or total_equity_usdt <= 0:
        raise ValueError(f"Invalid equity/position inputs: {values}")
    if current_btc_usdt + current_paxg_usdt > total_equity_usdt * 1.005:
        raise ValueError(
            "Positions exceed total equity (equity must include cash).")

    btc_snap = compute_signal_snapshot(
        df=btc_df,
        profile_name=profile_name,
        hysteresis_band=0.02,
        total_risk_budget=btc_risk_budget,
        stop_atr_mult=2.5,
        max_weight=btc_max_weight,
        min_order_usd=min_order_usd,
        total_equity_usdt=total_equity_usdt,
        current_btc_notional_usdt=current_btc_usdt,
        eval_date_utc=eval_date_utc,
    )
    paxg_snap = compute_signal_snapshot(
        df=paxg_df,
        profile_name=profile_name,
        hysteresis_band=0.02,
        total_risk_budget=paxg_risk_budget,
        stop_atr_mult=2.5,
        max_weight=paxg_max_weight,
        min_order_usd=min_order_usd,
        total_equity_usdt=total_equity_usdt,
        current_btc_notional_usdt=current_paxg_usdt,
        eval_date_utc=eval_date_utc,
    )
    paxg_snap["action"] = _rename_action(paxg_snap["action"], "PAXG")

    # Buys are limited to settled cash plus today's sells, as in the backtest
    sleeves = (btc_snap, paxg_snap)
    cash = max(0.0, total_equity_usdt - current_btc_usdt - current_paxg_usdt)
    cash += sum(-s["delta_usdt"] *
                0.995 for s in sleeves if s["delta_usdt"] < 0)
    for s in sleeves:
        want = s["delta_usdt"]
        if want <= 0:
            continue
        got = min(want, int(cash * 0.993 * 100) / 100)  # fee/slippage headroom
        if got < min_order_usd:
            got = 0.0
        if got < want:
            s["skip_reason"] = f"cash limit: wanted ${want:.2f}, ordering ${got:.2f}"
            s["target_btc_notional_usdt"] = round(
                s["current_btc_notional_usdt"] + got, 2)
            s["target_btc_weight"] = round(
                s["target_btc_notional_usdt"] / total_equity_usdt, 4)
            s["delta_usdt"] = got
            if got == 0.0:
                s["action"] = "SKIP_INSUFFICIENT_CASH"
        cash -= got

    target_btc_usd = btc_snap["target_btc_notional_usdt"]
    target_paxg_usd = paxg_snap["target_btc_notional_usdt"]
    total_target_invested = target_btc_usd + target_paxg_usd
    target_cash_usd = max(0.0, total_equity_usdt - total_target_invested)
    total_invested_pct = (
        (total_target_invested / total_equity_usdt) if total_equity_usdt > 0 else 0.0
    )

    # Always execute SELLs before BUYs
    execution_steps: list[str] = []
    for ticker, snap in (("BTC", btc_snap), ("PAXG", paxg_snap)):
        if snap["delta_usdt"] < 0:
            execution_steps.append(
                f"SELL ${abs(snap['delta_usdt']):,.2f} {ticker} ({snap['action']})"
            )
    for ticker, snap in (("BTC", btc_snap), ("PAXG", paxg_snap)):
        if snap["delta_usdt"] > 0:
            execution_steps.append(
                f"BUY  ${snap['delta_usdt']:,.2f} {ticker} ({snap['action']})"
            )
    if not execution_steps:
        execution_steps.append("NO ORDERS TODAY — HOLD CURRENT ALLOCATION")

    return {
        "run_utc": btc_snap["run_utc"],
        "candle_utc": min(
            btc_snap["last_closed_candle_utc"], paxg_snap["last_closed_candle_utc"]
        ),
        "profile": profile_name,
        "total_equity_usdt": round(total_equity_usdt, 2),
        "btc": btc_snap,
        "paxg": paxg_snap,
        "total_target_invested_usdt": round(total_target_invested, 2),
        "total_target_invested_pct": round(total_invested_pct, 4),
        "target_cash_usdt": round(target_cash_usd, 2),
        "execution_steps": execution_steps,
    }


def format_dual_telegram(dual: dict, toman_rate: float | None = None) -> str:
    b = dual["btc"]
    g = dual["paxg"]
    b_icon = "🟢 ACTIVE" if b["regime_active"] else "🟡 CASH"
    g_icon = "🟢 ACTIVE" if g["regime_active"] else "🟡 CASH"

    lines = [
        f"<b>NPB-2 Dual-Sleeve Signal (BTC + Gold)</b> ({dual['candle_utc']})",
        f"Profile: <code>{dual['profile'].upper()}</code> | Equity: <b>${dual['total_equity_usdt']:,.2f}</b>",
        "",
        f"<b>1) BTCUSDT</b> ({b_icon} | Cap {b['max_weight']*100:.0f}%)",
        f"• Close: ${b['close_usdt']:,.2f} | EMA100: ${b['ema100_usdt']:,.2f}",
        f"• Bands: ${b['lower_band_usdt']:,.2f} — ${b['upper_band_usdt']:,.2f} | ATR: {b['atr_pct']:.2f}%",
        f"• Action: <code>{b['action']}</code> | Delta: <b>${b['delta_usdt']:+,.2f}</b>",
        "",
        f"<b>2) PAXGUSDT (Gold)</b> ({g_icon} | Cap {g['max_weight']*100:.0f}%)",
        f"• Close: ${g['close_usdt']:,.2f} | EMA100: ${g['ema100_usdt']:,.2f}",
        f"• Bands: ${g['lower_band_usdt']:,.2f} — ${g['upper_band_usdt']:,.2f} | ATR: {g['atr_pct']:.2f}%",
        f"• Action: <code>{g['action']}</code> | Delta: <b>${g['delta_usdt']:+,.2f}</b>",
        "",
        "<b>Portfolio Summary</b>",
        f"• Invested: <b>{dual['total_target_invested_pct']*100:.1f}%</b> "
        f"(${dual['total_target_invested_usdt']:,.2f}) | Cash: <b>${dual['target_cash_usdt']:,.2f}</b>",
    ]

    for idx, step in enumerate(dual["execution_steps"], start=1):
        lines.append(f"• Step {idx}: <code>{html.escape(step)}</code>")

    guards = [
        f"{label}: {html.escape(str(snap['skip_reason']))}"
        for label, snap in (("BTC", b), ("PAXG", g))
        if snap.get("skip_reason")
    ]
    if guards:
        lines.append(f"• Guard: {' | '.join(guards)}")

    if toman_rate:
        eq_toman = dual["total_equity_usdt"] * toman_rate
        lines.append(
            f"• Equity (Toman): <b>{eq_toman:,.0f} T</b> (@ {toman_rate:,.0f})"
        )
    return "\n".join(lines)


def append_dual_ledger(
    ledger_path: Path,
    dual: dict,
    toman_rate: float | None,
    notes: str = "",
    force: bool = False,
) -> bool:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
    if not needs_header and not force:
        with ledger_path.open("r", encoding="utf-8", newline="") as stream:
            for existing in csv.DictReader(stream):
                if existing.get("candle_utc") == dual["candle_utc"]:
                    return False

    b, g = dual["btc"], dual["paxg"]
    eq_toman = round(dual["total_equity_usdt"] *
                     toman_rate, 0) if toman_rate else ""
    row = {
        "run_utc": dual["run_utc"],
        "candle_utc": dual["candle_utc"],
        "profile": dual["profile"],
        "total_equity_usdt": dual["total_equity_usdt"],
        "btc_close": b["close_usdt"],
        "btc_ema100": b["ema100_usdt"],
        "btc_regime_active": int(b["regime_active"]),
        "btc_target_weight": b["target_btc_weight"],
        "btc_action": b["action"],
        "btc_delta_usdt": b["delta_usdt"],
        "paxg_close": g["close_usdt"],
        "paxg_ema100": g["ema100_usdt"],
        "paxg_regime_active": int(g["regime_active"]),
        "paxg_target_weight": g["target_btc_weight"],
        "paxg_action": g["action"],
        "paxg_delta_usdt": g["delta_usdt"],
        "total_target_invested_pct": dual["total_target_invested_pct"],
        "target_cash_usdt": dual["target_cash_usdt"],
        "open_market_usdt_toman": toman_rate if toman_rate is not None else "",
        "total_equity_toman": eq_toman,
        "notes": "; ".join(
            x for x in (notes.strip(), b["skip_reason"], g["skip_reason"]) if x
        ),
    }
    with ledger_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DUAL_LEDGER_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
    return True


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(
        description="Read-only daily dual-sleeve signal runner: BTCUSDT (60% cap) + PAXGUSDT Gold (40% cap)."
    )
    parser.add_argument("--equity", type=float, required=True,
                        help="Total portfolio equity in USDT.")
    parser.add_argument("--btc-value", type=float,
                        default=0.0, help="Current BTC value in USDT.")
    parser.add_argument("--paxg-value", type=float, default=0.0,
                        help="Current PAXG (Gold) value in USDT.")
    parser.add_argument(
        "--profile",
        choices=list(DUAL_PROFILES.keys()),
        default="balanced",
        help="Preset: defensive, balanced (default: BTC 0.04/60%% + PAXG 0.02/40%%), aggressive.",
    )
    parser.add_argument("--btc-risk-budget", type=float, default=None)
    parser.add_argument("--paxg-risk-budget", type=float, default=None)
    parser.add_argument("--min-order-usd", type=float, default=10.0)
    parser.add_argument("--toman-rate", type=float, default=None)
    parser.add_argument(
        "--auto-toman",
        action="store_true",
        help="Automatically fetch live USDT/Toman median if --toman-rate is omitted.",
    )
    parser.add_argument("--btc-csv", type=Path, default=None)
    parser.add_argument("--paxg-csv", type=Path, default=None)
    parser.add_argument("--ledger", type=Path,
                        default=Path("data/dry_run_ledger_dual.csv"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--telegram", action="store_true")
    parser.add_argument("--proxy", type=str, default=None)
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args(argv)

    proxy_url = args.proxy or os.environ.get("NPB2_PROXY")
    p = DUAL_PROFILES[args.profile]
    btc_rb = args.btc_risk_budget if args.btc_risk_budget is not None else p["btc_rb"]
    paxg_rb = args.paxg_risk_budget if args.paxg_risk_budget is not None else p["paxg_rb"]

    btc_df = (
        load_local_csv(args.btc_csv)
        if args.btc_csv
        else fetch_closed_binance_daily("BTCUSDT", proxy_url=proxy_url)
    )
    paxg_df = (
        load_local_csv(args.paxg_csv)
        if args.paxg_csv
        else fetch_closed_binance_daily("PAXGUSDT", proxy_url=proxy_url)
    )

    if not args.btc_csv:
        assert_fresh(btc_df, "BTCUSDT")
    if not args.paxg_csv:
        assert_fresh(paxg_df, "PAXGUSDT")

    dual = compute_dual_snapshot(
        btc_df=btc_df,
        paxg_df=paxg_df,
        profile_name=args.profile,
        btc_risk_budget=btc_rb,
        btc_max_weight=p["btc_cap"],
        paxg_risk_budget=paxg_rb,
        paxg_max_weight=p["paxg_cap"],
        min_order_usd=args.min_order_usd,
        total_equity_usdt=args.equity,
        current_btc_usdt=args.btc_value,
        current_paxg_usdt=args.paxg_value,
    )

    if args.toman_rate is None and args.auto_toman:
        args.toman_rate = fetch_usdt_toman_rate()

    logged = False
    if not args.no_log:
        logged = append_dual_ledger(
            args.ledger, dual, args.toman_rate, args.notes, force=args.force
        )

    b, g = dual["btc"], dual["paxg"]
    print("=" * 68)
    print(
        f" NPB-2 DUAL-SLEEVE SIGNAL [{dual['profile'].upper()}] | Closed Candle: {dual['candle_utc']}")
    print("=" * 68)
    print(
        f" [1] BTCUSDT   | {'ACTIVE' if b['regime_active'] else 'CASH  '} "
        f"| Close ${b['close_usdt']:,.2f} vs EMA100 ${b['ema100_usdt']:,.2f} "
        f"(Bands ${b['lower_band_usdt']:,.0f}–${b['upper_band_usdt']:,.0f})"
    )
    print(
        f"               | ATR {b['atr_pct']:.2f}% | Target {b['target_btc_weight']*100:.1f}% "
        f"(${b['target_btc_notional_usdt']:,.2f}) | Action: {b['action']} | Delta: ${b['delta_usdt']:+,.2f}"
    )
    print("-" * 68)
    print(
        f" [2] PAXGUSDT  | {'ACTIVE' if g['regime_active'] else 'CASH  '} "
        f"| Close ${g['close_usdt']:,.2f} vs EMA100 ${g['ema100_usdt']:,.2f} "
        f"(Bands ${g['lower_band_usdt']:,.0f}–${g['upper_band_usdt']:,.0f})"
    )
    print(
        f"     (Gold)    | ATR {g['atr_pct']:.2f}% | Target {g['target_btc_weight']*100:.1f}% "
        f"(${g['target_btc_notional_usdt']:,.2f}) | Action: {g['action']} | Delta: ${g['delta_usdt']:+,.2f}"
    )
    print("-" * 68)
    print(
        f" PORTFOLIO     | Invested: {dual['total_target_invested_pct']*100:.1f}% "
        f"(${dual['total_target_invested_usdt']:,.2f}) | Cash: ${dual['target_cash_usdt']:,.2f} "
        f"of ${dual['total_equity_usdt']:,.2f}"
    )
    for idx, step in enumerate(dual["execution_steps"], start=1):
        print(f" ACTION {idx}      | >>> {step} <<<")
    if args.toman_rate:
        print(
            f" TOMAN EQUITY  | {dual['total_equity_usdt'] * args.toman_rate:,.0f} Toman "
            f"(@ {args.toman_rate:,.0f} T/USDT)"
        )
    print("=" * 68)
    if not args.no_log:
        print(
            f"Logged to {args.ledger}" if logged else f"Skipped duplicate log for {dual['candle_utc']}")

    if args.telegram:
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        chat_id = os.environ.get("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            print(
                "ERROR: --telegram requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.",
                file=sys.stderr,
            )
            sys.exit(2)
        send_telegram_notification(
            format_dual_telegram(dual, args.toman_rate), token, chat_id, proxy_url=proxy_url
        )
        print("Telegram dual-sleeve notification sent.")


if __name__ == "__main__":
    main()

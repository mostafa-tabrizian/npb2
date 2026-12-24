from __future__ import annotations

import argparse
import html
import json
import os
import statistics
import sys
import urllib.request
from contextlib import nullcontext
from pathlib import Path

from npb2.core_strategy import (
    DUST_USD,
    apply_dual_cash_cap,
    evaluate_sleeve_snapshot,
    is_finite,
)
from npb2.daily_signal import (
    _load_dotenv,
    assert_fresh,
    fetch_closed_binance_daily,
    load_local_csv,
    send_telegram_error,
    send_telegram_notification,
)
from npb2.state import append_csv_checked, load_state, process_lock, save_state

WALLEX_MARKETS_URL = "https://api.wallex.ir/v1/markets"
NOBITEX_USDT_OB_URL = "https://apiv2.nobitex.ir/v3/orderbook/USDTIRT"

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


def _normalize_to_toman(raw_price: float) -> float:
    """Convert Rial (IRR, ~2,935,000) to Toman (~293,500) automatically."""
    if raw_price <= 0:
        raise ValueError("Non-positive USDT/IRT price")
    return raw_price / 10.0 if raw_price > 1_000_000.0 else raw_price


def fetch_usdt_toman_rate(timeout: int = 8) -> float | None:
    """Read-only public fetch of live USDT/Toman median (Wallex + Nobitex).

    Uses a direct connection (no VPN proxy) and fails gracefully to None so
    domestic FX outages never block BTC/PAXG trading signals.
    """
    rates: list[float] = []
    direct_opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}))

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
    last_rebalance_week: str | None = None,
    net_deposited_usdt: float | None = None,
) -> dict:
    """Evaluate BTC and PAXG independently on shared total equity (spot-only, <=100%)."""
    if btc_max_weight + paxg_max_weight > 1.0 + 1e-9:
        raise ValueError(
            "btc_max_weight + paxg_max_weight must not exceed 1.0 (spot only).")

    values = (total_equity_usdt, current_btc_usdt, current_paxg_usdt)
    if not all(is_finite(v) and v >= 0.0 for v in values) or total_equity_usdt <= 0.0:
        raise ValueError(f"Invalid equity/position inputs: {values}")
    if current_btc_usdt + current_paxg_usdt > total_equity_usdt * 1.005:
        raise ValueError(
            "Positions exceed total equity (equity must include cash).")

    btc_snap = evaluate_sleeve_snapshot(
        df=btc_df,
        profile_name=profile_name,
        hysteresis_band=0.02,
        total_risk_budget=btc_risk_budget,
        stop_atr_mult=2.5,
        max_weight=btc_max_weight,
        min_order_usd=min_order_usd,
        total_equity_usdt=total_equity_usdt,
        current_notional_usdt=current_btc_usdt,
        eval_date_utc=eval_date_utc,
        last_rebalance_week=last_rebalance_week,
        dust_usd=DUST_USD,
    )
    paxg_snap = evaluate_sleeve_snapshot(
        df=paxg_df,
        profile_name=profile_name,
        hysteresis_band=0.02,
        total_risk_budget=paxg_risk_budget,
        stop_atr_mult=2.5,
        max_weight=paxg_max_weight,
        min_order_usd=min_order_usd,
        total_equity_usdt=total_equity_usdt,
        current_notional_usdt=current_paxg_usdt,
        eval_date_utc=eval_date_utc,
        last_rebalance_week=last_rebalance_week,
        dust_usd=DUST_USD,
    )
    paxg_snap["action"] = _rename_action(paxg_snap["action"], "PAXG")

    # Enforce settled-cash + sell-proceeds constraint (BTC priority, matching backtest)
    apply_dual_cash_cap(
        btc_snap=btc_snap,
        paxg_snap=paxg_snap,
        total_equity_usdt=total_equity_usdt,
        current_btc_usdt=current_btc_usdt,
        current_paxg_usdt=current_paxg_usdt,
        min_order_usd=min_order_usd,
    )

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
    has_orders = bool(execution_steps)
    if not execution_steps:
        execution_steps.append("NO ORDERS TODAY — HOLD CURRENT ALLOCATION")

    strategy_pnl_usdt = (
        round(total_equity_usdt - net_deposited_usdt, 2)
        if net_deposited_usdt is not None
        else None
    )
    strategy_pnl_pct = (
        round((strategy_pnl_usdt / net_deposited_usdt) * 100.0, 2)
        if (strategy_pnl_usdt is not None and net_deposited_usdt and net_deposited_usdt > 0)
        else None
    )

    return {
        "run_utc": btc_snap["run_utc"],
        "candle_utc": min(
            btc_snap["last_closed_candle_utc"], paxg_snap["last_closed_candle_utc"]
        ),
        "iso_week": btc_snap["iso_week"],
        "rebalance_due": bool(btc_snap["rebalance_due"] or paxg_snap["rebalance_due"]),
        "missed_monday_catchup": bool(
            btc_snap["missed_monday_catchup"] or paxg_snap["missed_monday_catchup"]
        ),
        "has_orders": has_orders,
        "profile": profile_name,
        "total_equity_usdt": round(total_equity_usdt, 2),
        "net_deposited_usdt": round(net_deposited_usdt, 2) if net_deposited_usdt is not None else None,
        "strategy_pnl_usdt": strategy_pnl_usdt,
        "strategy_pnl_pct": strategy_pnl_pct,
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
    hb_tag = "⚡ ORDERS DUE" if dual.get(
        "has_orders") else "✅ HEARTBEAT (NO ORDERS)"

    lines = [
        f"<b>NPB-2 Dual-Sleeve Signal (BTC + Gold)</b> ({dual['candle_utc']})",
        f"{hb_tag} | Profile: <code>{dual['profile'].upper()}</code> | Equity: <b>${dual['total_equity_usdt']:,.2f}</b>",
    ]
    if dual.get("strategy_pnl_usdt") is not None:
        lines.append(
            f"Net Deposited: ${dual['net_deposited_usdt']:,.2f} | "
            f"Strategy P&amp;L: <b>${dual['strategy_pnl_usdt']:+,.2f} ({dual['strategy_pnl_pct']:+.2f}%)</b>"
        )
    if dual.get("missed_monday_catchup"):
        lines.append("<i>Note: Running missed-Monday rebalance catch-up.</i>")

    lines.extend([
        "",
        f"<b>1) BTCUSDT</b> ({b_icon} | Cap {b['max_weight']*100:.0f}%)",
        f"• Close: ${b['close_usdt']:,.2f} | EMA100: ${b['ema100_usdt']:,.2f}",
        f"• Bands: ${b['lower_band_usdt']:,.2f} — ${b['upper_band_usdt']:,.2f} | ATR: {b['atr_pct']:.2f}%",
        f"• Action: <code>{html.escape(b['action'])}</code> | Delta: <b>${b['delta_usdt']:+,.2f}</b>",
        "",
        f"<b>2) PAXGUSDT (Gold)</b> ({g_icon} | Cap {g['max_weight']*100:.0f}%)",
        f"• Close: ${g['close_usdt']:,.2f} | EMA100: ${g['ema100_usdt']:,.2f}",
        f"• Bands: ${g['lower_band_usdt']:,.2f} — ${g['upper_band_usdt']:,.2f} | ATR: {g['atr_pct']:.2f}%",
        f"• Action: <code>{html.escape(g['action'])}</code> | Delta: <b>${g['delta_usdt']:+,.2f}</b>",
        "",
        "<b>Portfolio Summary</b>",
        f"• Invested: <b>{dual['total_target_invested_pct']*100:.1f}%</b> "
        f"(${dual['total_target_invested_usdt']:,.2f}) | Cash: <b>${dual['target_cash_usdt']:,.2f}</b>",
    ])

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
    b, g = dual["btc"], dual["paxg"]
    eq_toman = round(dual["total_equity_usdt"] *
                     toman_rate, 0) if toman_rate else ""
    combined_notes = "; ".join(
        x for x in (notes.strip(), b.get("skip_reason", ""), g.get("skip_reason", "")) if x
    )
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
        "notes": combined_notes,
    }
    return append_csv_checked(
        ledger_path, DUAL_LEDGER_COLUMNS, row, dedup_col="candle_utc", force=force
    )


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(
        description="Read-only daily dual-sleeve signal runner: BTCUSDT (60% cap) + PAXGUSDT Gold (40% cap)."
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=None,
        help="Path to portfolio_state.json (recommended; auto-values holdings & tracks missed Mondays).",
    )
    parser.add_argument("--equity", type=float, default=None,
                        help="Manual total equity in USDT.")
    parser.add_argument("--btc-value", type=float,
                        default=0.0, help="Manual BTC value in USDT.")
    parser.add_argument("--paxg-value", type=float,
                        default=0.0, help="Manual PAXG value in USDT.")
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
    parser.add_argument("--auto-toman", action="store_true")
    parser.add_argument("--btc-csv", type=Path, default=None)
    parser.add_argument("--paxg-csv", type=Path, default=None)
    parser.add_argument("--ledger", type=Path,
                        default=Path("data/dry_run_ledger_dual.csv"))
    parser.add_argument("--lock-file", type=Path,
                        default=Path("data/.npb2_dual.lock"))
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--telegram", action="store_true")
    parser.add_argument("--proxy", type=str, default=None)
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args(argv)

    proxy_url = args.proxy or os.environ.get("NPB2_PROXY")

    try:
        if args.state is None and args.equity is None:
            raise ValueError(
                "Provide either --state data/portfolio_state.json or --equity <USDT>.")

        lock_ctx = nullcontext() if args.no_lock else process_lock(args.lock_file)
        with lock_ctx:
            # Fail fast on missing/corrupt state file before making network requests
            state_obj = load_state(
                args.state) if args.state is not None else None

            p = DUAL_PROFILES[args.profile]
            btc_rb = args.btc_risk_budget if args.btc_risk_budget is not None else p["btc_rb"]
            paxg_rb = args.paxg_risk_budget if args.paxg_risk_budget is not None else p[
                "paxg_rb"]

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

            last_rebalance_week: str | None = None
            net_deposited_usdt: float | None = None

            if state_obj is not None:
                mtm = state_obj.mark_to_market(
                    btc_price=float(btc_df["close"].iloc[-1]),
                    paxg_price=float(paxg_df["close"].iloc[-1]),
                )
                total_equity = mtm["total_equity_usdt"]
                btc_val = mtm["btc_value_usdt"]
                paxg_val = mtm["paxg_value_usdt"]
                last_rebalance_week = state_obj.last_rebalance_week
                net_deposited_usdt = mtm["net_deposited_usdt"]
            else:
                total_equity = float(args.equity)
                btc_val = float(args.btc_value)
                paxg_val = float(args.paxg_value)

            dual = compute_dual_snapshot(
                btc_df=btc_df,
                paxg_df=paxg_df,
                profile_name=args.profile,
                btc_risk_budget=btc_rb,
                btc_max_weight=p["btc_cap"],
                paxg_risk_budget=paxg_rb,
                paxg_max_weight=p["paxg_cap"],
                min_order_usd=args.min_order_usd,
                total_equity_usdt=total_equity,
                current_btc_usdt=btc_val,
                current_paxg_usdt=paxg_val,
                last_rebalance_week=last_rebalance_week,
                net_deposited_usdt=net_deposited_usdt,
            )

            # Mark weekly check done automatically if no orders were needed;
            # if orders ARE due, `npb2-state fill` marks the week done once executed.
            if (
                state_obj is not None
                and dual["rebalance_due"]
                and not dual["has_orders"]
                and state_obj.last_rebalance_week != dual["iso_week"]
            ):
                state_obj.last_rebalance_week = dual["iso_week"]
                save_state(args.state, state_obj)

            toman_rate = args.toman_rate
            if toman_rate is None and args.auto_toman:
                toman_rate = fetch_usdt_toman_rate()

            logged = False
            if not args.no_log:
                logged = append_dual_ledger(
                    args.ledger, dual, toman_rate, args.notes, force=args.force
                )

            b, g = dual["btc"], dual["paxg"]
            print("=" * 68)
            print(
                f" NPB-2 DUAL-SLEEVE SIGNAL [{dual['profile'].upper()}] | Closed Candle: {dual['candle_utc']}"
            )
            print("=" * 68)
            if dual["strategy_pnl_usdt"] is not None:
                print(
                    f" STATE P&L     | Net Deposited ${dual['net_deposited_usdt']:,.2f} "
                    f"| Equity ${dual['total_equity_usdt']:,.2f} "
                    f"| P&L ${dual['strategy_pnl_usdt']:+,.2f} ({dual['strategy_pnl_pct']:+.2f}%)"
                )
                print("-" * 68)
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
            if b.get("skip_reason") or g.get("skip_reason"):
                guards = [
                    f"{lbl}: {s['skip_reason']}"
                    for lbl, s in (("BTC", b), ("PAXG", g))
                    if s.get("skip_reason")
                ]
                print(f" GUARD         | {' | '.join(guards)}")
            if toman_rate:
                print(
                    f" TOMAN EQUITY  | {dual['total_equity_usdt'] * toman_rate:,.0f} Toman "
                    f"(@ {toman_rate:,.0f} T/USDT)"
                )
            print("=" * 68)
            if not args.no_log:
                print(
                    f"Logged to {args.ledger}"
                    if logged
                    else f"Skipped duplicate log for {dual['candle_utc']}"
                )

            if args.telegram:
                token = os.environ.get("TELEGRAM_BOT_TOKEN")
                chat_id = os.environ.get("TELEGRAM_CHAT_ID")
                if not token or not chat_id:
                    raise RuntimeError(
                        "--telegram requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env or environment."
                    )
                if not args.no_log and not logged and not args.force:
                    print(
                        "Skipped duplicate Telegram alert (candle already processed; pass --force to resend)."
                    )
                else:
                    send_telegram_notification(
                        format_dual_telegram(dual, toman_rate), token, chat_id, proxy_url=proxy_url
                    )
                    print("Telegram dual-sleeve notification sent.")
    except Exception as exc:
        print(f"ERROR in npb2-dual-signal: {exc}", file=sys.stderr)
        if args.telegram:
            send_telegram_error("npb2-dual-signal", exc, proxy_url=proxy_url)
        sys.exit(1)


if __name__ == "__main__":
    main()

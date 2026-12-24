from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from npb2.core_strategy import DUST_USD, evaluate_sleeve_snapshot
from npb2.state import append_csv_checked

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


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _build_opener(proxy_url: str | None = None) -> urllib.request.OpenerDirector:
    if proxy_url:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    return urllib.request.build_opener()


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env (checks CWD first, then repo root for Task Scheduler)."""
    candidates = [env_path] if env_path is not None else [Path(".env"), _repo_root() / ".env"]
    chosen = next((p for p in candidates if p is not None and p.exists()), None)
    if chosen is None:
        return
    for raw_line in chosen.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def fetch_closed_binance_daily(
    symbol: str = "BTCUSDT",
    limit: int = 1000,
    proxy_url: str | None = None,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> pd.DataFrame:
    """Fetch closed daily UTC candles from Binance with exponential backoff retries."""
    url = BINANCE_KLINES_URL.format(symbol=symbol.upper(), limit=limit)
    req = urllib.request.Request(url, headers={"User-Agent": "npb2-daily-signal/0.6"})
    opener = _build_opener(proxy_url)

    last_err: Exception | None = None
    raw = None
    for attempt in range(1, max_retries + 1):
        try:
            with opener.open(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(backoff_sec * (2 ** (attempt - 1)))
    if raw is None:
        raise RuntimeError(
            f"Failed to fetch {symbol} from Binance after {max_retries} attempts: {last_err}"
        ) from last_err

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
        raise ValueError(f"Expected >= 120 closed daily candles for {symbol}, got {len(rows)}")
    return pd.DataFrame(rows).sort_values("open_utc").set_index("open_utc")


def assert_fresh(df: pd.DataFrame, symbol: str, now_utc: pd.Timestamp | None = None) -> None:
    """Fail loudly if the latest closed daily candle is not yesterday UTC."""
    ref = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    expected = ref.normalize() - pd.Timedelta(days=1)
    actual = df.index[-1].normalize()
    if actual != expected:
        raise RuntimeError(
            f"{symbol}: stale candle! last closed candle is {actual:%Y-%m-%d}, expected {expected:%Y-%m-%d}"
        )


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
    last_rebalance_week: str | None = None,
) -> dict:
    """Thin wrapper delegating to single-source-of-truth core_strategy.evaluate_sleeve_snapshot."""
    return evaluate_sleeve_snapshot(
        df=df,
        profile_name=profile_name,
        hysteresis_band=hysteresis_band,
        total_risk_budget=total_risk_budget,
        stop_atr_mult=stop_atr_mult,
        max_weight=max_weight,
        rebalance_band_pct=rebalance_band_pct,
        min_order_usd=min_order_usd,
        total_equity_usdt=total_equity_usdt,
        current_notional_usdt=current_btc_notional_usdt,
        eval_date_utc=eval_date_utc,
        last_rebalance_week=last_rebalance_week,
        dust_usd=DUST_USD,
    )


def format_telegram_message(snap: dict, toman_rate: float | None = None) -> str:
    state_icon = "🟢 ACTIVE (RISK-ON)" if snap["regime_active"] else "🟡 CASH (RISK-OFF)"
    lines = [
        f"<b>NPB-2 Daily Signal</b> ({snap['last_closed_candle_utc']})",
        f"Profile: <code>{snap['profile'].upper()}</code> (RB={snap['risk_budget']:.2f}, Cap={snap['max_weight']*100:.0f}%)",
        "",
        f"• <b>BTC Close:</b> ${snap['close_usdt']:,.2f}",
        f"• <b>EMA(100):</b> ${snap['ema100_usdt']:,.2f}",
        f"• <b>Bands (+/-2%):</b> ${snap['lower_band_usdt']:,.2f} — ${snap['upper_band_usdt']:,.2f}",
        f"• <b>ATR(14):</b> ${snap['atr14_usdt']:,.2f} ({snap['atr_pct']:.2f}%)",
        "",
        f"• <b>Regime:</b> {state_icon}",
        f"• <b>Action:</b> <code>{html.escape(snap['action'])}</code>",
        f"• <b>Target BTC:</b> {snap['target_btc_weight']*100:.2f}% (${snap['target_btc_notional_usdt']:,.2f} / ${snap['total_equity_usdt']:,.2f})",
        f"• <b>Current BTC:</b> {snap['current_btc_weight']*100:.2f}% (${snap['current_btc_notional_usdt']:,.2f})",
        f"• <b>Order Delta:</b> <b>${snap['delta_usdt']:+,.2f} USDT</b>",
    ]
    if snap.get("skip_reason"):
        lines.append(f"• <b>Guard:</b> {html.escape(str(snap['skip_reason']))}")
    if toman_rate:
        eq_toman = snap["total_equity_usdt"] * toman_rate
        lines.append(f"• <b>Equity (Toman):</b> {eq_toman:,.0f} T (@ {toman_rate:,.0f})")
    return "\n".join(lines)


def send_telegram_notification(
    text: str,
    bot_token: str,
    chat_id: str,
    proxy_url: str | None = None,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
) -> dict:
    """Send HTML notification via Telegram Bot API with retry on transient network errors."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    opener = _build_opener(proxy_url)

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "npb2-daily-signal/0.6"},
                method="POST",
            )
            with opener.open(req, timeout=20) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            if not result.get("ok"):
                raise RuntimeError(f"Telegram API error: {result}")
            return result
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(backoff_sec * (2 ** (attempt - 1)))
    raise RuntimeError(f"Telegram send failed after {max_retries} attempts: {last_err}") from last_err


def send_telegram_error(
    runner_name: str,
    exc: Exception,
    proxy_url: str | None = None,
) -> bool:
    """Fail-loud alert: attempt to notify Telegram when a scheduled run crashes."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    msg = (
        f"🚨 <b>{html.escape(runner_name)} FAILED</b> ({now_str})\n"
        f"• <b>Error:</b> <code>{html.escape(type(exc).__name__)}: {html.escape(str(exc))}</code>\n"
        f"• Check Task Scheduler logs and re-run manually."
    )
    try:
        send_telegram_notification(msg, token, chat_id, proxy_url=proxy_url, max_retries=2)
        return True
    except Exception:
        return False


def append_dry_run_ledger(
    ledger_path: Path,
    snap: dict,
    toman_rate: float | None,
    notes: str = "",
    force: bool = False,
) -> bool:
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
    return append_csv_checked(
        ledger_path, LEDGER_COLUMNS, row, dedup_col="last_closed_candle_utc", force=force
    )


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(
        description="Read-only daily signal check + Telegram alert for BTC_Trend_RiskMatched_Hyst2."
    )
    parser.add_argument("--equity", type=float, required=True, help="Total portfolio equity in USDT.")
    parser.add_argument("--btc-value", type=float, default=0.0)
    parser.add_argument("--profile", choices=list(RISK_PROFILES.keys()), default="balanced")
    parser.add_argument("--risk-budget", type=float, default=None)
    parser.add_argument("--max-weight", type=float, default=None)
    parser.add_argument("--min-order-usd", type=float, default=10.0)
    parser.add_argument("--toman-rate", type=float, default=None)
    parser.add_argument("--local-csv", type=Path, default=None)
    parser.add_argument("--ledger", type=Path, default=Path("data/dry_run_ledger_v2.csv"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--telegram", action="store_true")
    parser.add_argument("--proxy", type=str, default=None)
    args = parser.parse_args(argv)

    proxy_url = args.proxy or os.environ.get("NPB2_PROXY")
    try:
        preset_rb, preset_cap = RISK_PROFILES[args.profile]
        risk_budget = args.risk_budget if args.risk_budget is not None else preset_rb
        max_weight = args.max_weight if args.max_weight is not None else preset_cap

        df = (
            load_local_csv(args.local_csv)
            if args.local_csv
            else fetch_closed_binance_daily("BTCUSDT", proxy_url=proxy_url)
        )
        if not args.local_csv:
            assert_fresh(df, "BTCUSDT")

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
                print(
                    f"Skipped duplicate log: {snap['last_closed_candle_utc']} already in {args.ledger}"
                )

        if args.telegram:
            token = os.environ.get("TELEGRAM_BOT_TOKEN")
            chat_id = os.environ.get("TELEGRAM_CHAT_ID")
            if not token or not chat_id:
                raise RuntimeError(
                    "--telegram requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env or environment."
                )
            if not args.no_log and not logged and not args.force:
                print("Skipped duplicate Telegram alert (candle already processed; pass --force to resend).")
            else:
                msg = format_telegram_message(snap, args.toman_rate)
                send_telegram_notification(msg, token, chat_id, proxy_url=proxy_url)
                print("Telegram notification sent.")
    except Exception as exc:
        print(f"ERROR in npb2-signal: {exc}", file=sys.stderr)
        if args.telegram:
            send_telegram_error("npb2-signal", exc, proxy_url=proxy_url)
        sys.exit(1)


if __name__ == "__main__":
    main()
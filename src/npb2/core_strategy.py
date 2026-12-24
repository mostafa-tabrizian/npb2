from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Assumed exchange minNotional; confirm via exchangeInfo
DUST_USD: float = 5.0
SELL_PROCEEDS_FACTOR: float = 0.995  # 50 bps reserve on expected sell proceeds
BUY_HEADROOM_FACTOR: float = 0.993   # 70 bps reserve for spot fee + slippage


@dataclass(frozen=True)
class SleeveSpec:
    symbol: str
    risk_budget: float
    max_weight: float
    hysteresis_band: float = 0.02
    stop_atr_mult: float = 2.5
    rebalance_band_pct: float = 0.01


def is_finite(val: object) -> bool:
    return val is not None and isinstance(val, (int, float, np.floating)) and np.isfinite(val)


def iso_week_key(ts: pd.Timestamp) -> str:
    iso = ts.isocalendar()
    return f"{int(iso.year)}-W{int(iso.week):02d}"


def compute_core_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Single source of truth for EMA(100), Wilder ATR(14), and 30d median quote volume."""
    close = df["close"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    prev_close = close.shift(1)

    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ema_100"] = close.ewm(span=100, adjust=False, min_periods=100).mean()
    out["atr_14"] = tr.ewm(
        alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    if "quote_asset_volume" in df.columns:
        out["med_qvol_30"] = (
            df["quote_asset_volume"].astype(
                "float64").rolling(30, min_periods=30).median()
        )
    else:
        out["med_qvol_30"] = np.nan
    return out


def compute_hysteresis_regime(dec_df: pd.DataFrame, band: float = 0.02) -> pd.Series:
    """Causal stateful +/- band hysteresis over EMA(100).

    - Cash (False) -> Active (True) only when close > (1 + band) * ema_100.
    - Active (True) -> Cash (False) only when close < (1 - band) * ema_100.
    - Inside [1 - band, 1 + band]: retain prior state (no-trade deadband).
    Walking the full closed-bar series ensures exact outage and split-boundary recovery.
    """
    if band < 0.0:
        raise ValueError("band must be non-negative")
    upper_mult = 1.0 + band
    lower_mult = 1.0 - band
    states: list[bool] = []
    active = False
    for close_val, ema_val in zip(dec_df["close"], dec_df["ema_100"]):
        if not (is_finite(close_val) and is_finite(ema_val)):
            active = False
        else:
            c = float(close_val)
            e = float(ema_val)
            if not active and c > e * upper_mult:
                active = True
            elif active and c < e * lower_mult:
                active = False
        states.append(active)
    return pd.Series(states, index=dec_df.index, dtype="bool")


def compute_target_weight(
    close: float,
    atr_14: float,
    risk_budget: float,
    stop_atr_mult: float = 2.5,
    max_weight: float = 0.60,
) -> float:
    """Volatility-normalized spot weight: min(risk_budget / (stop_atr_mult * ATR / Close), max_weight)."""
    if not (is_finite(close) and is_finite(atr_14)) or close <= 0.0 or atr_14 <= 0.0:
        return 0.0
    stop_pct = (stop_atr_mult * float(atr_14)) / float(close)
    if stop_pct <= 0.0:
        return 0.0
    raw_weight = float(risk_budget) / stop_pct
    return float(min(max(raw_weight, 0.0), max_weight))


def evaluate_sleeve_snapshot(
    df: pd.DataFrame,
    profile_name: str = "balanced",
    hysteresis_band: float = 0.02,
    total_risk_budget: float = 0.04,
    stop_atr_mult: float = 2.5,
    max_weight: float = 0.60,
    rebalance_band_pct: float = 0.01,
    min_order_usd: float = 10.0,
    total_equity_usdt: float = 100.0,
    current_notional_usdt: float = 0.0,
    eval_date_utc: pd.Timestamp | None = None,
    last_rebalance_week: str | None = None,
    dust_usd: float = DUST_USD,
) -> dict:
    """Evaluate one closed-candle spot sleeve using the exact shared strategy math.

    Outage & missed-Monday recovery rules:
    - Full history walk on `df` detects any REGIME_OFF cross during an outage and
      emits REGIME_OFF_EXIT_ALL_BTC immediately on recovery (even if price bounced
      back inside the [0.98, 1.02] deadband).
    - Rebalancing is allowed every Monday (UTC). If `last_rebalance_week` is provided
      and differs from the current ISO week, a missed Monday is caught up on the first
      subsequent run of that week.
    """
    if not is_finite(total_equity_usdt) or total_equity_usdt <= 0.0:
        raise ValueError(
            f"total_equity_usdt must be finite and > 0, got {total_equity_usdt}")
    if not is_finite(current_notional_usdt) or current_notional_usdt < 0.0:
        raise ValueError(
            f"current_notional_usdt must be finite and >= 0, got {current_notional_usdt}"
        )

    ind = compute_core_indicators(df)
    regime_series = compute_hysteresis_regime(ind, band=hysteresis_band)

    last_ts = ind.index[-1]
    c_last = float(ind["close"].iloc[-1])
    e_last = float(ind["ema_100"].iloc[-1])
    atr_last = float(ind["atr_14"].iloc[-1])
    if not (is_finite(c_last) and is_finite(e_last) and is_finite(atr_last)):
        raise ValueError(
            f"Insufficient history for EMA(100)/ATR(14) at {last_ts}: "
            f"close={c_last}, ema100={e_last}, atr14={atr_last}"
        )

    active = bool(regime_series.iloc[-1])
    prev_active = bool(
        regime_series.iloc[-2]) if len(regime_series) >= 2 else False

    upper_band = e_last * (1.0 + hysteresis_band)
    lower_band = e_last * (1.0 - hysteresis_band)

    today_utc = eval_date_utc or pd.Timestamp(
        datetime.now(timezone.utc).date(), tz="UTC")
    if today_utc.tzinfo is None:
        today_utc = today_utc.tz_localize("UTC")
    is_monday = today_utc.weekday() == 0
    current_week = iso_week_key(today_utc)
    missed_monday_catchup = (
        not is_monday
        and last_rebalance_week is not None
        and last_rebalance_week != current_week
    )
    rebalance_due = is_monday or missed_monday_catchup

    target_weight = (
        compute_target_weight(
            c_last, atr_last, total_risk_budget, stop_atr_mult, max_weight)
        if active
        else 0.0
    )
    current_weight = current_notional_usdt / total_equity_usdt
    target_notional = target_weight * total_equity_usdt
    delta_usdt = target_notional - current_notional_usdt
    skip_reason = ""

    if not active:
        if current_notional_usdt >= dust_usd:
            action = "REGIME_OFF_EXIT_ALL_BTC"
        else:
            action = "HOLD_CASH"
            target_notional = current_notional_usdt
            target_weight = current_weight
            delta_usdt = 0.0
    else:
        if current_notional_usdt < dust_usd:
            if target_notional >= min_order_usd:
                action = "ENTER_BTC_NEW_REGIME"
            else:
                action = "HOLD_CASH_BELOW_MIN_ORDER"
                skip_reason = f"target ${target_notional:.2f} < min ${min_order_usd:.2f}"
                target_notional = current_notional_usdt
                target_weight = current_weight
                delta_usdt = 0.0
        elif rebalance_due and abs(target_weight - current_weight) >= rebalance_band_pct:
            if abs(delta_usdt) >= min_order_usd:
                action = "MONDAY_BUY_ADD" if delta_usdt > 0 else "MONDAY_SELL_TRIM"
            else:
                action = "HOLD_BTC_BELOW_MIN_ORDER"
                skip_reason = f"delta ${abs(delta_usdt):.2f} < min ${min_order_usd:.2f}"
                target_notional = current_notional_usdt
                target_weight = current_weight
                delta_usdt = 0.0
        else:
            action = "HOLD_BTC_POSITION"
            target_notional = current_notional_usdt
            target_weight = current_weight
            delta_usdt = 0.0

    return {
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_closed_candle_utc": last_ts.strftime("%Y-%m-%d"),
        "eval_date_utc": today_utc.strftime("%Y-%m-%d"),
        "iso_week": current_week,
        "profile": profile_name,
        "risk_budget": round(total_risk_budget, 4),
        "max_weight": round(max_weight, 4),
        "is_monday": is_monday,
        "missed_monday_catchup": missed_monday_catchup,
        "rebalance_due": rebalance_due,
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
        "current_btc_notional_usdt": round(current_notional_usdt, 2),
        "delta_usdt": round(delta_usdt, 2),
    }


def apply_dual_cash_cap(
    btc_snap: dict,
    paxg_snap: dict,
    total_equity_usdt: float,
    current_btc_usdt: float,
    current_paxg_usdt: float,
    min_order_usd: float = 10.0,
    sell_proceeds_factor: float = SELL_PROCEEDS_FACTOR,
    buy_headroom_factor: float = BUY_HEADROOM_FACTOR,
) -> None:
    """Clip dual-sleeve buys in place to settled cash + discounted sell proceeds.

    Matches backtest priority (BTC first, then PAXG) and updates weight, notional,
    delta, action, and skip_reason consistently when clipped.
    """
    sleeves = (btc_snap, paxg_snap)
    cash = max(0.0, total_equity_usdt - current_btc_usdt - current_paxg_usdt)
    cash += sum(-s["delta_usdt"] *
                sell_proceeds_factor for s in sleeves if s["delta_usdt"] < 0)

    for s in sleeves:
        want = float(s["delta_usdt"])
        if want <= 0.0:
            continue
        affordable = int(max(0.0, cash) * buy_headroom_factor * 100.0) / 100.0
        got = min(want, affordable)
        if got < min_order_usd:
            got = 0.0
        if got < want - 1e-9:
            note = f"cash limit: wanted ${want:.2f}, ordering ${got:.2f}"
            s["skip_reason"] = "; ".join(x for x in (
                s.get("skip_reason", ""), note) if x)
            new_target = round(s["current_btc_notional_usdt"] + got, 2)
            s["target_btc_notional_usdt"] = new_target
            s["target_btc_weight"] = round(new_target / total_equity_usdt, 4)
            s["delta_usdt"] = round(got, 2)
            if got == 0.0:
                s["action"] = "SKIP_INSUFFICIENT_CASH"
        cash = max(0.0, cash - got)

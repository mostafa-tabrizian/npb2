from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from npb2.costs import CostModel
from npb2.execution import (
    MarketBar,
    Position,
    apply_buy_to_cash,
    apply_sell_to_cash,
    buy_fill,
    sell_fill,
    stop_fill_price,
)
from npb2.metrics import PerformanceSummary, compute_metrics
from npb2.signals import build_decision_frames


@dataclass(frozen=True)
class StrategyConfig:
    max_positions: int = 4
    risk_per_position: float = 0.005
    stop_atr_mult: float = 2.5
    max_asset_weight: float = 0.15
    min_median_qvol_usd: float = 20_000_000.0
    min_hold_days: int = 1
    vol_target_ann: float = 0.12
    vol_target_leverage_cap: float = 1.0
    risk_matched_max_weight: float = 0.60
    hysteresis_band: float = 0.02


@dataclass
class SimulationResult:
    summary: PerformanceSummary
    equity_curve: pd.DataFrame
    trades: pd.DataFrame


def load_clean_symbol_dir(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load normalized per-symbol CSVs exported by npb2-validate --export-clean."""
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(data_dir.glob("*.csv")):
        sym = path.stem.upper()
        df = pd.read_csv(path)
        df["open_utc"] = pd.to_datetime(df["open_utc"], utc=True)
        df = df.sort_values("open_utc", kind="stable").set_index("open_utc")
        frames[sym] = df
    if not frames:
        raise ValueError(f"No cleaned symbol CSVs found in {data_dir}")
    if "BTCUSDT" not in frames:
        raise ValueError("BTCUSDT is required as the market-regime anchor.")
    return frames


def _finite(val: object) -> bool:
    return val is not None and isinstance(val, (int, float, np.floating)) and np.isfinite(val)


def _bar_from_row(row: pd.Series) -> MarketBar:
    return MarketBar(
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
    )


def compute_hysteresis_regime(btc_dec: pd.DataFrame, band: float = 0.02) -> pd.Series:
    """Compute causal stateful +/- band hysteresis regime over strictly prior-bar btc_dec.

    - If Cash (False): flip Active only when close > (1 + band) * ema_100.
    - If Active (True): flip Cash only when close < (1 - band) * ema_100.
    - Inside [1 - band, 1 + band]: retain previous state (no-trade deadband).
    Walking from the start of btc_dec carries exact state continuity across split boundaries.
    """
    if band < 0.0:
        raise ValueError("band must be non-negative")
    upper_mult = 1.0 + band
    lower_mult = 1.0 - band
    states: list[bool] = []
    active = False
    for close_val, ema_val in zip(btc_dec["close"], btc_dec["ema_100"]):
        if not (_finite(close_val) and _finite(ema_val)):
            active = False
        else:
            c = float(close_val)
            e = float(ema_val)
            if not active and c > e * upper_mult:
                active = True
            elif active and c < e * lower_mult:
                active = False
        states.append(active)
    return pd.Series(states, index=btc_dec.index, dtype="bool")


def _run_portfolio_rotation(
    strategy_name: str,
    score_col: str,
    symbol_ohlcv: dict[str, pd.DataFrame],
    decisions: dict[str, pd.DataFrame],
    eval_dates: pd.DatetimeIndex,
    cost_model: CostModel,
    cfg: StrategyConfig,
    initial_capital: float,
    split_name: str,
) -> SimulationResult:
    cash = float(initial_capital)
    positions: dict[str, Position] = {}
    entry_dates: dict[str, pd.Timestamp] = {}
    last_known_close: dict[str, float] = {}
    trades: list[dict] = []
    snapshots: list[dict] = []

    btc_dec = decisions["BTCUSDT"]

    for ts in eval_dates:
        btc_active = False
        if ts in btc_dec.index:
            brow = btc_dec.loc[ts]
            if _finite(brow["close"]) and _finite(brow["ema_100"]):
                btc_active = float(brow["close"]) > float(brow["ema_100"])

        bars_today: dict[str, MarketBar] = {}
        for sym, df in symbol_ohlcv.items():
            if ts in df.index:
                bars_today[sym] = _bar_from_row(df.loc[ts])

        for sym in list(positions.keys()):
            if sym not in bars_today:
                continue
            bar = bars_today[sym]
            pos = positions[sym]
            qvol_prev = (
                float(decisions[sym].loc[ts, "med_qvol_30"])
                if (ts in decisions[sym].index and _finite(decisions[sym].loc[ts, "med_qvol_30"]))
                else None
            )
            rates = cost_model.rates_for(sym, qvol_prev)

            stop_px = stop_fill_price(bar, pos.stop_price)
            exit_reason: str | None = None
            raw_exit_px: float | None = None

            if stop_px is not None:
                exit_reason = "stop"
                raw_exit_px = stop_px
            elif not btc_active:
                exit_reason = "regime_off"
                raw_exit_px = bar.open

            if exit_reason is not None and raw_exit_px is not None:
                fill = sell_fill(
                    pos.quantity,
                    raw_exit_px,
                    rates.fee_rate,
                    rates.slippage_rate,
                    exit_reason,
                    rates.half_spread_rate,
                )
                cash = apply_sell_to_cash(cash, fill)
                trades.append({
                    "timestamp": ts,
                    "symbol": sym,
                    "side": "SELL",
                    "reason": fill.reason,
                    "quantity": fill.quantity,
                    "raw_price": fill.raw_price,
                    "fill_price": fill.price,
                    "notional": fill.quantity * fill.price,
                    "fee": fill.fee,
                    "spread_cost": fill.spread_cost,
                    "slippage_cost": fill.slippage_cost,
                    "tier": rates.tier_name,
                })
                del positions[sym]
                del entry_dates[sym]

        if btc_active and ts.weekday() == 0:
            eligible: list[tuple[float, str]] = []
            for sym, dec_df in decisions.items():
                if sym not in bars_today or ts not in dec_df.index:
                    continue
                row = dec_df.loc[ts]
                c_prev = row["close"]
                ema_prev = row["ema_100"]
                atr_prev = row["atr_14"]
                qvol_prev = row["med_qvol_30"]
                score_prev = row[score_col]
                if not all(_finite(x) for x in (c_prev, ema_prev, atr_prev, qvol_prev, score_prev)):
                    continue
                if (
                    float(c_prev) > float(ema_prev)
                    and float(score_prev) > 0.0
                    and float(qvol_prev) > cfg.min_median_qvol_usd
                    and float(atr_prev) > 0.0
                ):
                    eligible.append((float(score_prev), sym))

            eligible.sort(key=lambda item: (-item[0], item[1]))
            top_symbols = [sym for _, sym in eligible[: cfg.max_positions]]
            top_set = set(top_symbols)

            for sym in list(positions.keys()):
                if sym in top_set or sym not in bars_today:
                    continue
                held_days = (ts - entry_dates[sym]).days
                if held_days < cfg.min_hold_days:
                    continue
                bar = bars_today[sym]
                pos = positions[sym]
                qvol_prev = (
                    float(decisions[sym].loc[ts, "med_qvol_30"])
                    if (ts in decisions[sym].index and _finite(decisions[sym].loc[ts, "med_qvol_30"]))
                    else None
                )
                rates = cost_model.rates_for(sym, qvol_prev)
                fill = sell_fill(
                    pos.quantity,
                    bar.open,
                    rates.fee_rate,
                    rates.slippage_rate,
                    "rebalance_exit",
                    rates.half_spread_rate,
                )
                cash = apply_sell_to_cash(cash, fill)
                trades.append({
                    "timestamp": ts,
                    "symbol": sym,
                    "side": "SELL",
                    "reason": fill.reason,
                    "quantity": fill.quantity,
                    "raw_price": fill.raw_price,
                    "fill_price": fill.price,
                    "notional": fill.quantity * fill.price,
                    "fee": fill.fee,
                    "spread_cost": fill.spread_cost,
                    "slippage_cost": fill.slippage_cost,
                    "tier": rates.tier_name,
                })
                del positions[sym]
                del entry_dates[sym]

            prior_invested = 0.0
            for sym, pos in positions.items():
                px_ref = (
                    float(decisions[sym].loc[ts, "close"])
                    if (ts in decisions[sym].index and _finite(decisions[sym].loc[ts, "close"]))
                    else last_known_close.get(sym, pos.entry_price)
                )
                prior_invested += pos.quantity * px_ref
            equity_prior = cash + prior_invested

            for sym in top_symbols:
                if len(positions) >= cfg.max_positions:
                    break
                if sym in positions or sym not in bars_today:
                    continue
                row = decisions[sym].loc[ts]
                c_prev = float(row["close"])
                atr_prev = float(row["atr_14"])
                qvol_prev = float(row["med_qvol_30"])
                bar = bars_today[sym]
                rates = cost_model.rates_for(sym, qvol_prev)

                stop_pct = (cfg.stop_atr_mult * atr_prev) / c_prev
                if stop_pct <= 0.0:
                    continue
                risk_notional = (cfg.risk_per_position * equity_prior) / stop_pct
                cap_notional = cfg.max_asset_weight * equity_prior
                target_notional = min(risk_notional, cap_notional)

                raw_qty = target_notional / c_prev
                unit_cash_cost = (
                    bar.open * (1.0 + rates.adverse_price_rate) * (1.0 + rates.fee_rate)
                )
                max_cash_qty = cash / unit_cash_cost if unit_cash_cost > 0 else 0.0
                qty = min(raw_qty, max_cash_qty)
                if qty * bar.open < 1.0:
                    continue

                fill = buy_fill(
                    qty,
                    bar.open,
                    rates.fee_rate,
                    rates.slippage_rate,
                    "entry",
                    rates.half_spread_rate,
                )
                cash = apply_buy_to_cash(cash, fill)
                stop_price = max(0.0, fill.price - cfg.stop_atr_mult * atr_prev)
                trades.append({
                    "timestamp": ts,
                    "symbol": sym,
                    "side": "BUY",
                    "reason": fill.reason,
                    "quantity": fill.quantity,
                    "raw_price": fill.raw_price,
                    "fill_price": fill.price,
                    "notional": fill.quantity * fill.price,
                    "fee": fill.fee,
                    "spread_cost": fill.spread_cost,
                    "slippage_cost": fill.slippage_cost,
                    "tier": rates.tier_name,
                })

                if bar.low <= stop_price:
                    sfill = sell_fill(
                        fill.quantity,
                        stop_price,
                        rates.fee_rate,
                        rates.slippage_rate,
                        "same_day_stop",
                        rates.half_spread_rate,
                    )
                    cash = apply_sell_to_cash(cash, sfill)
                    trades.append({
                        "timestamp": ts,
                        "symbol": sym,
                        "side": "SELL",
                        "reason": sfill.reason,
                        "quantity": sfill.quantity,
                        "raw_price": sfill.raw_price,
                        "fill_price": sfill.price,
                        "notional": sfill.quantity * sfill.price,
                        "fee": sfill.fee,
                        "spread_cost": sfill.spread_cost,
                        "slippage_cost": sfill.slippage_cost,
                        "tier": rates.tier_name,
                    })
                else:
                    positions[sym] = Position(
                        quantity=fill.quantity,
                        stop_price=stop_price,
                        entry_timestamp=ts.isoformat(),
                        entry_price=fill.price,
                        symbol=sym,
                    )
                    entry_dates[sym] = ts

        invested = 0.0
        for sym, pos in positions.items():
            if sym in bars_today:
                last_known_close[sym] = bars_today[sym].close
            mark_px = last_known_close.get(sym, pos.entry_price)
            invested += pos.quantity * mark_px

        equity = cash + invested
        exposure = invested / equity if equity > 0 else 0.0
        snapshots.append({
            "timestamp": ts,
            "cash": cash,
            "invested": invested,
            "equity": equity,
            "exposure": exposure,
            "positions": len(positions),
            "btc_regime_active": int(btc_active),
        })

    eq_df = pd.DataFrame(snapshots).set_index("timestamp")
    trades_df = pd.DataFrame(trades)
    summary = compute_metrics(
        strategy=strategy_name,
        split=split_name,
        stress_multiplier=cost_model.stress_multiplier,
        equity_df=eq_df,
        trades_df=trades_df,
        initial_equity=initial_capital,
    )
    return SimulationResult(summary=summary, equity_curve=eq_df, trades=trades_df)


def _run_btc_benchmark(
    mode: str,
    btc_ohlcv: pd.DataFrame,
    btc_dec: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    cost_model: CostModel,
    cfg: StrategyConfig,
    initial_capital: float,
    split_name: str,
    hyst_regime: pd.Series | None = None,
) -> SimulationResult:
    cash = float(initial_capital)
    btc_qty = 0.0
    trades: list[dict] = []
    snapshots: list[dict] = []
    rates = cost_model.rates_for("BTCUSDT", None)

    for idx, ts in enumerate(eval_dates):
        if ts not in btc_ohlcv.index:
            continue
        bar = _bar_from_row(btc_ohlcv.loc[ts])
        drow = btc_dec.loc[ts] if ts in btc_dec.index else None

        if mode == "BTC_Trend_RiskMatched_Hyst2" and hyst_regime is not None:
            btc_active = bool(hyst_regime.loc[ts]) if ts in hyst_regime.index else False
        else:
            btc_active = False
            if drow is not None and _finite(drow["close"]) and _finite(drow["ema_100"]):
                btc_active = float(drow["close"]) > float(drow["ema_100"])

        target_weight: float | None = None
        if mode == "USDT_100":
            target_weight = 0.0
        elif mode == "BTC_BuyHold":
            target_weight = 1.0 if idx == 0 else None
        elif mode == "BTC_Trend_100":
            target_weight = 1.0 if btc_active else 0.0
        elif mode in ("BTC_Trend_RiskMatched", "BTC_Trend_RiskMatched_Hyst2"):
            if not btc_active:
                target_weight = 0.0
            elif ts.weekday() == 0 or btc_qty == 0.0:
                if (
                    drow is not None
                    and _finite(drow["atr_14"])
                    and _finite(drow["close"])
                    and float(drow["atr_14"]) > 0
                ):
                    stop_pct = (cfg.stop_atr_mult * float(drow["atr_14"])) / float(drow["close"])
                    w = (cfg.max_positions * cfg.risk_per_position) / stop_pct
                    target_weight = min(max(w, 0.0), cfg.risk_matched_max_weight)
        elif mode == "BTC_Trend_VolTarget_12":
            if not btc_active:
                target_weight = 0.0
            elif ts.weekday() == 0 or btc_qty == 0.0:
                if drow is not None and _finite(drow["vol_20_ann"]) and float(drow["vol_20_ann"]) > 0:
                    w = cfg.vol_target_ann / float(drow["vol_20_ann"])
                    target_weight = min(max(w, 0.0), cfg.vol_target_leverage_cap)
        else:
            raise ValueError(f"Unknown benchmark mode: {mode}")

        if target_weight is not None:
            eq_open = cash + btc_qty * bar.open
            desired_notional = target_weight * eq_open
            current_notional = btc_qty * bar.open
            delta = desired_notional - current_notional

            if target_weight == 0.0 and btc_qty > 0.0:
                fill = sell_fill(
                    btc_qty, bar.open, rates.fee_rate, rates.slippage_rate, "regime_off",
                    rates.half_spread_rate,
                )
                cash = apply_sell_to_cash(cash, fill)
                btc_qty = 0.0
                trades.append({
                    "timestamp": ts, "symbol": "BTCUSDT", "side": "SELL",
                    "reason": fill.reason, "quantity": fill.quantity,
                    "raw_price": fill.raw_price, "fill_price": fill.price,
                    "notional": fill.quantity * fill.price, "fee": fill.fee,
                    "spread_cost": fill.spread_cost, "slippage_cost": fill.slippage_cost,
                    "tier": rates.tier_name,
                })
            elif delta > max(10.0, 0.01 * eq_open) and cash > 1.0:
                unit_cost = (
                    bar.open * (1.0 + rates.adverse_price_rate) * (1.0 + rates.fee_rate)
                )
                buy_qty = min(delta / unit_cost, cash / unit_cost)
                if buy_qty * bar.open >= 1.0:
                    fill = buy_fill(
                        buy_qty, bar.open, rates.fee_rate, rates.slippage_rate, "rebalance_buy",
                        rates.half_spread_rate,
                    )
                    cash = apply_buy_to_cash(cash, fill)
                    btc_qty += fill.quantity
                    trades.append({
                        "timestamp": ts, "symbol": "BTCUSDT", "side": "BUY",
                        "reason": fill.reason, "quantity": fill.quantity,
                        "raw_price": fill.raw_price, "fill_price": fill.price,
                        "notional": fill.quantity * fill.price, "fee": fill.fee,
                        "spread_cost": fill.spread_cost, "slippage_cost": fill.slippage_cost,
                        "tier": rates.tier_name,
                    })
            elif delta < -max(10.0, 0.01 * eq_open) and btc_qty > 0.0:
                sell_qty = min(abs(delta) / bar.open, btc_qty)
                if sell_qty * bar.open >= 1.0:
                    fill = sell_fill(
                        sell_qty, bar.open, rates.fee_rate, rates.slippage_rate, "rebalance_trim",
                        rates.half_spread_rate,
                    )
                    cash = apply_sell_to_cash(cash, fill)
                    btc_qty -= fill.quantity
                    trades.append({
                        "timestamp": ts, "symbol": "BTCUSDT", "side": "SELL",
                        "reason": fill.reason, "quantity": fill.quantity,
                        "raw_price": fill.raw_price, "fill_price": fill.price,
                        "notional": fill.quantity * fill.price, "fee": fill.fee,
                        "spread_cost": fill.spread_cost, "slippage_cost": fill.slippage_cost,
                        "tier": rates.tier_name,
                    })

        invested = btc_qty * bar.close
        equity = cash + invested
        exposure = invested / equity if equity > 0 else 0.0
        snapshots.append({
            "timestamp": ts,
            "cash": cash,
            "invested": invested,
            "equity": equity,
            "exposure": exposure,
            "positions": 1 if btc_qty > 0 else 0,
            "btc_regime_active": int(btc_active),
        })

    eq_df = pd.DataFrame(snapshots).set_index("timestamp")
    trades_df = pd.DataFrame(trades)
    summary = compute_metrics(
        strategy=mode,
        split=split_name,
        stress_multiplier=cost_model.stress_multiplier,
        equity_df=eq_df,
        trades_df=trades_df,
        initial_equity=initial_capital,
    )
    return SimulationResult(summary=summary, equity_curve=eq_df, trades=trades_df)


def run_benchmark_suite(
    symbol_ohlcv: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    cost_model: CostModel | None = None,
    cfg: StrategyConfig | None = None,
    initial_capital: float = 10_000.0,
    split_name: str = "dev",
) -> dict[str, SimulationResult]:
    """Run all frozen strategies/benchmarks (including Path 2 Hyst2) on identical data."""
    cost_model = cost_model or CostModel.default()
    cfg = cfg or StrategyConfig()

    decisions = build_decision_frames(symbol_ohlcv)
    hyst_regime = compute_hysteresis_regime(decisions["BTCUSDT"], band=cfg.hysteresis_band)

    btc_index = symbol_ohlcv["BTCUSDT"].index
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC")
    eval_dates = btc_index[(btc_index >= start_ts) & (btc_index <= end_ts)]
    if eval_dates.empty:
        raise ValueError(f"No BTCUSDT bars in evaluation window {start_date}..{end_date}")

    results: dict[str, SimulationResult] = {}
    for bench in (
        "USDT_100",
        "BTC_BuyHold",
        "BTC_Trend_100",
        "BTC_Trend_RiskMatched",
        "BTC_Trend_RiskMatched_Hyst2",
        "BTC_Trend_VolTarget_12",
    ):
        results[bench] = _run_btc_benchmark(
            mode=bench,
            btc_ohlcv=symbol_ohlcv["BTCUSDT"],
            btc_dec=decisions["BTCUSDT"],
            eval_dates=eval_dates,
            cost_model=cost_model,
            cfg=cfg,
            initial_capital=initial_capital,
            split_name=split_name,
            hyst_regime=hyst_regime,
        )

    results["M1_90d_TSM"] = _run_portfolio_rotation(
        strategy_name="M1_90d_TSM",
        score_col="score_m1",
        symbol_ohlcv=symbol_ohlcv,
        decisions=decisions,
        eval_dates=eval_dates,
        cost_model=cost_model,
        cfg=cfg,
        initial_capital=initial_capital,
        split_name=split_name,
    )
    results["NPB2a_Core"] = _run_portfolio_rotation(
        strategy_name="NPB2a_Core",
        score_col="score_npb2a",
        symbol_ohlcv=symbol_ohlcv,
        decisions=decisions,
        eval_dates=eval_dates,
        cost_model=cost_model,
        cfg=cfg,
        initial_capital=initial_capital,
        split_name=split_name,
    )
    return results
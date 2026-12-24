from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from npb2.costs import CostModel
from npb2.execution import (
    MarketBar,
    apply_buy_to_cash,
    apply_sell_to_cash,
    buy_fill,
    sell_fill,
)
from npb2.metrics import PerformanceSummary, compute_metrics, format_markdown_table
from npb2.signals import compute_asset_indicators, decision_frame_from_completed_indicators
from npb2.simulator import compute_hysteresis_regime
from npb2.core_strategy import (
    SleeveSpec,
    compute_core_indicators,
    compute_hysteresis_regime,
    compute_target_weight,
    is_finite as _finite,
)

# PAXGUSDT listed on Binance Spot on 2020-08-28 -> 2021-03-01 guarantees full 180d warmup
DUAL_SPLITS: dict[str, tuple[str, str]] = {
    "dev_gold": ("2021-03-01", "2023-12-31"),
    "oos": ("2024-01-01", "2025-12-31"),
    "lockbox": ("2026-01-01", "2026-12-31"),
    "full": ("2021-03-01", "2026-12-31"),
}


@dataclass
class DualSimulationResult:
    summary: PerformanceSummary
    equity_curve: pd.DataFrame
    trades: pd.DataFrame


def _load_symbol_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cleaned symbol CSV: {path}. "
            "Run npb2-download and npb2-validate --export-clean data/processed/symbols first."
        )
    df = pd.read_csv(path)
    df["open_utc"] = pd.to_datetime(df["open_utc"], utc=True)
    return df.sort_values("open_utc", kind="stable").set_index("open_utc")


def _bar_from_row(row: pd.Series) -> MarketBar:
    return MarketBar(
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
    )


def simulate_multi_sleeve_hyst(
    strategy_name: str,
    sleeves: list[SleeveSpec],
    ohlcv_map: dict[str, pd.DataFrame],
    decisions_map: dict[str, pd.DataFrame],
    regimes_map: dict[str, pd.Series],
    eval_dates: pd.DatetimeIndex,
    cost_model: CostModel,
    initial_capital: float = 10_000.0,
    split_name: str = "full",
    buy_and_hold_symbol: str | None = None,
) -> DualSimulationResult:
    """Zero-lookahead bar-by-bar simulator for 1 or 2 independent hysteresis sleeves.

    - Each sleeve evaluates its OWN EMA(100) +/- 2% regime independently from t-1.
    - All sells execute before buys at Open[t] so freed cash settles cleanly.
    - Total spot weight is strictly capped <= 1.0 (sum of sleeve max_weights <= 1.0).
    """
    if sum(s.max_weight for s in sleeves) > 1.0 + 1e-9:
        raise ValueError(
            "Sum of sleeve max_weights must not exceed 1.0 (spot only, 0x leverage).")

    cash = float(initial_capital)
    qtys: dict[str, float] = {s.symbol: 0.0 for s in sleeves}
    if buy_and_hold_symbol is not None:
        qtys[buy_and_hold_symbol] = 0.0
    last_close: dict[str, float] = {}
    trades: list[dict] = []
    snapshots: list[dict] = []

    for idx, ts in enumerate(eval_dates):
        bars_today: dict[str, MarketBar] = {}
        for sym, df in ohlcv_map.items():
            if ts in df.index:
                bars_today[sym] = _bar_from_row(df.loc[ts])

        open_invested = sum(
            qty *
            (bars_today[sym].open if sym in bars_today else last_close.get(
                sym, 0.0))
            for sym, qty in qtys.items()
        )
        eq_open = cash + open_invested

        if buy_and_hold_symbol is not None:
            sym = buy_and_hold_symbol
            if idx == 0 and sym in bars_today and cash > 1.0:
                bar = bars_today[sym]
                qvol_prev = (
                    float(decisions_map[sym].loc[ts, "med_qvol_30"])
                    if (
                        ts in decisions_map[sym].index
                        and _finite(decisions_map[sym].loc[ts, "med_qvol_30"])
                    )
                    else None
                )
                rates = cost_model.rates_for(sym, qvol_prev)
                unit_cost = bar.open * \
                    (1.0 + rates.adverse_price_rate) * (1.0 + rates.fee_rate)
                buy_qty = cash / unit_cost
                fill = buy_fill(
                    buy_qty, bar.open, rates.fee_rate, rates.slippage_rate, "buy_hold",
                    rates.half_spread_rate,
                )
                cash = apply_buy_to_cash(cash, fill)
                qtys[sym] = fill.quantity
                trades.append({
                    "timestamp": ts, "symbol": sym, "side": "BUY", "reason": fill.reason,
                    "quantity": fill.quantity, "raw_price": fill.raw_price, "fill_price": fill.price,
                    "notional": fill.quantity * fill.price, "fee": fill.fee,
                    "spread_cost": fill.spread_cost, "slippage_cost": fill.slippage_cost,
                    "tier": rates.tier_name,
                })
        else:
            desired_weights: dict[str, float | None] = {}
            for sl in sleeves:
                sym = sl.symbol
                if sym not in bars_today:
                    desired_weights[sym] = None
                    continue
                reg = regimes_map[sym]
                active = bool(reg.loc[ts]) if ts in reg.index else False
                if not active:
                    desired_weights[sym] = 0.0
                elif ts.weekday() == 0 or qtys[sym] <= 1e-12:
                    dec_df = decisions_map[sym]
                    drow = dec_df.loc[ts] if ts in dec_df.index else None
                    if (
                        drow is not None
                        and _finite(drow["atr_14"])
                        and _finite(drow["close"])
                        and float(drow["atr_14"]) > 0.0
                    ):
                        desired_weights[sym] = compute_target_weight(
                            close=float(drow["close"]),
                            atr_14=float(drow["atr_14"]),
                            risk_budget=sl.risk_budget,
                            stop_atr_mult=sl.stop_atr_mult,
                            max_weight=sl.max_weight,
                        )
                    else:
                        desired_weights[sym] = None
                else:
                    desired_weights[sym] = None

            # Pass 1: Execute ALL sells / trims first so freed cash settles before buys
            for sl in sleeves:
                sym = sl.symbol
                tw = desired_weights[sym]
                if tw is None or sym not in bars_today or qtys[sym] <= 1e-12:
                    continue
                bar = bars_today[sym]
                dec_df = decisions_map[sym]
                qvol_prev = (
                    float(dec_df.loc[ts, "med_qvol_30"])
                    if (ts in dec_df.index and _finite(dec_df.loc[ts, "med_qvol_30"]))
                    else None
                )
                rates = cost_model.rates_for(sym, qvol_prev)
                cur_notional = qtys[sym] * bar.open
                des_notional = tw * eq_open
                delta = des_notional - cur_notional

                if tw == 0.0:
                    fill = sell_fill(
                        qtys[sym], bar.open, rates.fee_rate, rates.slippage_rate, "regime_off",
                        rates.half_spread_rate,
                    )
                    cash = apply_sell_to_cash(cash, fill)
                    qtys[sym] = 0.0
                    trades.append({
                        "timestamp": ts, "symbol": sym, "side": "SELL", "reason": fill.reason,
                        "quantity": fill.quantity, "raw_price": fill.raw_price,
                        "fill_price": fill.price, "notional": fill.quantity * fill.price,
                        "fee": fill.fee, "spread_cost": fill.spread_cost,
                        "slippage_cost": fill.slippage_cost, "tier": rates.tier_name,
                    })
                elif delta < -max(10.0, sl.rebalance_band_pct * eq_open):
                    sell_qty = min(abs(delta) / bar.open, qtys[sym])
                    if sell_qty * bar.open >= 1.0:
                        fill = sell_fill(
                            sell_qty, bar.open, rates.fee_rate, rates.slippage_rate,
                            "rebalance_trim", rates.half_spread_rate,
                        )
                        cash = apply_sell_to_cash(cash, fill)
                        qtys[sym] -= fill.quantity
                        trades.append({
                            "timestamp": ts, "symbol": sym, "side": "SELL", "reason": fill.reason,
                            "quantity": fill.quantity, "raw_price": fill.raw_price,
                            "fill_price": fill.price, "notional": fill.quantity * fill.price,
                            "fee": fill.fee, "spread_cost": fill.spread_cost,
                            "slippage_cost": fill.slippage_cost, "tier": rates.tier_name,
                        })

            # Pass 2: Execute ALL buys / adds strictly bounded by settled cash
            for sl in sleeves:
                sym = sl.symbol
                tw = desired_weights[sym]
                if tw is None or tw <= 0.0 or sym not in bars_today or cash <= 1.0:
                    continue
                bar = bars_today[sym]
                dec_df = decisions_map[sym]
                qvol_prev = (
                    float(dec_df.loc[ts, "med_qvol_30"])
                    if (ts in dec_df.index and _finite(dec_df.loc[ts, "med_qvol_30"]))
                    else None
                )
                rates = cost_model.rates_for(sym, qvol_prev)
                cur_notional = qtys[sym] * bar.open
                des_notional = tw * eq_open
                delta = des_notional - cur_notional

                if delta > max(10.0, sl.rebalance_band_pct * eq_open):
                    unit_cost = bar.open * \
                        (1.0 + rates.adverse_price_rate) * (1.0 + rates.fee_rate)
                    buy_qty = min(delta / unit_cost, cash / unit_cost)
                    if buy_qty * bar.open >= 1.0:
                        reason = "entry" if qtys[sym] <= 1e-12 else "rebalance_buy"
                        fill = buy_fill(
                            buy_qty, bar.open, rates.fee_rate, rates.slippage_rate, reason,
                            rates.half_spread_rate,
                        )
                        cash = apply_buy_to_cash(cash, fill)
                        qtys[sym] += fill.quantity
                        trades.append({
                            "timestamp": ts, "symbol": sym, "side": "BUY", "reason": fill.reason,
                            "quantity": fill.quantity, "raw_price": fill.raw_price,
                            "fill_price": fill.price, "notional": fill.quantity * fill.price,
                            "fee": fill.fee, "spread_cost": fill.spread_cost,
                            "slippage_cost": fill.slippage_cost, "tier": rates.tier_name,
                        })

        invested = 0.0
        sleeve_vals: dict[str, float] = {}
        for sym, qty in qtys.items():
            if sym in bars_today:
                last_close[sym] = bars_today[sym].close
            val = qty * last_close.get(sym, 0.0)
            sleeve_vals[sym] = val
            invested += val

        equity = cash + invested
        exposure = invested / equity if equity > 0 else 0.0
        snap = {
            "timestamp": ts,
            "cash": cash,
            "invested": invested,
            "equity": equity,
            "exposure": exposure,
        }
        for sym, val in sleeve_vals.items():
            snap[f"weight_{sym}"] = val / equity if equity > 0 else 0.0
        snapshots.append(snap)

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
    return DualSimulationResult(summary=summary, equity_curve=eq_df, trades=trades_df)


def run_dual_suite(
    btc_df: pd.DataFrame,
    paxg_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    cost_model: CostModel | None = None,
    btc_risk_budget: float = 0.04,
    btc_max_weight: float = 0.60,
    paxg_risk_budget: float = 0.02,
    paxg_max_weight: float = 0.40,
    initial_capital: float = 10_000.0,
    split_name: str = "full",
) -> tuple[dict[str, DualSimulationResult], dict]:
    cost_model = cost_model or CostModel.default()
    ohlcv_map = {"BTCUSDT": btc_df, "PAXGUSDT": paxg_df}
    decisions_map = {
        sym: decision_frame_from_completed_indicators(
            compute_core_indicators(df))
        for sym, df in ohlcv_map.items()
    }
    regimes_map = {
        sym: compute_hysteresis_regime(dec_df, band=0.02)
        for sym, dec_df in decisions_map.items()
    }

    common_idx = btc_df.index.intersection(paxg_df.index)
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC")
    eval_dates = common_idx[(common_idx >= start_ts) & (common_idx <= end_ts)]
    if eval_dates.empty:
        raise ValueError(
            f"No overlapping BTCUSDT/PAXGUSDT bars in {start_date}..{end_date}")

    btc_sl = SleeveSpec("BTCUSDT", btc_risk_budget, btc_max_weight)
    paxg_sl = SleeveSpec("PAXGUSDT", paxg_risk_budget, paxg_max_weight)

    results: dict[str, DualSimulationResult] = {
        "USDT_100": simulate_multi_sleeve_hyst(
            "USDT_100", [], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name,
        ),
        "BTC_BuyHold": simulate_multi_sleeve_hyst(
            "BTC_BuyHold", [], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name, buy_and_hold_symbol="BTCUSDT",
        ),
        "PAXG_BuyHold": simulate_multi_sleeve_hyst(
            "PAXG_BuyHold", [], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name, buy_and_hold_symbol="PAXGUSDT",
        ),
        "BTC_Only_Hyst2": simulate_multi_sleeve_hyst(
            "BTC_Only_Hyst2", [btc_sl], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name,
        ),
        "PAXG_Only_Hyst2": simulate_multi_sleeve_hyst(
            "PAXG_Only_Hyst2", [
                paxg_sl], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name,
        ),
        "Dual_BTC_PAXG_Hyst2": simulate_multi_sleeve_hyst(
            "Dual_BTC_PAXG_Hyst2", [
                btc_sl, paxg_sl], ohlcv_map, decisions_map, regimes_map,
            eval_dates, cost_model, initial_capital, split_name,
        ),
    }

    btc_r = btc_df["close"].pct_change().reindex(eval_dates).dropna()
    paxg_r = paxg_df["close"].pct_change().reindex(btc_r.index).dropna()
    aligned = pd.concat(
        [btc_r.rename("btc"), paxg_r.rename("paxg")], axis=1).dropna()
    corr_all = float(aligned["btc"].corr(aligned["paxg"]))
    crash_days = aligned[aligned["btc"] <= -0.05]
    corr_crash = (
        float(crash_days["btc"].corr(crash_days["paxg"])) if len(
            crash_days) >= 3 else float("nan")
    )

    btc_act = regimes_map["BTCUSDT"].reindex(eval_dates).fillna(False)
    paxg_act = regimes_map["PAXGUSDT"].reindex(eval_dates).fillna(False)
    diagnostics = {
        "corr_all_days": corr_all,
        "corr_btc_crash_days_lt_neg5pct": corr_crash,
        "btc_crash_day_count": int(len(crash_days)),
        "pct_days_btc_active": float(btc_act.mean() * 100.0),
        "pct_days_paxg_active": float(paxg_act.mean() * 100.0),
        "pct_days_paxg_active_while_btc_cash": float((paxg_act & ~btc_act).mean() * 100.0),
        "pct_days_either_active": float((btc_act | paxg_act).mean() * 100.0),
        "pct_days_both_cash": float((~btc_act & ~paxg_act).mean() * 100.0),
    }
    return results, diagnostics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Backtest independent 2-sleeve Spot Trend Portfolio: BTCUSDT (60% cap) + PAXGUSDT (40% cap)."
    )
    parser.add_argument("--data-dir", type=Path,
                        default=Path("data/processed/symbols"))
    parser.add_argument("--costs-config", type=Path,
                        default=Path("config/costs.json"))
    parser.add_argument(
        "--split",
        choices=list(DUAL_SPLITS.keys()),
        default="full",
        help="Evaluation split (default: full = 2021-03-01 to latest).",
    )
    parser.add_argument("--btc-risk-budget", type=float, default=0.04)
    parser.add_argument("--btc-max-weight", type=float, default=0.60)
    parser.add_argument("--paxg-risk-budget", type=float, default=0.02)
    parser.add_argument("--paxg-max-weight", type=float, default=0.40)
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/dual_btc_paxg"))
    args = parser.parse_args(argv)

    start_date, end_date = DUAL_SPLITS[args.split]
    btc_df = _load_symbol_csv(args.data_dir / "BTCUSDT.csv")
    paxg_df = _load_symbol_csv(args.data_dir / "PAXGUSDT.csv")

    ccfg = json.loads(args.costs_config.read_text(encoding="utf-8"))
    multipliers = [float(x) for x in ccfg["sensitivity"]
                   ["spread_slippage_multipliers"]]
    base_cost = CostModel.from_json(args.costs_config, stress_multiplier=1.0)

    all_summaries: list[PerformanceSummary] = []
    base_results = None
    diagnostics: dict = {}

    for mult in multipliers:
        res, diag = run_dual_suite(
            btc_df=btc_df,
            paxg_df=paxg_df,
            start_date=start_date,
            end_date=end_date,
            cost_model=base_cost.with_stress(mult),
            btc_risk_budget=args.btc_risk_budget,
            btc_max_weight=args.btc_max_weight,
            paxg_risk_budget=args.paxg_risk_budget,
            paxg_max_weight=args.paxg_max_weight,
            initial_capital=args.initial_capital,
            split_name=args.split,
        )
        if abs(mult - 1.0) < 1e-9:
            base_results = res
            diagnostics = diag
        all_summaries.extend(r.summary for r in res.values())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s.to_dict() for s in all_summaries]).to_csv(
        args.output_dir / f"dual_{args.split}_comparison.csv", index=False
    )
    (args.output_dir / f"dual_{args.split}_comparison.json").write_text(
        json.dumps([s.to_dict() for s in all_summaries], indent=2), encoding="utf-8"
    )

    if base_results is not None:
        pd.DataFrame(
            {name: r.equity_curve["equity"]
                for name, r in base_results.items()}
        ).to_csv(args.output_dir / f"dual_{args.split}_equity_curves.csv")
        tframes = []
        for name, r in base_results.items():
            if not r.trades.empty:
                t = r.trades.copy()
                t.insert(0, "strategy", name)
                tframes.append(t)
        if tframes:
            pd.concat(tframes, ignore_index=True).to_csv(
                args.output_dir / f"dual_{args.split}_trades.csv", index=False
            )

    base_sums = [s for s in all_summaries if abs(
        s.stress_multiplier - 1.0) < 1e-9]
    stress_sums = [
        s for s in all_summaries
        if s.strategy in {"BTC_Only_Hyst2", "PAXG_Only_Hyst2", "Dual_BTC_PAXG_Hyst2"}
    ]

    btc_only = base_results["BTC_Only_Hyst2"].summary
    dual = base_results["Dual_BTC_PAXG_Hyst2"].summary
    verdict_lines = [
        "## Diversification & Continuous-Investment Diagnostics",
        f"- Daily Return Correlation (All Days): **{diagnostics['corr_all_days']:+.3f}**",
        f"- Crash-Day Correlation (BTC <= -5%, n={diagnostics['btc_crash_day_count']}): "
        f"**{diagnostics['corr_btc_crash_days_lt_neg5pct']:+.3f}**",
        f"- Days BTC Active: **{diagnostics['pct_days_btc_active']:.1f}%** | "
        f"Days PAXG Active: **{diagnostics['pct_days_paxg_active']:.1f}%**",
        f"- Days PAXG Worked While BTC Was in Cash: "
        f"**{diagnostics['pct_days_paxg_active_while_btc_cash']:.1f}%**",
        f"- Total Days Invested (BTC or Gold): **{diagnostics['pct_days_either_active']:.1f}%** "
        f"(Both Cash: {diagnostics['pct_days_both_cash']:.1f}%)",
        "",
        "## Dual-Sleeve Acceptance Check (`Dual_BTC_PAXG_Hyst2` vs. `BTC_Only_Hyst2`)",
        f"- Sharpe: Dual **{dual.sharpe:.2f}** vs. BTC-Only **{btc_only.sharpe:.2f}** -> "
        f"{'PASS' if dual.sharpe > btc_only.sharpe else 'FAIL'}",
        f"- Calmar: Dual **{dual.calmar:.2f}** vs. BTC-Only **{btc_only.calmar:.2f}** -> "
        f"{'PASS' if dual.calmar > btc_only.calmar else 'FAIL'}",
        f"- MaxDD:  Dual **{dual.max_drawdown*100:.2f}%** vs. BTC-Only **{btc_only.max_drawdown*100:.2f}%**",
    ]

    report_md = "\n\n".join([
        f"# NPB-2 Dual-Sleeve Backtest (`BTC` + `PAXG` Gold) — Split: `{args.split}` ({start_date} to {end_date})",
        f"*Config: BTC RB={args.btc_risk_budget:.2f} / Cap={args.btc_max_weight*100:.0f}% | "
        f"PAXG RB={args.paxg_risk_budget:.2f} / Cap={args.paxg_max_weight*100:.0f}% | 0x Leverage*",
        "## Base Tiered Friction (1.0x)",
        format_markdown_table(base_sums),
        "## Friction Sensitivity Sweep (1.0x / 1.5x / 2.0x)",
        format_markdown_table(stress_sums),
        "\n".join(verdict_lines),
    ])
    report_path = args.output_dir / f"dual_{args.split}_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(report_md)
    print(f"\nSaved dual-sleeve artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()

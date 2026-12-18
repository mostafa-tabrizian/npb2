from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from npb2.costs import CostModel
from npb2.metrics import PerformanceSummary, format_markdown_table
from npb2.simulator import StrategyConfig, load_clean_symbol_dir, run_benchmark_suite


def _gate_verdict(base_results: dict) -> str:
    npb = base_results["NPB2a_Core"].summary
    rm = base_results["BTC_Trend_RiskMatched"].summary
    vt = base_results["BTC_Trend_VolTarget_12"].summary
    m1 = base_results["M1_90d_TSM"].summary

    beats_rm_calmar = npb.calmar > rm.calmar
    beats_vt_calmar = npb.calmar > vt.calmar
    beats_m1_calmar = npb.calmar > m1.calmar
    dd_acceptable = npb.max_drawdown <= max(
        rm.max_drawdown, vt.max_drawdown) * 1.15

    lines = [
        "## Gate 1 Diagnostic — Altcoin Rotation vs. BTC Core (Base 1.0x Friction)",
        f"- NPB2a_Core Calmar ({npb.calmar:.2f}) vs BTC_Trend_RiskMatched ({rm.calmar:.2f}): "
        f"{'PASS' if beats_rm_calmar else 'FAIL'}",
        f"- NPB2a_Core Calmar ({npb.calmar:.2f}) vs BTC_Trend_VolTarget_12 ({vt.calmar:.2f}): "
        f"{'PASS' if beats_vt_calmar else 'FAIL'}",
        f"- NPB2a_Core Calmar ({npb.calmar:.2f}) vs M1_90d_TSM ({m1.calmar:.2f}): "
        f"{'PASS' if beats_m1_calmar else 'FAIL'}",
        f"- Drawdown containment ({npb.max_drawdown * 100:.2f}%): "
        f"{'PASS' if dd_acceptable else 'FAIL'}",
    ]
    if beats_rm_calmar and beats_vt_calmar and dd_acceptable:
        lines.append("\n**Gate 1 Verdict:** CLEARED public-data gate.")
    else:
        lines.append(
            "\n**Gate 1 Verdict:** KILL-SWITCH TRIGGERED. Simplify to BTC trend core."
        )
    return "\n".join(lines)


def _path2_lockbox_verdict(base_results: dict) -> str:
    v1 = base_results["BTC_Trend_RiskMatched"].summary
    v2 = base_results["BTC_Trend_RiskMatched_Hyst2"].summary

    beats_calmar = v2.calmar > v1.calmar
    trade_cut_pct = (1.0 - (v2.trade_count / v1.trade_count)
                     ) * 100.0 if v1.trade_count > 0 else 0.0
    dd_delta_pp = (v2.max_drawdown - v1.max_drawdown) * 100.0
    cuts_churn_safely = (
        v1.trade_count > 0
        and v2.trade_count <= v1.trade_count * 0.75
        and v2.max_drawdown <= v1.max_drawdown + 0.01
    )
    adopt_v2 = beats_calmar or cuts_churn_safely

    lines = [
        "## Path 2 Pre-Registered Verdict — v1 (Raw EMA100) vs. v2 (+/- 2% Hysteresis)",
        f"- v1 (`BTC_Trend_RiskMatched`): CAGR {v1.cagr * 100:.2f}% | MaxDD {v1.max_drawdown * 100:.2f}% | "
        f"Calmar {v1.calmar:.2f} | Trades {v1.trade_count} | Friction ${v1.total_friction:,.0f}",
        f"- v2 (`BTC_Trend_RiskMatched_Hyst2`): CAGR {v2.cagr * 100:.2f}% | MaxDD {v2.max_drawdown * 100:.2f}% | "
        f"Calmar {v2.calmar:.2f} | Trades {v2.trade_count} | Friction ${v2.total_friction:,.0f}",
        f"- Criterion A (v2 Calmar > v1 Calmar): {'PASS' if beats_calmar else 'FAIL'}",
        f"- Criterion B (Trade cut {trade_cut_pct:+.1f}% >= 25% AND MaxDD delta {dd_delta_pp:+.2f}pp <= +1.00pp): "
        f"{'PASS' if cuts_churn_safely else 'FAIL'}",
    ]
    if adopt_v2:
        lines.append(
            "\n**Final Selection:** ADOPT **v2 (`BTC_Trend_RiskMatched_Hyst2`)** for live dry-run."
        )
    else:
        lines.append(
            "\n**Final Selection:** KEEP **v1 (`BTC_Trend_RiskMatched`)** and discard v2."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run NPB-2a frozen benchmark suite with lockbox discipline."
    )
    parser.add_argument("--data-dir", type=Path,
                        default=Path("data/processed/symbols"))
    parser.add_argument("--universe-config", type=Path,
                        default=Path("config/universe.json"))
    parser.add_argument("--costs-config", type=Path,
                        default=Path("config/costs.json"))
    parser.add_argument(
        "--split",
        choices=["dev", "oos", "lockbox"],
        default="dev",
        help="Date split from config/universe.json (default: dev = 2019-2023).",
    )
    parser.add_argument(
        "--unlock-lockbox-i-accept-final-test",
        action="store_true",
        help="Required explicit confirmation to access the 2026 lockbox split.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--risk-budget", type=float, default=0.02)
    parser.add_argument("--max-weight", type=float, default=0.60)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.split == "lockbox" and not args.unlock_lockbox_i_accept_final_test:
        print(
            "ERROR: 2026 lockbox is protected by SPEC_FREEZE.md. "
            "Pass --unlock-lockbox-i-accept-final-test ONLY after all prior work is frozen.",
            file=sys.stderr,
        )
        sys.exit(2)

    ucfg = json.loads(args.universe_config.read_text(encoding="utf-8"))
    periods = ucfg["periods"]
    start_date = periods[f"{args.split}_start"]
    end_date = periods[f"{args.split}_end"]

    ccfg = json.loads(args.costs_config.read_text(encoding="utf-8"))
    multipliers = [float(x) for x in ccfg["sensitivity"]
                   ["spread_slippage_multipliers"]]
    base_cost = CostModel.from_json(args.costs_config, stress_multiplier=1.0)

    symbol_ohlcv = load_clean_symbol_dir(args.data_dir)
    all_summaries: list[PerformanceSummary] = []
    base_results = None

    for mult in multipliers:
        cfg = StrategyConfig(
            risk_per_position=args.risk_budget / 4.0,
            risk_matched_max_weight=args.max_weight,
        )

        res = run_benchmark_suite(
            symbol_ohlcv=symbol_ohlcv,
            start_date=start_date,
            end_date=end_date,
            cost_model=base_cost.with_stress(mult),
            cfg=cfg,
            initial_capital=args.initial_capital,
            split_name=args.split,
        )

        if abs(mult - 1.0) < 1e-9:
            base_results = res
        all_summaries.extend(r.summary for r in res.values())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame([s.to_dict() for s in all_summaries])
    summary_df.to_csv(args.output_dir /
                      f"{args.split}_comparison.csv", index=False)
    (args.output_dir / f"{args.split}_comparison.json").write_text(
        json.dumps([s.to_dict() for s in all_summaries], indent=2), encoding="utf-8"
    )

    if base_results is not None:
        eq_curves = pd.DataFrame(
            {name: res.equity_curve["equity"]
                for name, res in base_results.items()}
        )
        eq_curves.to_csv(args.output_dir / f"{args.split}_equity_curves.csv")
        trade_frames = []
        for name, res in base_results.items():
            if not res.trades.empty:
                tdf = res.trades.copy()
                tdf.insert(0, "strategy", name)
                trade_frames.append(tdf)
        if trade_frames:
            pd.concat(trade_frames, ignore_index=True).to_csv(
                args.output_dir / f"{args.split}_trades.csv", index=False
            )

    base_summaries = [s for s in all_summaries if abs(
        s.stress_multiplier - 1.0) < 1e-9]
    stress_summaries = [
        s for s in all_summaries
        if s.strategy in {
            "BTC_Trend_RiskMatched",
            "BTC_Trend_RiskMatched_Hyst2",
            "BTC_Trend_VolTarget_12",
            "NPB2a_Core",
        }
    ]

    sections = [
        f"# NPB-2a Backtest Report — Split: `{args.split}` ({start_date} to {end_date})",
        "## Base Tiered Friction (1.0x)",
        format_markdown_table(base_summaries),
        "## Friction Sensitivity Sweep (1.0x / 1.5x / 2.0x Spread + Slippage)",
        format_markdown_table(stress_summaries),
    ]
    if base_results is not None:
        sections.append(_gate_verdict(base_results))
        sections.append(_path2_lockbox_verdict(base_results))
    sections.append(
        "*`Ret/Exp*` is a secondary capital-efficiency metric only; never evaluate standalone."
    )

    report_md = "\n\n".join(sections)
    report_path = args.output_dir / f"{args.split}_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(report_md)
    print(f"\nSaved reports and artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd

DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class PerformanceSummary:
    strategy: str
    split: str
    stress_multiplier: float
    days: int
    start_utc: str
    end_utc: str
    initial_equity: float
    final_equity: float
    total_return: float
    cagr: float
    max_drawdown: float
    calmar: float
    realized_vol_ann: float
    sharpe: float
    sortino: float
    avg_exposure: float
    time_in_cash: float
    annual_turnover: float
    trade_count: int
    total_fees: float
    total_spread_cost: float
    total_slippage_cost: float
    total_friction: float
    return_per_avg_exposure_secondary: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    strategy: str,
    split: str,
    stress_multiplier: float,
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_equity: float,
) -> PerformanceSummary:
    if equity_df.empty:
        raise ValueError(f"{strategy}: equity curve is empty")

    eq = equity_df["equity"].astype("float64")
    days = len(eq)
    years = max(days / DAYS_PER_YEAR, 1.0 / DAYS_PER_YEAR)
    final_eq = float(eq.iloc[-1])
    total_return = final_eq / initial_equity - 1.0
    cagr = (final_eq / initial_equity) ** (1.0 / years) - \
        1.0 if final_eq > 0 else -1.0

    running_peak = eq.cummax()
    drawdowns = eq / running_peak - 1.0
    max_dd = float(abs(drawdowns.min()))
    calmar = (cagr / max_dd) if max_dd > 1e-12 else (float("inf")
                                                     if cagr > 0 else 0.0)

    daily_ret = eq.pct_change().dropna()
    vol_ann = (
        float(daily_ret.std(ddof=1) * math.sqrt(DAYS_PER_YEAR)
              ) if len(daily_ret) > 1 else 0.0
    )
    mean_ann = float(daily_ret.mean() *
                     DAYS_PER_YEAR) if len(daily_ret) > 0 else 0.0
    sharpe = (mean_ann / vol_ann) if vol_ann > 1e-12 else 0.0

    downside = daily_ret[daily_ret < 0.0]
    if len(downside) > 0:
        downside_dev = math.sqrt(float((downside**2).mean()) * DAYS_PER_YEAR)
        sortino = (mean_ann / downside_dev) if downside_dev > 1e-12 else 0.0
    else:
        sortino = float("inf") if mean_ann > 0 else 0.0

    avg_exposure = float(equity_df["exposure"].mean())
    time_in_cash = float((equity_df["exposure"] <= 1e-6).mean())

    if trades_df.empty:
        trade_count = 0
        total_fees = 0.0
        total_spread = 0.0
        total_slip = 0.0
        traded_notional = 0.0
    else:
        trade_count = int(len(trades_df))
        total_fees = float(trades_df["fee"].sum())
        total_spread = float(trades_df["spread_cost"].sum())
        total_slip = float(trades_df["slippage_cost"].sum())
        traded_notional = float(trades_df["notional"].sum())

    avg_equity = float(eq.mean()) if float(eq.mean()) > 0 else initial_equity
    annual_turnover = (traded_notional / 2.0) / avg_equity / years
    total_friction = total_fees + total_spread + total_slip
    ret_per_exp = (cagr / avg_exposure) if avg_exposure > 1e-6 else 0.0

    return PerformanceSummary(
        strategy=strategy,
        split=split,
        stress_multiplier=stress_multiplier,
        days=days,
        start_utc=str(equity_df.index[0].date()),
        end_utc=str(equity_df.index[-1].date()),
        initial_equity=initial_equity,
        final_equity=final_eq,
        total_return=total_return,
        cagr=cagr,
        max_drawdown=max_dd,
        calmar=calmar,
        realized_vol_ann=vol_ann,
        sharpe=sharpe,
        sortino=sortino,
        avg_exposure=avg_exposure,
        time_in_cash=time_in_cash,
        annual_turnover=annual_turnover,
        trade_count=trade_count,
        total_fees=total_fees,
        total_spread_cost=total_spread,
        total_slippage_cost=total_slip,
        total_friction=total_friction,
        return_per_avg_exposure_secondary=ret_per_exp,
    )


def format_markdown_table(summaries: list[PerformanceSummary]) -> str:
    headers = [
        "Strategy", "Stress", "CAGR", "MaxDD", "Calmar", "Sortino", "Sharpe",
        "Vol", "AvgExp", "Cash%", "Turn/yr", "Trades", "Friction$", "Ret/Exp*",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---", "---:"] + ["---:"]
                          * (len(headers) - 2)) + " |",
    ]
    for s in summaries:
        calmar_str = f"{s.calmar:.2f}" if math.isfinite(s.calmar) else "inf"
        sortino_str = f"{s.sortino:.2f}" if math.isfinite(s.sortino) else "inf"
        row = [
            s.strategy,
            f"{s.stress_multiplier:.1f}x",
            f"{s.cagr * 100:.2f}%",
            f"{s.max_drawdown * 100:.2f}%",
            calmar_str,
            sortino_str,
            f"{s.sharpe:.2f}",
            f"{s.realized_vol_ann * 100:.2f}%",
            f"{s.avg_exposure * 100:.1f}%",
            f"{s.time_in_cash * 100:.1f}%",
            f"{s.annual_turnover:.2f}x",
            str(s.trade_count),
            f"${s.total_friction:,.0f}",
            f"{s.return_per_avg_exposure_secondary * 100:.1f}%",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class MarketBar:
    # Unshifted OHLC tape for the current UTC session.
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class DecisionState:
    # All fields must be computed from completed data through the prior session.
    regime_active: bool
    entry_signal: bool = False
    exit_signal: bool = False
    atr_at_decision: float | None = None


@dataclass
class Position:
    quantity: float
    stop_price: float
    entry_timestamp: str
    entry_price: float = 0.0
    symbol: str = ""


@dataclass(frozen=True)
class Fill:
    quantity: float
    price: float
    fee: float
    reason: str
    raw_price: float = 0.0
    spread_cost: float = 0.0
    slippage_cost: float = 0.0


def stop_fill_price(bar: MarketBar, stop_price: float) -> float | None:
    # Gap-through: fill at open; otherwise intraday breach: fill at stop.
    if bar.open <= stop_price:
        return bar.open
    if bar.low <= stop_price:
        return stop_price
    return None


def buy_fill(
    quantity: float,
    raw_price: float,
    fee_rate: float,
    slippage_rate: float,
    reason: str = "entry",
    half_spread_rate: float = 0.0,
) -> Fill:
    if quantity < 0 or raw_price <= 0:
        raise ValueError("quantity must be non-negative and raw_price positive")
    adverse = half_spread_rate + slippage_rate
    price = raw_price * (1.0 + adverse)
    fee = quantity * price * fee_rate
    spread_cost = quantity * raw_price * half_spread_rate
    slippage_cost = quantity * raw_price * slippage_rate
    return Fill(
        quantity=quantity,
        price=price,
        fee=fee,
        reason=reason,
        raw_price=raw_price,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
    )


def sell_fill(
    quantity: float,
    raw_price: float,
    fee_rate: float,
    slippage_rate: float,
    reason: str,
    half_spread_rate: float = 0.0,
) -> Fill:
    if quantity < 0 or raw_price <= 0:
        raise ValueError("quantity must be non-negative and raw_price positive")
    adverse = half_spread_rate + slippage_rate
    price = raw_price * (1.0 - adverse)
    fee = quantity * price * fee_rate
    spread_cost = quantity * raw_price * half_spread_rate
    slippage_cost = quantity * raw_price * slippage_rate
    return Fill(
        quantity=quantity,
        price=price,
        fee=fee,
        reason=reason,
        raw_price=raw_price,
        spread_cost=spread_cost,
        slippage_cost=slippage_cost,
    )


def apply_buy_to_cash(cash: float, fill: Fill) -> float:
    debit = fill.quantity * fill.price + fill.fee
    if debit > cash + 1e-10:
        raise ValueError("insufficient cash including fees")
    return max(0.0, cash - debit) if abs(cash - debit) <= 1e-10 else cash - debit


def apply_sell_to_cash(cash: float, fill: Fill) -> float:
    return cash + fill.quantity * fill.price - fill.fee


def process_daily_position(
    position: Position,
    decision: DecisionState,
    bar: MarketBar,
    fee_rate: float,
    slippage_rate: float,
    half_spread_rate: float = 0.0,
) -> Fill | None:
    # Stop always wins over regime/signal exits on ambiguous daily bars.
    stop = stop_fill_price(bar, position.stop_price)
    if stop is not None:
        return sell_fill(
            position.quantity, stop, fee_rate, slippage_rate, "stop", half_spread_rate
        )
    if not decision.regime_active:
        return sell_fill(
            position.quantity, bar.open, fee_rate, slippage_rate, "regime_off", half_spread_rate
        )
    if decision.exit_signal:
        return sell_fill(
            position.quantity, bar.open, fee_rate, slippage_rate, "signal_exit", half_spread_rate
        )
    return None


def validate_bar_inputs(
    decisions: Mapping[str, DecisionState],
    bars: Mapping[str, MarketBar],
) -> None:
    if set(decisions) != set(bars):
        raise ValueError("Decision state and market tape must cover the same assets")
    for symbol, bar in bars.items():
        if min(bar.open, bar.high, bar.low, bar.close) <= 0:
            raise ValueError(f"{symbol}: OHLC prices must be positive")
        if bar.high < max(bar.open, bar.low, bar.close):
            raise ValueError(f"{symbol}: invalid high")
        if bar.low > min(bar.open, bar.high, bar.close):
            raise ValueError(f"{symbol}: invalid low")
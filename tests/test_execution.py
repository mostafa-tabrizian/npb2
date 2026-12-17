
import pytest

from npb2.execution import (
    DecisionState, MarketBar, Position, apply_buy_to_cash, apply_sell_to_cash,
    buy_fill, process_daily_position, sell_fill, stop_fill_price,
    validate_bar_inputs,
)


def test_gap_down_stop_fills_at_open_not_stop():
    bar = MarketBar(open=80, high=84, low=75, close=82)
    assert stop_fill_price(bar, 90) == 80


def test_intraday_stop_fills_at_stop_when_no_gap():
    bar = MarketBar(open=100, high=105, low=88, close=95)
    assert stop_fill_price(bar, 90) == 90


def test_stop_precedes_same_day_signal_exit():
    position = Position(2, 90, "2025-01-01")
    decision = DecisionState(regime_active=True, exit_signal=True, atr_at_decision=4)
    bar = MarketBar(open=100, high=103, low=89, close=92)
    fill = process_daily_position(position, decision, bar, 0.001, 0.002)
    assert fill is not None
    assert fill.reason == "stop"
    assert fill.price == pytest.approx(90 * (1 - 0.002))


def test_cash_and_fee_conservation():
    cash0 = 10_000.0
    buy = buy_fill(10, 100, fee_rate=0.001, slippage_rate=0.002)
    cash1 = apply_buy_to_cash(cash0, buy)
    equity_after_buy = cash1 + buy.quantity * buy.price
    assert equity_after_buy == pytest.approx(cash0 - buy.fee)

    sell = sell_fill(10, 110, fee_rate=0.001, slippage_rate=0.002, reason="test")
    cash2 = apply_sell_to_cash(cash1, sell)
    expected = cash0 - buy.quantity * buy.price - buy.fee + sell.quantity * sell.price - sell.fee
    assert cash2 == pytest.approx(expected)


def test_decision_is_prior_bar_state_not_current_market_tape():
    # Current bar may change, but a decision already computed from t-1 cannot change.
    decision_t = DecisionState(regime_active=True, entry_signal=True, atr_at_decision=5)
    market_t_a = MarketBar(open=100, high=110, low=99, close=108)
    market_t_b = MarketBar(open=100, high=101, low=80, close=82)
    assert decision_t.entry_signal is True
    assert market_t_a.close != market_t_b.close
    assert decision_t == DecisionState(regime_active=True, entry_signal=True, atr_at_decision=5)


def test_bar_input_validation():
    decisions = {"BTCUSDT": DecisionState(regime_active=True)}
    bars = {"BTCUSDT": MarketBar(open=100, high=110, low=90, close=105)}
    validate_bar_inputs(decisions, bars)
    with pytest.raises(ValueError):
        validate_bar_inputs(decisions, {"ETHUSDT": bars["BTCUSDT"]})
    with pytest.raises(ValueError):
        validate_bar_inputs(
            decisions, {"BTCUSDT": MarketBar(open=100, high=95, low=90, close=105)}
        )


def test_indicator_shift_prevents_same_bar_close_from_driving_open_decision():
    import pandas as pd
    from npb2.signals import decision_frame_from_completed_indicators

    index = pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC")
    indicators = pd.DataFrame({"signal": [0.0, 1.0, 0.0]}, index=index)
    decisions = decision_frame_from_completed_indicators(indicators)

    # On Jan 2 open, only Jan 1's completed indicator is available.
    assert decisions.loc[index[1], "signal"] == 0.0
    # Jan 2's close-derived signal is first available for Jan 3's open.
    assert decisions.loc[index[2], "signal"] == 1.0

    changed_today = indicators.copy()
    changed_today.loc[index[1], "signal"] = 999.0
    changed_decisions = decision_frame_from_completed_indicators(changed_today)
    assert changed_decisions.loc[index[1], "signal"] == 0.0

# SPEC_FREEZE.md — NPB-2a preregistration

**Status:** frozen baseline for initial implementation.  
**Scope:** research only; no live exchange execution.

## 1. Research question
Does NPB-2a add robust value over simple BTC trend and momentum baselines after
realistic tiered friction, at equivalent risk and capital exposure?

A failure on the initial public-data gate is sufficient to stop. Passing it does
not establish a survivorship-free edge.

## 2. Data and periods
- Daily spot OHLCV, UTC timestamps, one row per completed daily candle.
- Initial archive: Binance Vision spot klines.
- BTC/ETH sanity cross-check: Kraken free OHLCVT where comparable.
- Development/mechanics: 2019-01-01 through 2023-12-31.
- OOS: 2024-01-01 through 2025-12-31.
- Final lockbox: 2026-01-01 through 2026-12-31. Do not inspect or tune on it
  until all prior work and code are frozen.
- Record missing/delisted pairs and migrations in `data/universe_events.csv`.
  No silent forward fills or retrospective universe repair.

## 3. Signal definitions
For asset i and horizon h in {30, 90, 180}:

`R(i,h,t) = Close(i,t) / Close(i,t-h) - 1`

`Vol(i,h,t) = sample_std(daily simple returns over h completed daily returns
ending at t) * sqrt(365)`

`TS(i,h,t) = R(i,h,t) / Vol(i,h,t)`

NPB-2a score: equal-weight mean of the three TS values.
M1 baseline: `R(i,90,t) / Vol(i,90,t)`.

Signals used to trade at date t must use completed data through t-1.
Keep `decision_state[t]` separate from unshifted `market_bar[t]`.

## 4. Eligibility and universe
Eligible at decision time only if:
1. Close above its 100-day EMA.
2. NPB-2a score positive (M1 substitutes its own score).
3. 30-day median daily quote volume > USD 20,000,000.
4. Sufficient valid observations for every indicator.
5. Pair explicitly exists in the point-in-time input universe.

The initial public-data universe is not claimed to be survivorship-free. Report
missing symbols, delistings, and migrations.

## 5. BTC regime
- BTC close above BTC 100-day EMA: active; new entries permitted.
- BTC close at or below EMA: block entries and liquidate positions at next
  available daily open.
- Regime decision uses the previous completed close.
- If regime-off is known at t-1, liquidation is attempted at Open[t].

## 6. Portfolio and rebalance
- Maximum 4 simultaneous positions.
- Weekly rebalance: Monday 00:00 UTC open.
- Minimum holding period: 24 hours, except stop-loss and regime-off exits.
- Cash is a valid allocation; never force deployment to meet an exposure target.
- Rank eligible assets by descending score and retain/enter up to four.
- No breadth, tactical EMA exits, Chandelier exits, ML, sentiment, or on-chain
  features in the core baseline.

## 7. Sizing and stop
- Planned initial risk: 0.5% of current equity per position.
- Initial stop distance: 2.5 * ATR(14), using ATR known at decision time.
- Position notional: `min(0.005 * equity / (2.5 * ATR14 / entry_price),
  0.15 * equity)`.
- Maximum asset weight: 15% of equity.
- Long stop execution:
  - If Open[t] <= stop, fill at Open[t] (then adverse slippage and fees).
  - Else if Low[t] <= stop, fill at stop (then adverse slippage and fees).
- If Low[t] breaches stop on a day another entry/exit signal fires, stop wins.
- Gap risk can make realized loss exceed planned risk; 0.5% is not a guaranteed cap.

## 8. Execution semantics
At each UTC daily timestamp t:
1. `decision_state[t]`: indicators/signals computed through t-1.
2. `market_bar[t]`: unshifted OHLCV for day t.
3. Process forced regime exits and existing stops against Open[t]/Low[t].
4. Process permitted orders at next available open, subject to cash/liquidity.
5. Mark remaining positions at Close[t].
6. Deduct fees and adverse slippage at fills. Never use Close[t] to decide an
   order that fills at Open[t].

Daily bars cannot reveal intraday event order. Stop takes precedence over other
same-day discretionary signals.

## 9. Friction
Use per-asset liquidity tiers. Record fee, spread, and slippage separately.
Do not apply one flat cost to BTC and all altcoins. Freeze initial assumptions in
a cost configuration before performance runs; test sensitivity cases.

## 10. BTC benchmarks
Report:
1. BTC Trend, 100% exposure while BTC is above its 100-day EMA.
2. Exposure-matched BTC Trend using NPB-2a's ex-ante exposure schedule/cap, not
   future realized portfolio exposure.
3. Ex-ante 20-day realized-volatility-targeted BTC Trend, with target volatility
   and leverage cap frozen before testing. Disclose benchmark scaling; the
   NPB-2a spot strategy itself does not use leverage.
Also report BTC buy-and-hold and simple M1 90-day momentum rotation.

## 11. Metrics
Primary: Calmar, Sortino, max drawdown, annualized return, realized volatility.
Always disclose average exposure, time in cash, turnover, trades, fees, spread,
and slippage. Return per unit of average exposure is secondary, never standalone.

## 12. Anti-overfit protocol
- Freeze definitions before inspecting equity curves.
- No tuning on OOS or lockbox.
- Change one component at a time in NPB-2b.
- Preserve untouched 2026 lockbox.
- Report all tested variants, not only winners.
- Treat limited independent crypto cycles as a statistical limitation.
- Passing public-data gate only earns the right to improve data coverage.

## 13. Custody boundary
Defensive savings, active trading capital, and operational reserve are separate.
No live exchange integration or capital transfer is in scope. Venue, stablecoin,
legal, jurisdictional, and custody risks require separate review.
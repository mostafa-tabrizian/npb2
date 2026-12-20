# Graph Report - npb2-research  (2026-12-20)

## Corpus Check
- Corpus is ~13,336 words - fits in a single context window. You may not need a graph.

## Summary
- 223 nodes · 616 edges · 11 communities (9 shown, 2 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 45 edges (avg confidence: 0.89)
- Token cost: 47,191 input · 0 output

## Community Hubs (Navigation)
- Backtest CLI & Cost Model
- Execution & Portfolio Simulator
- Daily Signal & Telegram Notifications
- NPB-2a Spec & Trading Rules
- Kline Data Validator
- Simulator & Dual-Sleeve Tests
- Binance Archive Downloader
- Signal Indicators & Tests
- Graphify Knowledge Graph Workflow
- Project Metadata

## God Nodes (most connected - your core abstractions)
1. `CostModel` - 20 edges
2. `simulate_multi_sleeve_hyst()` - 19 edges
3. `_run_portfolio_rotation()` - 19 edges
4. `_run_btc_benchmark()` - 17 edges
5. `run_benchmark_suite()` - 16 edges
6. `main()` - 15 edges
7. `MarketBar` - 15 edges
8. `run_dual_suite()` - 14 edges
9. `NPB-2a Preregistration (SPEC_FREEZE.md)` - 14 edges
10. `validate_directory()` - 11 edges

## Surprising Connections (you probably didn't know these)
- `npb2-validate CLI` --semantically_similar_to--> `Kline Data Validator`  [INFERRED] [semantically similar]
  README.md → docs/DATA_DICTIONARY.md
- `test_dual_sleeve_invests_in_gold_while_btc_is_in_bear_cash()` --uses--> `CostModel`  [INFERRED]
  tests/test_dual_sleeve.py → src/npb2/costs.py
- `test_cost_model_tiers_and_stress_multiplier()` --uses--> `CostModel`  [INFERRED]
  tests/test_execution.py → src/npb2/costs.py
- `test_full_suite_runs_cleanly_and_never_trades_illiquid_asset()` --uses--> `CostModel`  [INFERRED]
  tests/test_simulator.py → src/npb2/costs.py
- `Graph-First Knowledge Graph Workflow` --references--> `Graphify Skill`  [INFERRED]
  CLAUDE.md → .claude/CLAUDE.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **NPB-2a Execution and Risk Rules** — spec_freeze_decision_state_market_bar, spec_freeze_execution_semantics, spec_freeze_sizing_and_stop, spec_freeze_stop_precedence, spec_freeze_btc_regime [EXTRACTED 1.00]
- **Binance Data Validation and Universe Integrity** — readme_stage_1_validation, readme_npb2_validate, readme_universe_events_csv, docs_data_dictionary_validator, docs_data_dictionary_binance_kline_columns [INFERRED 0.85]
- **Graphify Knowledge Graph Workflow** — _claude_claude_graphify_skill, claude_knowledge_graph_workflow, claude_graphify_cli, claude_graphify_out_wiki, claude_graphify_update [INFERRED 0.85]

## Communities (11 total, 2 thin omitted)

### Community 0 - "Backtest CLI & Cost Model"
Cohesion: 0.11
Nodes (17): _gate_verdict(), main(), _path2_lockbox_verdict(), CostModel, main(), _bar_from_row(), DualSimulationResult, _finite() (+9 more)

### Community 1 - "Execution & Portfolio Simulator"
Cohesion: 0.15
Nodes (26): CostRates, apply_buy_to_cash(), apply_sell_to_cash(), buy_fill(), DecisionState, Fill, MarketBar, Position (+18 more)

### Community 2 - "Daily Signal & Telegram Notifications"
Cohesion: 0.12
Nodes (16): append_dry_run_ledger(), _build_opener(), compute_signal_snapshot(), fetch_closed_binance_daily(), format_telegram_message(), _load_dotenv(), load_local_csv(), main() (+8 more)

### Community 3 - "NPB-2a Spec & Trading Rules"
Cohesion: 0.10
Nodes (30): Binance Vision Spot Kline Columns, Kline Data Validator, Daily Signal and Backtest Runbook, unlock-lockbox-i-accept-final-test Flag, npb2-backtest Command, npb2-dual-signal Command, Binance Vision, npb2-validate CLI (+22 more)

### Community 4 - "Kline Data Validator"
Cohesion: 0.20
Nodes (17): _continuity_stats(), FileReport, _has_header_row(), infer_symbol(), _load_universe_events(), normalize_epoch_to_ms(), read_klines(), sha256_file() (+9 more)

### Community 5 - "Simulator & Dual-Sleeve Tests"
Cohesion: 0.19
Nodes (10): _synth_pair(), test_dual_signal_snapshot_telegram_and_dedup_ledger(), test_dual_sleeve_invests_in_gold_while_btc_is_in_bear_cash(), test_dual_sleeve_zero_lookahead_invariance(), test_cost_model_tiers_and_stress_multiplier(), _make_synthetic_universe(), test_full_suite_runs_cleanly_and_never_trades_illiquid_asset(), test_hysteresis_state_machine_eliminates_deadband_whipsaw() (+2 more)

### Community 6 - "Binance Archive Downloader"
Cohesion: 0.23
Nodes (5): append_manifest(), download_monthly_archive(), _fetch_bytes(), main(), month_range()

### Community 7 - "Signal Indicators & Tests"
Cohesion: 0.27
Nodes (5): build_decision_frames(), compute_asset_indicators(), decision_frame_from_completed_indicators(), test_indicator_shift_prevents_same_bar_close_from_driving_open_decision(), test_horizon_matched_ts_has_comparable_variance_across_30_90_180()

### Community 8 - "Graphify Knowledge Graph Workflow"
Cohesion: 0.40
Nodes (6): Graphify Skill, GRAPH_REPORT.md, Graphify CLI Commands, Graphify Wiki Navigation, graphify update Command, Graph-First Knowledge Graph Workflow

## Knowledge Gaps
- **8 isolated node(s):** `npb2-research`, `Graphify Skill`, `graphify update Command`, `GRAPH_REPORT.md`, `NPB-2a Research Question` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 48 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **2 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CostModel` connect `Backtest CLI & Cost Model` to `Execution & Portfolio Simulator`, `Simulator & Dual-Sleeve Tests`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `CostModel` (e.g. with `main()` and `main()`) actually correct?**
  _`CostModel` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `npb2-research`, `Graphify Skill`, `graphify update Command` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Backtest CLI & Cost Model` be split into smaller, more focused modules?**
  _Cohesion score 0.1091753774680604 - nodes in this community are weakly interconnected._
- **Why does `simulate_multi_sleeve_hyst()` connect `Backtest CLI & Cost Model` to `Execution & Portfolio Simulator`, `Kline Data Validator`?**
  _High betweenness centrality (0.036) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `simulate_multi_sleeve_hyst()` (e.g. with `CostModel` and `.rates_for()`) actually correct?**
  _`simulate_multi_sleeve_hyst()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Should `Daily Signal & Telegram Notifications` be split into smaller, more focused modules?**
  _Cohesion score 0.11931818181818182 - nodes in this community are weakly interconnected._
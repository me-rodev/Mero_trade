# Mero Trade

Quantitative market research, walk-forward AI signal engine, interactive Telegram bot, and risk-managed Deriv MT5 execution platform for:
- **Deriv Synthetic Indices (`H1` / `H4` / `M1`)**: `R_75`, `1HZ75V`, `R_100`, `CRASH500`, `BOOM500`, `stpRNG`
- **Macro Financial & Commodity Markets (`H1` / `H4`)**: Gold (`XAUUSD`), Euro/USD (`EURUSD`), and Nasdaq 100 (`US100`)

## Architecture (v2.00)

- `src/mero_trade/config.py`: Instrument specifications, MT5 symbol aliases, contract/lot specs, spread schedules, `DEFAULT_LIVE_PORTFOLIO`, and non-bypassable risk rules (`max_open_positions=5`, `0.5%` risk/trade, `3%` daily loss limit, `10%` drawdown circuit breaker).
- `scripts/MeroTradeBridgeEA.mq5` (v2.00) & `src/mero_trade/data/mt5_client.py`: Zero-password Deriv MT5 Desktop Bridge supporting:
  - Collision-free per-order queue (`Common/Files/mero_trade/inbox/<ORDER_ID>.csv` & `ack/<ORDER_ID>.csv`) with in-memory order ID deduplication and live ask/bid-relative SL/TP placement
  - Real-time account balance/equity/margin and open position sync (`account_state.csv` & `open_positions.csv`)
  - Periodic automatic `H1` (every 60s) and `H4` (every 300s) bar refresh
- `src/mero_trade/ml/live_scanner.py`: Non-repainting closed-bar `LiveH1Scanner` combining walk-forward ML (`LogisticRegression_L2`, `HistGradientBoosting`, `MLPSequenceNet`, K-Means volatility regimes) with `S1`–`S5` strategies and ATR-scaled stops.
- `src/mero_trade/analytics/randomness.py`: Statistical efficiency and randomness test suite (Ljung-Box $Q(10)$, Lo-MacKinlay $VR(q)$, Wald-Wolfowitz Runs, Hurst Exponent $H$, and Crash/Boom Spike Hazard memorylessness test).
- `src/mero_trade/ml/pipeline.py` & `src/mero_trade/backtest/engine.py`: Leak-free chronological walk-forward ML suite and cost-aware Gross vs Net strategy tournament.
- `src/mero_trade/execution/mt5_adapter.py` & `src/mero_trade/execution/risk.py`: Non-bypassable `RiskManager` and `MT5BrokerAdapter` supporting up to 5 concurrent positions across distinct symbols with live MT5 state reconciliation and Demo-account safety locks.
- `src/mero_trade/notifications/telegram_bot.py` & `telegram_setup.py`: Interactive Telegram Signal Bot & automated `H1` scanner daemon (`/scan`, `/signal`, `/mode [semi|auto|signal]`, `/status`, `/kill` with 2-step confirmation, `/resume`, plus clean signal cards with `[✅ Approve Demo Order]` and `[❌ Reject Signal]`).

## Quick Start

```powershell
# 1. Run all 11 unit test suites
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\test_pipeline.py

# 2. Run Higher-Timeframe (H1) Multi-Asset Audit + MT5 & Telegram Demo Verification
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m mero_trade.cli --timeframe H1 --horizon 4 --bars 3000

# 3. Start the automated H1 AI scanner & Telegram control bot daemon
.\start_bot.ps1
```

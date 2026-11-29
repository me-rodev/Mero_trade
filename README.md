# Mero Trade

Quantitative market research, walk-forward AI signal engine, interactive Telegram bot, and risk-managed Deriv MT5 execution platform for:
- **Deriv Synthetic Indices (`H1` / `H4` / `M1`)**: `R_75`, `1HZ75V`, `R_100`, `CRASH500`, `BOOM500`, `stpRNG`
- **Macro Financial & Commodity Markets (`H1` / `H4`)**: Gold (`XAUUSD`), Euro/USD (`EURUSD`), and Nasdaq 100 (`US100`)

## Architecture (v3.00)

- `src/mero_trade/config.py`: Instrument specs, `USD_CORRELATED_SYMBOLS`, `FINANCIAL_SESSION_HOURS_UTC`, conviction-tiered risk sizing (`0.50%` A+ / `0.25%` Standard, `2.5%` max heat), spread/counter-spike guards, and cooldown defaults.
- `scripts/MeroTradeBridgeEA.mq5` (v3.00) & `src/mero_trade/data/mt5_client.py`: Zero-password Deriv MT5 Desktop Bridge featuring:
  - Per-order queue (`inbox/<ORDER_ID>.csv` & `ack/<ORDER_ID>.csv`) with deduplication and live ask/bid SL/TP placement
  - **Active MT5 Trade Management**: automatic `+1.0R` breakeven move, `+1.3R` trailing stop, and `24h` stalled-trade time-stop
  - Live `symbol_specs.csv` spread/tick-value export, `closed_trades.csv` 60-day history export, and `H1` (60s) / `H4` (300s) bar refresh
- `src/mero_trade/ml/live_scanner.py` & `pipeline.py`: Multi-timeframe **`H4 + H1` scanner** combining `H4` trend context, `26` causal features (including `ADX(14)`, `tick_volume` z-score, wick ratios, swing distances, cyclical UTC session features, `EMA50` slope), validation-calibrated **Triple-Barrier** ensembles (`PlattCalibrator`), and a hard `ROC-AUC >= 0.54` admission gate.
- `src/mero_trade/execution/feedback.py`, `risk.py` & `mt5_adapter.py`: Closed-trade attribution, auto-cooldown after 2 consecutive losses, persisted `risk_state.json`, live spread spike & USD correlation caps, `45m` TTL + `0.5x ATR` drift validation on approval.
- `src/mero_trade/backtest/engine.py`: Execution-matched bar-by-bar SL/TP/BE/trailing simulator alongside cost-aware strategy validation.
- `src/mero_trade/notifications/telegram_bot.py` & `telegram_setup.py`: Interactive Telegram Signal Bot (`/scan`, `/signal`, `/status`, `/performance`, `/reset_cooldown`, `/mode [semi|auto|signal]`, `/kill` 2-step confirmation, `/resume`, automated UTC daily digest).

## Quick Start

```powershell
# 1. Run all 17 unit test suites
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\test_pipeline.py

# 2. Run Higher-Timeframe (H1) Multi-Asset Audit + MT5 & Telegram Demo Verification
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m mero_trade.cli --timeframe H1 --horizon 4 --bars 3000

# 3. Start the automated H1 AI scanner & Telegram control bot daemon
.\start_bot.ps1
```

## 24/7 Cloud VPS Deployment

To run Deriv MT5 (`MeroTradeBridgeEA v3.00`) and the Telegram bot continuously even when your PC is turned off, deploy on a Windows VPS using the bundled watchdog kit (`scripts/vps_watchdog.ps1` and `scripts/install_vps_tasks.ps1`). See [VPS_SETUP.md](VPS_SETUP.md) for full step-by-step instructions.

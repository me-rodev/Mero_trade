# Mero Trade

Quantitative market research, walk-forward AI signal engine, interactive Telegram bot, and risk-managed Deriv MT5 execution platform covering **25 instruments**:
- **Deriv Synthetic Indices (`22` pairs, `H1` / `H4` / `M1`)**: Volatility `10 / 25 / 50 / 75 / 100` (`R_*` & `1HZ*V`), `BOOM300N/500/1000`, `CRASH300N/500/1000`, Step (`stpRNG`), and Jump `10/25/50/75/100` (`JD10..JD100`)
- **Macro Financial & Commodity Markets (`3` pairs, `H1` / `H4`)**: Gold (`XAUUSD`), Euro/USD (`EURUSD`), and Nasdaq 100 (`US100`)

## Architecture (v3.12)

- `src/mero_trade/config.py`: 25 instrument specs (`DEFAULT_LIVE_PORTFOLIO`), `USD_CORRELATED_SYMBOLS`, `FINANCIAL_SESSION_HOURS_UTC`, `max_open_positions=20` (`max_synthetic_open_positions=17`, `max_jump_open_positions=3`), conviction-tiered risk sizing (`0.30%` A+ / `0.18%` Standard, `4.0%` max heat, `4.5%` daily cap), all-Boom/Crash counter-spike guard, and macro news blackout rules.
- `scripts/MeroTradeBridgeEA.mq5` (v3.12) & `src/mero_trade/data/mt5_client.py`: Zero-password Deriv MT5 Desktop Bridge featuring:
  - Bar-change H1/H4 refresh across all 25 symbols (>90% lower disk I/O), live `symbol_specs.csv`, and `closed_trades.csv` 60-day history export
  - **Native Economic Calendar Export**: `economic_calendar.csv` via MQL5 `CalendarValueHistory()` for USD/EUR/GBP/JPY High/Medium releases
  - **Active MT5 Trade Management**: automatic `+1.0R` breakeven move, `+1.3R` trailing stop, `36`-bar weekend-immune stalled time-stop, 3-minute stale inbox expiry, and optional Friday weekend-flatten toggle
- `src/mero_trade/data/news_client.py`: **2-Layer Macro News & Economic Calendar Engine** enforcing `-45m / +30m` High-Impact release blackout windows (MT5 calendar + Faireconomy web fallback) and deterministic RSS macro headline sentiment scoring strictly on financial markets (`XAUUSD`, `EURUSD`, `US100`).
- `src/mero_trade/ml/live_scanner.py` & `pipeline.py`: Multi-timeframe **`H4 + H1` fast-cached scanner** with tail-byte epoch skip, staggered retrains, `26` causal features, validation-calibrated **Triple-Barrier** ensembles (`PlattCalibrator`), and a hard `ROC-AUC >= 0.54` admission gate.
- `src/mero_trade/execution/feedback.py`, `risk.py` & `mt5_adapter.py`: Closed-trade attribution, auto-cooldown after 2 consecutive losses, persisted `risk_state.json`, live spread spike & USD correlation caps, `45m` TTL + `0.5x ATR` drift validation on approval.
- `src/mero_trade/backtest/engine.py`: Execution-matched bar-by-bar SL/TP/BE/trailing simulator alongside cost-aware strategy validation.
- `src/mero_trade/notifications/telegram_bot.py` & `telegram_setup.py`: Interactive Telegram Signal Bot (`/scan` chunked across 4 asset groups, `/news`, `/signal`, `/status`, `/performance`, `/reset_cooldown`, `/mode [semi|auto|signal]`, `/kill` 2-step confirmation, `/resume`, 15m pre-news trade alerts, and UTC daily digest).

## Quick Start

```powershell
# 1. Run all 22 unit test suites
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\test_pipeline.py

# 2. Run Higher-Timeframe (H1) Multi-Asset Audit + MT5 & Telegram Demo Verification
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m mero_trade.cli --timeframe H1 --horizon 4 --bars 3000

# 3. Start the automated H1 AI scanner & Telegram control bot daemon
.\start_bot.ps1
```

## 24/7 Cloud VPS Deployment

To run Deriv MT5 (`MeroTradeBridgeEA v3.00`) and the Telegram bot continuously even when your PC is turned off, deploy on a Windows VPS using the bundled watchdog kit (`scripts/vps_watchdog.ps1` and `scripts/install_vps_tasks.ps1`). See [VPS_SETUP.md](VPS_SETUP.md) for full step-by-step instructions.

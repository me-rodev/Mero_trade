# Mero Trade

Quantitative market research, walk-forward AI signal engine, interactive Telegram bot, and risk-managed Deriv MT5 execution platform supporting **25 instrument specs** with an active **15-market live watchlist**:
- **Deriv Synthetic Indices (`12` active in `DEFAULT_LIVE_PORTFOLIO`, `22` supported specs)**: Volatility `10 / 25 / 50 / 75 / 100` (`R_*` & `1HZ*V`), `BOOM500`, and `BOOM1000` (with Jump, Crash, `BOOM300N`, and `stpRNG` specs retained for historical/manual compatibility)
- **Macro Financial & Commodity Markets (`3` pairs, `H1` / `H4`)**: Gold (`XAUUSD`), Euro/USD (`EURUSD`), and US Tech 100 / Nasdaq 100 (`US100`)

## Architecture (v3.2.0)

- `src/mero_trade/config.py`: `APP_VERSION` (`v3.2.0`), `VERSION_RELEASE_TIMELINE` / `infer_release_version`, isolated `AccountProfile` registry (`demo` 15-market standard profile vs `micro50` `$50` min-lot Volatility profile on `1HZ75V`/`R_50`/`R_10`), 25 supported specs (`ALL_INSTRUMENTS`), `USD_CORRELATED_SYMBOLS`, `FINANCIAL_SESSION_HOURS_UTC` (`07:00–17:00 UTC`), `US100_SESSION_HOURS_UTC` (`12:00–20:00 UTC`), `max_open_positions=20` (`demo`) / `2` (`micro50`), conviction-tiered risk sizing, all-Boom/Crash counter-spike guard, and macro news blackout rules.
- `scripts/MeroTradeBridgeEA.mq5` (v3.13) & `src/mero_trade/data/mt5_client.py`: Zero-password Deriv MT5 Desktop Bridge featuring configurable `InpBridgeFolder` (`mero_trade` or `mero_trade_micro50` for dual-terminal isolation):
  - Bar-change H1/H4 refresh across all 25 symbols (>90% lower disk I/O), live `symbol_specs.csv`, and `closed_trades.csv` 60-day history export
  - **Native Economic Calendar Export**: `economic_calendar.csv` via MQL5 `CalendarValueHistory()` for USD/EUR/GBP/JPY High/Medium releases
  - **Active MT5 Trade Management**: automatic `+1.0R` breakeven move, `+1.3R` trailing stop, `36`-bar weekend-immune stalled time-stop, 3-minute stale inbox expiry, and optional Friday weekend-flatten toggle
- `src/mero_trade/data/news_client.py`: **2-Layer Macro News & Economic Calendar Engine** enforcing `-45m / +30m` High-Impact release blackout windows (MT5 calendar + Faireconomy web fallback) and deterministic RSS macro headline sentiment scoring strictly on financial markets (`XAUUSD`, `EURUSD`, `US100`).
- `src/mero_trade/ml/live_scanner.py` & `pipeline.py`: Multi-timeframe **`H4 + H1` fast-cached scanner** shared identically across profiles with tail-byte epoch skip, live `symbol_specs.csv` spread-aware SL/positive-TP guards, `US100` NY session coverage (`12:00–20:00 UTC`), staggered retrains, `26` causal features, validation-calibrated **Triple-Barrier** ensembles (`PlattCalibrator`), and a hard `ROC-AUC >= 0.54` admission gate.
- `src/mero_trade/execution/feedback.py`, `risk.py` & `mt5_adapter.py`: **Version-tagged closed-trade attribution** across releases, `force_min_lot` & `require_a_plus_only` profile enforcement, strict micro-account SL/heat/drawdown (`-50%`) caps, file-bridge `trade_mode` Demo/Real safety check, Deriv `tick_value`/`contract_size` (`R_75`) lot-sizing sanity guard, `45m` TTL + `0.5x ATR` drift validation on approval.
- `src/mero_trade/backtest/engine.py`: Execution-matched bar-by-bar SL/TP/BE/trailing simulator alongside cost-aware strategy validation.
- `src/mero_trade/notifications/telegram_bot.py` & `telegram_setup.py`: Interactive multi-profile Telegram Signal Bot (`--profile demo|micro50`, `--allow-live`, `--a-plus-only`) with `/scan`, `/news`, `/signal`, `/status`, `/performance [version]`, `/reset_cooldown`, `/mode`, `/kill`, `/resume`, 15m pre-news alerts, and MT5-synced chunked UTC daily digest.

## Quick Start

```powershell
# 1. Run all 25 unit test suites
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe tests\test_pipeline.py

# 2. Run Higher-Timeframe (H1) Multi-Asset Audit + MT5 & Telegram Demo Verification
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m mero_trade.cli --timeframe H1 --horizon 4 --bars 3000

# 3. Start the automated H1 AI scanner & Telegram control bot daemon (Demo Standard)
.\start_bot.ps1

# 4. (Optional) Start isolated Micro $50 Volatility profile alongside Demo (add TELEGRAM_MICRO50_BOT_TOKEN to .env)
.\start_micro50.ps1
```

## 24/7 Cloud VPS Deployment

To run Deriv MT5 (`MeroTradeBridgeEA v3.00`) and the Telegram bot continuously even when your PC is turned off, deploy on a Windows VPS using the bundled watchdog kit (`scripts/vps_watchdog.ps1` and `scripts/install_vps_tasks.ps1`). See [VPS_SETUP.md](VPS_SETUP.md) for full step-by-step instructions.

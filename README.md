# Mero Trade

Quantitative market research, walk-forward AI signal engine, interactive Telegram bot, and risk-managed Deriv MT5 execution platform supporting **29 instrument specs** with a focused **16-market live watchlist**:
- **Macro Financial & Commodity Markets (`7` pairs, `H1` / `H4`)**: Gold (`XAUUSD`), `EURUSD`, `US100`, `USDJPY`, `GBPUSD`, `EURJPY`, and `GBPJPY`
- **Deriv Synthetic Indices (`9` active in `DEFAULT_LIVE_PORTFOLIO`, `22` supported specs)**: Volatility `10 / 25 (1s) / 50 / 75 (1s) / 100` (`R_10`, `1HZ10V`, `1HZ25V`, `R_50`, `1HZ50V`, `1HZ75V`, `R_100`, `1HZ100V`) and `BOOM500`

## Architecture (v3.3.1)

- `src/mero_trade/config.py`: `APP_VERSION` (`v3.3.1`), `VERSION_RELEASE_TIMELINE` / `infer_release_version`, isolated `AccountProfile` registry (`demo` 16-market profile vs `micro50` `$50` min-lot Volatility profile on `1HZ75V`/`R_50`/`R_10`), 29 supported specs (`ALL_INSTRUMENTS`), net-directional `USD_DIRECTIONAL_EXPOSURE` & `JPY_DIRECTIONAL_EXPOSURE` (`max 2` each), session windows (`FINANCIAL 07–17 UTC`, `US100 12–20 UTC`, `JPY 00–17 UTC`), `max_open_positions=20` (`max_synthetic_open_positions=13` reserving all 7 financial slots), `enable_s2_pullback=False`, `require_a_plus_only=False` on Demo, and `ai_only_symbols=("XAUUSD",)` (AI-confirmed `A_PLUS` or `AI_TripleBarrier_H1` setups only on Gold).
- `scripts/MeroTradeBridgeEA.mq5` (v3.14) & `src/mero_trade/data/mt5_client.py`: Zero-password Deriv MT5 Desktop Bridge exporting all **29 symbols** with configurable `InpBridgeFolder` (`mero_trade` or `mero_trade_micro50`), native USD/EUR/GBP/JPY economic calendar export, `+1.0R` BE, `+1.3R` trailing stop, `36`-bar weekend-immune time-stop, and optional Friday weekend-flatten across all 7 financial pairs.
- `src/mero_trade/data/news_client.py`: **2-Layer Macro News & Economic Calendar Engine** enforcing `-45m / +30m` High-Impact release blackout windows and deterministic RSS macro headline sentiment scoring across **USD, EUR, GBP, and JPY** for all 7 financial markets.
- `src/mero_trade/ml/live_scanner.py` & `pipeline.py`: Multi-timeframe **`H4 + H1` fast-cached scanner** shared identically across profiles with `S2_Trend_Pullback` disabled, JPY Asian+London+NY session coverage (`00:00–17:00 UTC`), live `symbol_specs.csv` spread-aware SL/positive-TP guards, `26` causal features, validation-calibrated **Triple-Barrier** ensembles (`PlattCalibrator`), and a hard `ROC-AUC >= 0.54` admission gate.
- `src/mero_trade/execution/feedback.py`, `risk.py` & `mt5_adapter.py`: **Version-tagged closed-trade attribution**, net-USD & net-JPY directional correlation caps, synthetic-scoped `R_75` `contract_size` sizing guard (preserving native USD-converted MT5 `tick_value` on JPY pairs), `force_min_lot` & `require_a_plus_only` profile enforcement, strict micro-account SL/heat/drawdown (`-50%`) caps, and file-bridge `trade_mode` Demo/Real safety check.
- `src/mero_trade/backtest/engine.py`: Execution-matched bar-by-bar SL/TP/BE/trailing simulator alongside cost-aware strategy validation.
- `src/mero_trade/notifications/telegram_bot.py` & `telegram_setup.py`: Interactive multi-profile Telegram Signal Bot (`--profile demo|micro50`, `--allow-live`, `--a-plus-only`) with `/scan`, `/news`, `/signal`, `/status`, `/performance [version]`, `/reset_cooldown`, `/mode`, `/kill`, `/resume`, 15m pre-news alerts, and MT5-synced chunked UTC daily digest.

## Quick Start

```powershell
# 1. Run all 27 unit test suites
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

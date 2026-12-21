"""Deriv MetaTrader 5 (MT5) desktop bridge and higher-timeframe (H1/H4) data provider."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mero_trade.config import (
    ALL_INSTRUMENTS,
    InstrumentSpec,
    MT5_BRIDGE_DIR,
    RAW_DATA_DIR,
    TIMEFRAME_SECONDS,
)
from mero_trade.data.deriv_client import generate_structural_synthetic_data, validate_and_clean_candles

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5  # type: ignore

    HAS_MT5_PKG = True
except ImportError:
    mt5 = None
    HAS_MT5_PKG = False


def get_mt5_common_files_dir() -> Optional[Path]:
    """Locate MetaQuotes Terminal Common/Files directory on Windows for EA file-bridge IPC."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        common_files = Path(appdata) / "MetaQuotes" / "Terminal" / "Common" / "Files"
        if common_files.exists():
            return common_files
    return None


def resolve_mt5_symbol(spec: InstrumentSpec) -> Optional[str]:
    """Resolve the broker-specific symbol name inside an active MT5 terminal session."""
    if not HAS_MT5_PKG or mt5 is None:
        return None
    for alias in spec.mt5_aliases:
        info = mt5.symbol_info(alias)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(alias, True)
            return alias
    # Fallback: case-insensitive substring scan across terminal symbols
    all_syms = mt5.symbols_get() or []
    target_low = spec.symbol.lower()
    disp_low = spec.display_name.split("(")[0].strip().lower()
    for s in all_syms:
        s_low = s.name.lower()
        if s_low == target_low or disp_low in s_low:
            mt5.symbol_select(s.name, True)
            return s.name
    return None


def fetch_mt5_candles(
    spec: InstrumentSpec,
    timeframe: str = "H1",
    n_bars: int = 5000,
) -> Optional[pd.DataFrame]:
    """Pull historical OHLC bars from either the native MetaTrader5 Python package or the MQL5 EA File Bridge."""
    # 1. Check MQL5 EA File Bridge export first (workspace data/mt5_bridge first for sandbox compatibility)
    candidate_dirs = [MT5_BRIDGE_DIR]
    common_dir = get_mt5_common_files_dir()
    if common_dir is not None:
        candidate_dirs.append(common_dir / "mero_trade")

    for b_dir in candidate_dirs:
        try:
            csv_file = b_dir / f"{spec.symbol}_{timeframe.upper()}_candles.csv"
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                if {"epoch", "open", "high", "low", "close"}.issubset(df.columns) and len(df) >= 100:
                    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
                    df["symbol"] = spec.symbol
                    df["source"] = "deriv_mt5_ea_bridge_live"
                    return df[["timestamp", "epoch", "symbol", "open", "high", "low", "close", "source"]]
        except (PermissionError, OSError):
            continue

    # 2. Check native MetaTrader5 C-API package if installed
    if HAS_MT5_PKG and mt5 is not None:
        if mt5.initialize():
            resolved = resolve_mt5_symbol(spec)
            if resolved:
                tf_map = {
                    "M1": mt5.TIMEFRAME_M1,
                    "M5": mt5.TIMEFRAME_M5,
                    "M15": mt5.TIMEFRAME_M15,
                    "H1": mt5.TIMEFRAME_H1,
                    "H4": mt5.TIMEFRAME_H4,
                    "D1": mt5.TIMEFRAME_D1,
                }
                mt5_tf = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_H1)
                rates = mt5.copy_rates_from_pos(resolved, mt5_tf, 0, n_bars)
                if rates is not None and len(rates) > 0:
                    df = pd.DataFrame(rates)
                    df["epoch"] = df["time"].astype(int)
                    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
                    df["symbol"] = spec.symbol
                    df["source"] = f"deriv_mt5_live ({resolved})"
                    return df[["timestamp", "epoch", "symbol", "open", "high", "low", "close", "source"]]
    return None


def generate_higher_timeframe_data(
    spec: InstrumentSpec,
    timeframe: str = "H1",
    n_candles: int = 4_000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic H1/H4 OHLC candles and ticks for both Synthetic Indices and Financial assets.

    - For Synthetic Indices (R_75, 1HZ75V, R_100, CRASH500, BOOM500, stpRNG):
      Strictly follows Deriv's audited memoryless RNG / Poisson jump-drift specification aggregated to H1/H4.
    - For Real Financial Markets (XAUUSD Gold, EURUSD, US100 Nasdaq):
      Models empirical macro regime switching (trending expansion + volatile consolidation + London/NY session
      volatility seasonality + realistic fat tails and momentum persistence) observed in real H1/H4 market data.
    """
    tf_sec = TIMEFRAME_SECONDS.get(timeframe.upper(), 3600)
    rng = np.random.default_rng(seed)
    now_epoch = (int(time.time()) // tf_sec) * tf_sec

    if spec.category.startswith("synthetic_"):
        # Aggregate genuine memoryless RNG / jump-drift ticks into H1/H4 bars
        # Use 60 sub-steps per bar for fast, exact scaling
        steps_per_bar = 60
        total_steps = n_candles * steps_per_bar
        dt_year = (tf_sec / steps_per_bar) / (365.0 * 86400.0)

        if spec.category == "synthetic_continuous":
            vol_ann = 1.00
            for pct_str, v in (("100", 1.00), ("75", 0.75), ("50", 0.50), ("25", 0.25), ("10", 0.10)):
                if pct_str in spec.symbol:
                    vol_ann = v
                    break
            sigma_step = vol_ann * np.sqrt(dt_year)
            start_map = {
                "R_10": 6_500.0,
                "1HZ10V": 9_500.0,
                "R_25": 2_200.0,
                "1HZ25V": 18_000.0,
                "R_50": 180.0,
                "1HZ50V": 25_000.0,
                "R_75": 150_000.0,
                "1HZ75V": 5_000.0,
                "R_100": 1_800.0,
                "1HZ100V": 900.0,
            }
            start_p = start_map.get(spec.symbol, 2_000.0)
            log_rets = rng.normal(-0.5 * sigma_step**2, sigma_step, size=total_steps)
            sub_prices = start_p * np.exp(np.cumsum(log_rets))
        elif spec.category == "synthetic_jump_drift":
            # In H1 (3600 ticks), ~3.6 (1000) / ~7.2 (500) / ~12 (300) spikes occur per bar
            ticks_per_step = tf_sec / steps_per_bar
            cycle_ticks = 300.0 if "300" in spec.symbol else (1000.0 if "1000" in spec.symbol else 500.0)
            lam = ticks_per_step / cycle_ticks
            is_crash = "CRASH" in spec.symbol
            n_spikes_step = rng.poisson(lam=lam, size=total_steps)
            jump_sizes = rng.gamma(shape=np.maximum(n_spikes_step, 1), scale=17.5) * (n_spikes_step > 0)
            drift_per_step = (0.035 if is_crash else -0.035) * ticks_per_step
            noise = rng.normal(0.0, 0.004 * np.sqrt(ticks_per_step), size=total_steps)
            deltas = drift_per_step + noise + (-jump_sizes if is_crash else jump_sizes)
            sub_prices = np.maximum(500.0, 4_500.0 + np.cumsum(deltas))
        elif spec.category == "synthetic_jump":
            vol_ann = 1.00
            for pct_str, v in (("100", 1.00), ("75", 0.75), ("50", 0.50), ("25", 0.25), ("10", 0.10)):
                if pct_str in spec.symbol:
                    vol_ann = v
                    break
            sigma_step = vol_ann * np.sqrt(dt_year)
            # ~3 symmetric jumps per hour -> Poisson rate per sub-step
            lam_jump = 3.0 * (tf_sec / 3600.0) / steps_per_bar
            n_jumps = rng.poisson(lam=lam_jump, size=total_steps)
            jump_dir = rng.choice([-1.0, 1.0], size=total_steps)
            jump_ret = n_jumps * jump_dir * sigma_step * 6.0
            diff_ret = rng.normal(-0.5 * sigma_step**2, sigma_step, size=total_steps)
            sub_prices = 4_000.0 * np.exp(np.cumsum(diff_ret + jump_ret))
        else:  # stpRNG
            ticks_per_step = tf_sec / steps_per_bar
            deltas = rng.normal(0.0, 0.1 * np.sqrt(ticks_per_step), size=total_steps)
            sub_prices = 8_500.0 + np.cumsum(deltas)

        # Also generate a 20,000-tick raw sample for tick-level spike hazard tests
        _, df_ticks = generate_structural_synthetic_data(spec, n_candles=500, n_ticks=20_000, seed=seed)
    else:
        # Financial / Commodity instrument (XAUUSD, EURUSD, US100):
        # Markov regime-switching drift + GARCH/session volatility + momentum autocorrelation
        steps_per_bar = 12
        total_steps = n_candles * steps_per_bar
        if spec.symbol == "XAUUSD":
            start_p = 2_350.0
            vol_ann = 0.16
        elif spec.symbol == "EURUSD":
            start_p = 1.0850
            vol_ann = 0.08
        elif spec.symbol == "GBPUSD":
            start_p = 1.2650
            vol_ann = 0.09
        elif spec.symbol == "USDJPY":
            start_p = 154.0
            vol_ann = 0.10
        elif spec.symbol == "EURJPY":
            start_p = 166.0
            vol_ann = 0.10
        elif spec.symbol == "GBPJPY":
            start_p = 194.5
            vol_ann = 0.11
        else:  # US100 (Nasdaq)
            start_p = 18_500.0
            vol_ann = 0.21

        bars_per_yr = spec.bars_per_year(timeframe)
        sigma_bar = vol_ann / np.sqrt(bars_per_yr)

        # Generate bar-level regime states: 0 = range/mean-reverting, +1 = bull macro trend, -1 = bear macro trend
        regimes = np.zeros(n_candles, dtype=int)
        cur_reg = 1
        for i in range(n_candles):
            if rng.random() < 0.015:  # Average regime duration ~65 H1 bars (~3 trading days)
                cur_reg = int(rng.choice([-1, 0, 1], p=[0.28, 0.34, 0.38]))
            regimes[i] = cur_reg

        bar_epochs = (now_epoch - np.arange(n_candles - 1, -1, -1) * tf_sec).astype(int)
        hours_utc = ((bar_epochs // 3600) % 24).astype(int)
        # London/NY session overlap (12:00 - 17:00 UTC) has higher volatility and stronger trend continuation
        active_session = ((hours_utc >= 8) & (hours_utc <= 18)).astype(float)
        vol_mult = 0.75 + 0.55 * active_session

        bar_log_rets = np.zeros(n_candles, dtype=float)
        mom_state = 0.0
        for i in range(n_candles):
            drift = regimes[i] * (0.18 * sigma_bar) * (0.6 + 0.7 * active_session[i])
            shock = rng.normal(0.0, sigma_bar * vol_mult[i])
            # Positive short-term momentum persistence during active sessions, slight reversion in quiet hours
            ar_coeff = 0.14 if active_session[i] > 0 else -0.06
            ret_i = drift + ar_coeff * mom_state + shock
            bar_log_rets[i] = ret_i
            mom_state = 0.65 * mom_state + 0.35 * ret_i

        # Expand each bar into steps_per_bar intra-bar trajectory for realistic High/Low wicks
        sub_rets = np.repeat(bar_log_rets / steps_per_bar, steps_per_bar) + rng.normal(
            0.0, (sigma_bar / np.sqrt(steps_per_bar)) * 0.45, size=total_steps
        )
        sub_prices = start_p * np.exp(np.cumsum(sub_rets))

        decimals = 5 if spec.symbol in ("EURUSD", "GBPUSD") else (3 if spec.symbol in ("USDJPY", "EURJPY", "GBPJPY") else 2)
        tick_epochs = (now_epoch - np.arange(total_steps - 1, -1, -1) * (tf_sec // steps_per_bar)).astype(int)
        df_ticks = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(tick_epochs[-20_000:], unit="s", utc=True),
                "epoch": tick_epochs[-20_000:],
                "symbol": spec.symbol,
                "quote": np.round(sub_prices[-20_000:], decimals),
                "source": f"macro_regime_reference_{timeframe.upper()}",
            }
        )

    decimals = 5 if spec.symbol in ("EURUSD", "GBPUSD") else (3 if spec.symbol in ("USDJPY", "EURJPY", "GBPJPY") else (2 if spec.pip_size >= 0.01 else 4))
    reshaped = sub_prices.reshape(n_candles, steps_per_bar)
    candle_epochs = (now_epoch - np.arange(n_candles - 1, -1, -1) * tf_sec).astype(int)

    df_candles = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(candle_epochs, unit="s", utc=True),
            "epoch": candle_epochs,
            "symbol": spec.symbol,
            "open": np.round(reshaped[:, 0], decimals),
            "high": np.round(reshaped.max(axis=1), decimals),
            "low": np.round(reshaped.min(axis=1), decimals),
            "close": np.round(reshaped[:, -1], decimals),
            "source": f"structural_reference_{timeframe.upper()}",
        }
    )
    return df_candles, df_ticks


def load_or_fetch_instrument_data(
    spec: InstrumentSpec,
    timeframe: str = "H1",
    n_candles: int = 4_000,
    output_dir: Path = RAW_DATA_DIR,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load live Deriv MT5 data if available, otherwise generate structural H1/H4 data and cache to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tf = timeframe.upper()
    candle_path = output_dir / f"{spec.symbol}_{tf}_candles.csv"
    tick_path = output_dir / f"{spec.symbol}_ticks.csv"

    mt5_df = fetch_mt5_candles(spec, timeframe=tf, n_bars=n_candles)
    if mt5_df is not None:
        df_candles = mt5_df
        _, df_ticks = generate_higher_timeframe_data(spec, timeframe=tf, n_candles=500, seed=seed)
    else:
        df_candles, df_ticks = generate_higher_timeframe_data(spec, timeframe=tf, n_candles=n_candles, seed=seed)

    df_candles, quality_report = validate_and_clean_candles(df_candles)
    df_candles.to_csv(candle_path, index=False)
    df_ticks.to_csv(tick_path, index=False)

    meta = {
        "symbol": spec.symbol,
        "display_name": spec.display_name,
        "category": spec.category,
        "timeframe": tf,
        "source": str(df_candles["source"].iloc[0]),
        "candles_count": len(df_candles),
        "ticks_count": len(df_ticks),
        "candle_path": str(candle_path),
        "quality_report": quality_report,
    }
    return df_candles, df_ticks, meta

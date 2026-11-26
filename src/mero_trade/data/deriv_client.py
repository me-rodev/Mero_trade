"""Asynchronous Deriv WebSocket market data downloader and schema validator."""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mero_trade.config import DerivConfig, InstrumentSpec, RAW_DATA_DIR, SYNTHETIC_INSTRUMENTS

logger = logging.getLogger(__name__)


async def _ws_fetch_history_batch(
    ws: Any,
    symbol: str,
    style: str = "candles",
    granularity: int = 60,
    count: int = 5000,
    end: str = "latest",
) -> Dict[str, Any]:
    """Send a single ticks_history request over an active Deriv WebSocket connection."""
    req: Dict[str, Any] = {
        "ticks_history": symbol,
        "adjust_start_time": 1,
        "count": count,
        "end": end,
        "style": style,
    }
    if style == "candles":
        req["granularity"] = granularity

    await ws.send(json.dumps(req))
    raw_resp = await asyncio.wait_for(ws.recv(), timeout=20.0)
    resp = json.loads(raw_resp)
    if "error" in resp:
        raise RuntimeError(f"Deriv API error for {symbol}: {resp['error']}")
    return resp


async def fetch_deriv_candles(
    symbol: str,
    granularity: int = 60,
    batches: int = 3,
    count_per_batch: int = 5000,
    config: Optional[DerivConfig] = None,
) -> pd.DataFrame:
    """Download multi-batch historical OHLC candles from Deriv public WebSocket API."""
    import websockets

    cfg = config or DerivConfig()
    all_candles: List[Dict[str, Any]] = []
    end_cursor: str = "latest"

    async with websockets.connect(
        cfg.ws_url,
        origin="https://app.deriv.com",
        open_timeout=6,
        ping_interval=20,
        ping_timeout=20,
    ) as ws:
        for batch_idx in range(batches):
            resp = await _ws_fetch_history_batch(
                ws=ws,
                symbol=symbol,
                style="candles",
                granularity=granularity,
                count=count_per_batch,
                end=end_cursor,
            )
            candles = resp.get("candles", [])
            if not candles:
                break
            all_candles.extend(candles)
            earliest_epoch = min(int(c["epoch"]) for c in candles)
            end_cursor = str(earliest_epoch - 1)
            await asyncio.sleep(0.25)

    if not all_candles:
        raise ValueError(f"No candle data returned for {symbol}")

    df = pd.DataFrame(all_candles)
    df["epoch"] = df["epoch"].astype(int)
    df = df.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["symbol"] = symbol
    df["source"] = "deriv_ws_live"
    return df[["timestamp", "epoch", "symbol", "open", "high", "low", "close", "source"]]


async def fetch_deriv_ticks(
    symbol: str,
    batches: int = 4,
    count_per_batch: int = 5000,
    config: Optional[DerivConfig] = None,
) -> pd.DataFrame:
    """Download multi-batch historical ticks from Deriv public WebSocket API."""
    import websockets

    cfg = config or DerivConfig()
    all_prices: List[float] = []
    all_times: List[int] = []
    end_cursor: str = "latest"

    async with websockets.connect(
        cfg.ws_url,
        origin="https://app.deriv.com",
        open_timeout=6,
        ping_interval=20,
        ping_timeout=20,
    ) as ws:
        for _ in range(batches):
            resp = await _ws_fetch_history_batch(
                ws=ws,
                symbol=symbol,
                style="ticks",
                count=count_per_batch,
                end=end_cursor,
            )
            hist = resp.get("history", {})
            prices = hist.get("prices", [])
            times = hist.get("times", [])
            if not prices or not times:
                break
            all_prices.extend(float(p) for p in prices)
            all_times.extend(int(t) for t in times)
            earliest_epoch = min(int(t) for t in times)
            end_cursor = str(earliest_epoch - 1)
            await asyncio.sleep(0.25)

    if not all_prices:
        raise ValueError(f"No tick data returned for {symbol}")

    df = pd.DataFrame({"epoch": all_times, "quote": all_prices})
    df = df.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
    df["symbol"] = symbol
    df["source"] = "deriv_ws_live"
    return df[["timestamp", "epoch", "symbol", "quote", "source"]]


def generate_structural_synthetic_data(
    spec: InstrumentSpec,
    n_candles: int = 12_000,
    n_ticks: int = 20_000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate theoretical reference candles and ticks matching Deriv's exact specification.

    Used both as a theoretical null-hypothesis control benchmark and as an offline fallback
    if network sockets are blocked.
    """
    rng = np.random.default_rng(seed)
    now_epoch = int(time.time()) // 60 * 60

    # Generate tick-level trajectory first, then aggregate or return both
    if spec.category == "synthetic_continuous":
        vol_annual = 0.75 if "75" in spec.symbol else 1.00
        dt_sec = 1.0 if "1HZ" in spec.symbol else 2.0
        ticks_per_year = (365.0 * 86400.0) / dt_sec
        sigma_tick = vol_annual / np.sqrt(ticks_per_year)
        start_price = 150_000.0 if "R_75" == spec.symbol else (5_000.0 if "1HZ" in spec.symbol else 1_800.0)
        total_ticks = max(n_ticks, n_candles * 30)
        log_rets = rng.normal(loc=-0.5 * sigma_tick**2, scale=sigma_tick, size=total_ticks)
        prices = start_price * np.exp(np.cumsum(log_rets))
    elif spec.category == "synthetic_jump_drift":
        dt_sec = 1.0
        total_ticks = max(n_ticks, n_candles * 30)
        is_crash = "CRASH" in spec.symbol
        p_spike = 1.0 / 500.0
        # Fair zero-drift compensating process: drift between spikes offsets expected jump size
        drift_step = 0.035 if is_crash else -0.035
        spikes = rng.random(total_ticks) < p_spike
        jump_magnitudes = rng.exponential(scale=17.5, size=total_ticks)
        steps = np.where(
            spikes,
            -jump_magnitudes if is_crash else jump_magnitudes,
            drift_step + rng.normal(0.0, 0.004, size=total_ticks),
        )
        start_price = 4_500.0
        prices = np.maximum(500.0, start_price + np.cumsum(steps))
    else:  # synthetic_step
        dt_sec = 1.0
        total_ticks = max(n_ticks, n_candles * 30)
        steps = rng.choice([-0.1, 0.1], size=total_ticks)
        start_price = 8_500.0
        prices = start_price + np.cumsum(steps)

    # Extract last n_ticks for tick dataframe
    tick_prices = prices[-n_ticks:]
    tick_epochs = (now_epoch - np.arange(n_ticks - 1, -1, -1) * int(dt_sec)).astype(int)
    df_ticks = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(tick_epochs, unit="s", utc=True),
            "epoch": tick_epochs,
            "symbol": spec.symbol,
            "quote": np.round(tick_prices, 4),
            "source": "theoretical_reference",
        }
    )

    # Aggregate into M1 candles (30 ticks per bar)
    ticks_per_bar = 30
    usable = (len(prices) // ticks_per_bar) * ticks_per_bar
    reshaped = prices[-usable:].reshape(-1, ticks_per_bar)
    reshaped = reshaped[-n_candles:]
    num_bars = len(reshaped)
    candle_epochs = (now_epoch - np.arange(num_bars - 1, -1, -1) * 60).astype(int)

    df_candles = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(candle_epochs, unit="s", utc=True),
            "epoch": candle_epochs,
            "symbol": spec.symbol,
            "open": np.round(reshaped[:, 0], 4),
            "high": np.round(reshaped.max(axis=1), 4),
            "low": np.round(reshaped.min(axis=1), 4),
            "close": np.round(reshaped[:, -1], 4),
            "source": "theoretical_reference",
        }
    )
    return df_candles, df_ticks


def validate_and_clean_candles(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate schema, inspect missing/NULL values, and clean OHLC dataframe."""
    report: Dict[str, Any] = {
        "initial_rows": len(df),
        "null_counts": df.isna().sum().to_dict(),
        "invalid_ohlc_rows": 0,
        "non_positive_price_rows": 0,
        "duplicate_timestamps": int(df.duplicated(subset=["epoch"]).sum()),
    }

    cleaned = df.copy()
    # 1. Handle missing / NULL values explicitly
    if cleaned[["open", "high", "low", "close"]].isna().any().any():
        # Drop rows where close is missing; forward-fill minor intra-bar NaNs if any
        cleaned = cleaned.dropna(subset=["close"]).ffill()

    # 2. Identify rows that don't make sense (high < low or non-positive prices)
    invalid_ohlc = (
        (cleaned["high"] < cleaned["low"])
        | (cleaned["high"] < cleaned["open"])
        | (cleaned["high"] < cleaned["close"])
        | (cleaned["low"] > cleaned["open"])
        | (cleaned["low"] > cleaned["close"])
    )
    non_pos = (cleaned[["open", "high", "low", "close"]] <= 0).any(axis=1)
    report["invalid_ohlc_rows"] = int(invalid_ohlc.sum())
    report["non_positive_price_rows"] = int(non_pos.sum())

    cleaned = cleaned[~(invalid_ohlc | non_pos)]
    cleaned = cleaned.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
    report["final_rows"] = len(cleaned)
    return cleaned, report


async def download_all_synthetics(
    output_dir: Path = RAW_DATA_DIR,
    candle_batches: int = 2,
    tick_batches: int = 3,
    allow_fallback: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Download candles and ticks for all configured synthetic instruments from Deriv WS."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, Any]] = {}

    for idx, (symbol, spec) in enumerate(SYNTHETIC_INSTRUMENTS.items()):
        candle_path = output_dir / f"{symbol}_M1_candles.csv"
        tick_path = output_dir / f"{symbol}_ticks.csv"
        try:
            df_candles = await fetch_deriv_candles(symbol=symbol, granularity=60, batches=candle_batches)
            df_ticks = await fetch_deriv_ticks(symbol=symbol, batches=tick_batches)
            source = "deriv_ws_live"
        except Exception as exc:
            if not allow_fallback:
                raise
            logger.warning("Live WS download failed for %s (%s); using structural reference.", symbol, exc)
            df_candles, df_ticks = generate_structural_synthetic_data(spec, seed=100 + idx)
            source = f"theoretical_reference (fallback: {type(exc).__name__})"

        df_candles, quality_report = validate_and_clean_candles(df_candles)
        df_candles.to_csv(candle_path, index=False)
        df_ticks.to_csv(tick_path, index=False)

        summary[symbol] = {
            "display_name": spec.display_name,
            "source": source,
            "candles_count": len(df_candles),
            "ticks_count": len(df_ticks),
            "candle_path": str(candle_path),
            "tick_path": str(tick_path),
            "quality_report": quality_report,
        }
    return summary

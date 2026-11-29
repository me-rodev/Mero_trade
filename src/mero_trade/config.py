"""Central configuration for symbols, timeframes (H1/H4), transaction costs, and risk management."""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
MT5_BRIDGE_DIR = DATA_DIR / "mt5_bridge"
ENV_FILE_PATH = PROJECT_ROOT / ".env"


def load_dotenv_file(env_path: Path = ENV_FILE_PATH) -> Dict[str, str]:
    """Load key=value pairs from local .env file into os.environ without external dependencies."""
    loaded: Dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        loaded[key] = val
        if key and val and key not in os.environ:
            os.environ[key] = val
    return loaded


load_dotenv_file()


TIMEFRAME_SECONDS: Dict[str, int] = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


@dataclass(frozen=True)
class InstrumentSpec:
    """Specification for a Deriv tradable instrument across WebSocket and MT5."""

    symbol: str
    display_name: str
    category: str  # "synthetic_continuous", "synthetic_jump_drift", "synthetic_step", "commodity", "forex", "equity_index"
    typical_spread_points: float
    pip_size: float
    contract_size: float = 1.0  # Value per 1.0 MT5 lot per 1.0 point move
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 50.0
    mt5_aliases: Tuple[str, ...] = ()
    deriv_ws_symbol: str = ""
    annualization_bars_m1: int = 525_600  # 24/7 for synthetics (365 * 1440)
    annualization_bars_h1: int = 8_760  # 24/7 for synthetics (365 * 24)
    description: str = ""

    def bars_per_year(self, timeframe: str = "H1") -> float:
        tf_sec = TIMEFRAME_SECONDS.get(timeframe.upper(), 3600)
        return float(self.annualization_bars_m1 * (60.0 / tf_sec))


SYNTHETIC_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "R_75": InstrumentSpec(
        symbol="R_75",
        display_name="Volatility 75 Index",
        category="synthetic_continuous",
        typical_spread_points=120.0,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.001,
        lot_step=0.001,
        max_lot=50.0,
        mt5_aliases=("Volatility 75 Index", "R_75"),
        deriv_ws_symbol="R_75",
        description="Continuous synthetic index with constant 75% annualized volatility.",
    ),
    "1HZ75V": InstrumentSpec(
        symbol="1HZ75V",
        display_name="Volatility 75 (1s) Index",
        category="synthetic_continuous",
        typical_spread_points=25.0,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.05,
        lot_step=0.05,
        max_lot=50.0,
        mt5_aliases=("Volatility 75 (1s) Index", "1HZ75V"),
        deriv_ws_symbol="1HZ75V",
        description="Continuous synthetic index with constant 75% annualized volatility (1-second ticks).",
    ),
    "R_100": InstrumentSpec(
        symbol="R_100",
        display_name="Volatility 100 Index",
        category="synthetic_continuous",
        typical_spread_points=0.50,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 100 Index", "R_100"),
        deriv_ws_symbol="R_100",
        description="Continuous synthetic index with constant 100% annualized volatility.",
    ),
    "CRASH500": InstrumentSpec(
        symbol="CRASH500",
        display_name="Crash 500 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.45,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.20,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Crash 500 Index", "CRASH500"),
        deriv_ws_symbol="CRASH500",
        description="Upward drift synthetic index with an average of 1 downward crash every 500 ticks.",
    ),
    "BOOM500": InstrumentSpec(
        symbol="BOOM500",
        display_name="Boom 500 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.45,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.20,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Boom 500 Index", "BOOM500"),
        deriv_ws_symbol="BOOM500",
        description="Downward drift synthetic index with an average of 1 upward boom every 500 ticks.",
    ),
    "stpRNG": InstrumentSpec(
        symbol="stpRNG",
        display_name="Step Index",
        category="synthetic_step",
        typical_spread_points=0.10,
        pip_size=0.1,
        contract_size=10.0,
        min_lot=0.10,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Step Index", "stpRNG"),
        deriv_ws_symbol="stpRNG",
        description="Symmetric random walk stepping up or down by fixed 0.1 increments.",
    ),
}

FINANCIAL_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD",
        display_name="Gold / US Dollar (XAUUSD)",
        category="commodity",
        typical_spread_points=0.28,
        pip_size=0.01,
        contract_size=100.0,  # 1 standard lot = 100 troy oz
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("XAUUSD", "GOLD", "XAUUSDm", "XAUUSD.a"),
        deriv_ws_symbol="frxXAUUSD",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="Spot Gold vs USD; exhibits macro trend persistence and London/NY session breakouts.",
    ),
    "EURUSD": InstrumentSpec(
        symbol="EURUSD",
        display_name="Euro / US Dollar (EURUSD)",
        category="forex",
        typical_spread_points=0.00012,
        pip_size=0.0001,
        contract_size=100_000.0,  # 1 standard FX lot = 100,000 base units ($10/pip)
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("EURUSD", "EURUSDm", "EURUSD.a"),
        deriv_ws_symbol="frxEURUSD",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="Most liquid G10 FX pair; driven by ECB/Fed rate differentials and session flows.",
    ),
    "US100": InstrumentSpec(
        symbol="US100",
        display_name="Nasdaq 100 Tech Index (US100)",
        category="equity_index",
        typical_spread_points=1.50,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.10,
        lot_step=0.10,
        max_lot=50.0,
        mt5_aliases=("US100", "USTEC", "NAS100", "US Tech 100", "NDX"),
        deriv_ws_symbol="OTC_NDX",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="US Tech 100 index CFD; strong NY cash-open momentum and multi-week trend regimes.",
    ),
}

# Backwards compatibility alias
COMMODITY_INSTRUMENTS = FINANCIAL_INSTRUMENTS

ALL_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    **SYNTHETIC_INSTRUMENTS,
    **FINANCIAL_INSTRUMENTS,
}

DEFAULT_LIVE_PORTFOLIO: Tuple[str, ...] = (
    "XAUUSD",
    "EURUSD",
    "stpRNG",
    "BOOM500",
    "CRASH500",
    "R_100",
)

USD_CORRELATED_SYMBOLS: Tuple[str, ...] = ("EURUSD", "XAUUSD", "US100")
FINANCIAL_SESSION_HOURS_UTC: Tuple[int, int] = (7, 17)
MT5_NASDAQ_ALIASES: Tuple[str, ...] = ("US100", "USTEC", "NAS100", "US Tech 100", "NDX")


@dataclass(frozen=True)
class RiskConfig:
    """Hard risk limits applied across all execution modes."""

    risk_per_trade_pct: float = 0.005  # 0.5% A+ risk per trade
    standard_risk_per_trade_pct: float = 0.0025  # 0.25% standard risk per trade
    max_risk_per_trade_pct: float = 0.01  # 1.0% hard cap
    max_portfolio_heat_pct: float = 0.025  # 2.5% max concurrent open risk across active positions
    daily_loss_limit_pct: float = 0.03  # 3.0% daily stop
    max_drawdown_breaker_pct: float = 0.10  # 10.0% circuit breaker
    max_open_positions: int = 5
    max_correlated_usd_positions: int = 2
    min_confidence_threshold: float = 0.53  # Minimum calibrated win probability
    max_spread_to_sl_ratio: float = 0.12  # Skip entry if live spread > 12% of SL distance
    allow_counter_spike: bool = False  # Block CRASH500 BUY & BOOM500 SELL gap-slippage exposure
    signal_ttl_sec: int = 2700  # 45-minute expiry for SEMI_AUTO cards
    max_entry_drift_atr: float = 0.50  # Expire approval if live price drifted > 0.5x ATR
    cooldown_consecutive_losses: int = 2
    cooldown_hours: float = 12.0
    enable_session_filter: bool = True


@dataclass(frozen=True)
class DerivConfig:
    """Deriv WebSocket connection configuration."""

    app_id: int = 1089
    ws_url_template: str = "wss://ws.derivws.com/websockets/v3?app_id={app_id}"
    default_granularity_sec: int = 3600  # H1 candles by default
    target_symbols: List[str] = field(default_factory=lambda: list(ALL_INSTRUMENTS.keys()))

    @property
    def ws_url(self) -> str:
        return self.ws_url_template.format(app_id=self.app_id)

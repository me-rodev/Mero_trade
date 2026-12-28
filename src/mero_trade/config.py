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

APP_VERSION: str = "v3.3.1"

# Chronological release epoch boundaries (UTC) for retroactive version attribution
VERSION_RELEASE_TIMELINE: Tuple[Tuple[str, int], ...] = (
    ("v3.0.0", 1795766252),         # First v3.0.0 registered order (Nov 27, 2026)
    ("v3.1.0-v3.1.1", 1795946546),  # 25-symbol expansion & macro news engine (Nov 29, 2026)
    ("v3.1.2", 1796011806),         # 20-slot scaling & 36-bar weekend-safe EA (Nov 30, 2026)
    ("v3.1.3", 1796146093),         # R_75 sizing fix, JD100 TP fix & 15-market watchlist (Dec 1, 2026)
    ("v3.1.4", 1796358836),         # Version-attributed performance & MT5-synced digest (Dec 4, 2026)
    ("v3.2.0", 1796459835),         # Isolated micro50 profile (Dec 5, 2026)
    ("v3.3.0", 1797831059),         # 7 financial pairs, net-USD/JPY caps & S2 disabled (Dec 21, 2026)
)


def infer_release_version(
    registered_epoch: int = 0,
    strategy_id: str = "",
    explicit_version: str = "",
) -> str:
    """Resolve the Mero Trade release version for an order/trade (explicit tag first, else release timeline)."""
    clean_ver = str(explicit_version or "").strip()
    if clean_ver:
        return clean_ver
    if str(strategy_id or "").strip().upper() == "MT5_LEGACY" or registered_epoch <= 0:
        return "v2.x_legacy"
    for ver_label, start_epoch in reversed(VERSION_RELEASE_TIMELINE):
        if registered_epoch >= start_epoch:
            return ver_label
    return "v2.x_legacy"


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
    "R_10": InstrumentSpec(
        symbol="R_10",
        display_name="Volatility 10 Index",
        category="synthetic_continuous",
        typical_spread_points=0.35,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 10 Index", "R_10"),
        deriv_ws_symbol="R_10",
        description="Continuous synthetic index with constant 10% annualized volatility.",
    ),
    "1HZ10V": InstrumentSpec(
        symbol="1HZ10V",
        display_name="Volatility 10 (1s) Index",
        category="synthetic_continuous",
        typical_spread_points=0.35,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 10 (1s) Index", "1HZ10V"),
        deriv_ws_symbol="1HZ10V",
        description="Continuous synthetic index with constant 10% annualized volatility (1-second ticks).",
    ),
    "R_25": InstrumentSpec(
        symbol="R_25",
        display_name="Volatility 25 Index",
        category="synthetic_continuous",
        typical_spread_points=0.50,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 25 Index", "R_25"),
        deriv_ws_symbol="R_25",
        description="Continuous synthetic index with constant 25% annualized volatility.",
    ),
    "1HZ25V": InstrumentSpec(
        symbol="1HZ25V",
        display_name="Volatility 25 (1s) Index",
        category="synthetic_continuous",
        typical_spread_points=12.0,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.005,
        lot_step=0.001,
        max_lot=50.0,
        mt5_aliases=("Volatility 25 (1s) Index", "1HZ25V"),
        deriv_ws_symbol="1HZ25V",
        description="Continuous synthetic index with constant 25% annualized volatility (1-second ticks).",
    ),
    "R_50": InstrumentSpec(
        symbol="R_50",
        display_name="Volatility 50 Index",
        category="synthetic_continuous",
        typical_spread_points=0.15,
        pip_size=0.0001,
        contract_size=1.0,
        min_lot=4.0,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 50 Index", "R_50"),
        deriv_ws_symbol="R_50",
        description="Continuous synthetic index with constant 50% annualized volatility.",
    ),
    "1HZ50V": InstrumentSpec(
        symbol="1HZ50V",
        display_name="Volatility 50 (1s) Index",
        category="synthetic_continuous",
        typical_spread_points=15.0,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.005,
        lot_step=0.001,
        max_lot=50.0,
        mt5_aliases=("Volatility 50 (1s) Index", "1HZ50V"),
        deriv_ws_symbol="1HZ50V",
        description="Continuous synthetic index with constant 50% annualized volatility (1-second ticks).",
    ),
    "R_75": InstrumentSpec(
        symbol="R_75",
        display_name="Volatility 75 Index",
        category="synthetic_continuous",
        typical_spread_points=20.0,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.01,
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
    "1HZ100V": InstrumentSpec(
        symbol="1HZ100V",
        display_name="Volatility 100 (1s) Index",
        category="synthetic_continuous",
        typical_spread_points=0.40,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Volatility 100 (1s) Index", "1HZ100V"),
        deriv_ws_symbol="1HZ100V",
        description="Continuous synthetic index with constant 100% annualized volatility (1-second ticks).",
    ),
    "BOOM300N": InstrumentSpec(
        symbol="BOOM300N",
        display_name="Boom 300 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.45,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Boom 300 Index", "BOOM300N", "Boom 300"),
        deriv_ws_symbol="BOOM300N",
        description="Downward drift synthetic index with an average of 1 upward boom every 300 ticks.",
    ),
    "CRASH300N": InstrumentSpec(
        symbol="CRASH300N",
        display_name="Crash 300 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.45,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.50,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Crash 300 Index", "CRASH300N", "Crash 300"),
        deriv_ws_symbol="CRASH300N",
        description="Upward drift synthetic index with an average of 1 downward crash every 300 ticks.",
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
    "BOOM1000": InstrumentSpec(
        symbol="BOOM1000",
        display_name="Boom 1000 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.60,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.20,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Boom 1000 Index", "BOOM1000"),
        deriv_ws_symbol="BOOM1000",
        description="Downward drift synthetic index with an average of 1 upward boom every 1000 ticks.",
    ),
    "CRASH1000": InstrumentSpec(
        symbol="CRASH1000",
        display_name="Crash 1000 Index",
        category="synthetic_jump_drift",
        typical_spread_points=0.60,
        pip_size=0.001,
        contract_size=1.0,
        min_lot=0.20,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Crash 1000 Index", "CRASH1000"),
        deriv_ws_symbol="CRASH1000",
        description="Upward drift synthetic index with an average of 1 downward crash every 1000 ticks.",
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
    "JD10": InstrumentSpec(
        symbol="JD10",
        display_name="Jump 10 Index",
        category="synthetic_jump",
        typical_spread_points=2.50,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Jump 10 Index", "JD10"),
        deriv_ws_symbol="JD10",
        description="10% volatility jump diffusion index (~3 symmetric 30x jumps per hour).",
    ),
    "JD25": InstrumentSpec(
        symbol="JD25",
        display_name="Jump 25 Index",
        category="synthetic_jump",
        typical_spread_points=3.00,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Jump 25 Index", "JD25"),
        deriv_ws_symbol="JD25",
        description="25% volatility jump diffusion index (~3 symmetric 30x jumps per hour).",
    ),
    "JD50": InstrumentSpec(
        symbol="JD50",
        display_name="Jump 50 Index",
        category="synthetic_jump",
        typical_spread_points=3.50,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Jump 50 Index", "JD50"),
        deriv_ws_symbol="JD50",
        description="50% volatility jump diffusion index (~3 symmetric 30x jumps per hour).",
    ),
    "JD75": InstrumentSpec(
        symbol="JD75",
        display_name="Jump 75 Index",
        category="synthetic_jump",
        typical_spread_points=4.00,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Jump 75 Index", "JD75"),
        deriv_ws_symbol="JD75",
        description="75% volatility jump diffusion index (~3 symmetric 30x jumps per hour).",
    ),
    "JD100": InstrumentSpec(
        symbol="JD100",
        display_name="Jump 100 Index",
        category="synthetic_jump",
        typical_spread_points=0.10,
        pip_size=0.01,
        contract_size=1.0,
        min_lot=0.10,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("Jump 100 Index", "JD100"),
        deriv_ws_symbol="JD100",
        description="100% volatility jump diffusion index (~3 symmetric 30x jumps per hour).",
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
        display_name="US Tech 100 / Nasdaq 100 (US100)",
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
    "USDJPY": InstrumentSpec(
        symbol="USDJPY",
        display_name="US Dollar / Japanese Yen (USDJPY)",
        category="forex",
        typical_spread_points=0.015,
        pip_size=0.01,
        contract_size=650.0,  # Approx USD/pt per 1.0 lot offline fallback; live MT5 tick_value/tick_size overrides
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("USDJPY", "USDJPYm", "USDJPY.a"),
        deriv_ws_symbol="frxUSDJPY",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="Major FX pair driven by US Treasury yields vs Bank of Japan policy.",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD",
        display_name="British Pound / US Dollar (GBPUSD)",
        category="forex",
        typical_spread_points=0.00018,
        pip_size=0.0001,
        contract_size=100_000.0,  # 1 standard FX lot = 100,000 base units ($10/pip)
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("GBPUSD", "GBPUSDm", "GBPUSD.a"),
        deriv_ws_symbol="frxGBPUSD",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="Liquid London/NY major pair driven by BoE/Fed differentials and session breakouts.",
    ),
    "EURJPY": InstrumentSpec(
        symbol="EURJPY",
        display_name="Euro / Japanese Yen (EURJPY)",
        category="forex",
        typical_spread_points=0.020,
        pip_size=0.01,
        contract_size=650.0,  # Approx USD/pt per 1.0 lot offline fallback; live MT5 tick_value/tick_size overrides
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("EURJPY", "EURJPYm", "EURJPY.a"),
        deriv_ws_symbol="frxEURJPY",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="Non-USD FX cross driven by ECB vs BoJ policy and global risk appetite.",
    ),
    "GBPJPY": InstrumentSpec(
        symbol="GBPJPY",
        display_name="British Pound / Japanese Yen (GBPJPY)",
        category="forex",
        typical_spread_points=0.025,
        pip_size=0.01,
        contract_size=650.0,  # Approx USD/pt per 1.0 lot offline fallback; live MT5 tick_value/tick_size overrides
        min_lot=0.01,
        lot_step=0.01,
        max_lot=50.0,
        mt5_aliases=("GBPJPY", "GBPJPYm", "GBPJPY.a"),
        deriv_ws_symbol="frxGBPJPY",
        annualization_bars_m1=360_000,
        annualization_bars_h1=6_000,
        description="High-momentum non-USD cross with strong H4+H1 trend follow-through.",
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
    "US100",
    "USDJPY",
    "GBPUSD",
    "EURJPY",
    "GBPJPY",
    "R_10",
    "1HZ10V",
    "1HZ25V",
    "R_50",
    "1HZ50V",
    "1HZ75V",
    "R_100",
    "1HZ100V",
    "BOOM500",
)

MICRO_50_PORTFOLIO: Tuple[str, ...] = (
    "1HZ75V",
    "R_50",
    "R_10",
)

# Net directional sign per +1 BUY trade: +1 = Long USD, -1 = Short USD
USD_DIRECTIONAL_EXPOSURE: Dict[str, int] = {
    "EURUSD": -1,
    "GBPUSD": -1,
    "XAUUSD": -1,
    "US100": -1,
    "USDJPY": 1,
}
# Net directional sign per +1 BUY trade: -1 = Short JPY (Long base/JPY)
JPY_DIRECTIONAL_EXPOSURE: Dict[str, int] = {
    "USDJPY": -1,
    "EURJPY": -1,
    "GBPJPY": -1,
}
USD_CORRELATED_SYMBOLS: Tuple[str, ...] = tuple(USD_DIRECTIONAL_EXPOSURE.keys())
JPY_CORRELATED_SYMBOLS: Tuple[str, ...] = tuple(JPY_DIRECTIONAL_EXPOSURE.keys())
FINANCIAL_SESSION_HOURS_UTC: Tuple[int, int] = (7, 17)
US100_SESSION_HOURS_UTC: Tuple[int, int] = (12, 20)
JPY_SESSION_HOURS_UTC: Tuple[int, int] = (0, 17)
MT5_NASDAQ_ALIASES: Tuple[str, ...] = ("US100", "USTEC", "NAS100", "US Tech 100", "NDX")


@dataclass(frozen=True)
class RiskConfig:
    """Hard risk limits applied across all execution modes."""

    risk_per_trade_pct: float = 0.003  # 0.30% A+ risk per trade
    standard_risk_per_trade_pct: float = 0.0018  # 0.18% standard risk per trade
    max_risk_per_trade_pct: float = 0.01  # 1.0% hard cap
    max_portfolio_heat_pct: float = 0.04  # 4.0% max concurrent active risk (fits 20 positions)
    daily_loss_limit_pct: float = 0.045  # 4.5% daily stop
    max_drawdown_breaker_pct: float = 0.10  # 10.0% circuit breaker
    max_open_positions: int = 20
    max_synthetic_open_positions: int = 13  # Reserve all 7 slots for macro financial markets
    max_jump_open_positions: int = 3  # Cap bidirectional gap-risk Jump indices
    max_correlated_usd_positions: int = 2
    max_correlated_jpy_positions: int = 2
    enable_s2_pullback: bool = False  # Disabled after 0W/5L (-$148.56) live audit
    min_confidence_threshold: float = 0.53  # Minimum calibrated win probability
    max_spread_to_sl_ratio: float = 0.12  # Skip entry if live spread > 12% of SL distance
    allow_counter_spike: bool = False  # Block CRASH* BUY & BOOM* SELL gap-slippage exposure
    signal_ttl_sec: int = 2700  # 45-minute expiry for SEMI_AUTO cards
    max_entry_drift_atr: float = 0.50  # Expire approval if live price drifted > 0.5x ATR
    cooldown_consecutive_losses: int = 2
    cooldown_hours: float = 12.0
    enable_session_filter: bool = True
    enable_news_filter: bool = True
    news_blackout_minutes_before: int = 45
    news_blackout_minutes_after: int = 30
    enable_news_sentiment_veto: bool = True
    news_sentiment_veto_threshold: float = 0.45
    force_min_lot: bool = False  # Lock sizing strictly to broker min_lot (for $50 micro accounts)
    require_a_plus_only: bool = False  # Restrict entries to AI-confirmed A_PLUS setups only
    ai_only_symbols: Tuple[str, ...] = ("XAUUSD",)  # Require AI confirmation (A_PLUS or AI_TripleBarrier_H1) on listed symbols


@dataclass(frozen=True)
class AccountProfile:
    """Isolated runtime profile (watchlist, bridge folder, Telegram channel & risk rules)."""

    name: str
    label: str
    portfolio: Tuple[str, ...]
    bridge_subfolder: str
    outbox_filename: str
    token_env_var: str
    chat_id_env_var: str
    default_starting_balance: float
    risk_config: RiskConfig


ACCOUNT_PROFILES: Dict[str, AccountProfile] = {
    "demo": AccountProfile(
        name="demo",
        label="Demo Standard",
        portfolio=DEFAULT_LIVE_PORTFOLIO,
        bridge_subfolder="mero_trade",
        outbox_filename="telegram_outbox.json",
        token_env_var="TELEGRAM_BOT_TOKEN",
        chat_id_env_var="TELEGRAM_CHAT_ID",
        default_starting_balance=10_000.0,
        risk_config=RiskConfig(),
    ),
    "micro50": AccountProfile(
        name="micro50",
        label="Micro $50 Volatility",
        portfolio=MICRO_50_PORTFOLIO,
        bridge_subfolder="mero_trade_micro50",
        outbox_filename="telegram_outbox_micro50.json",
        token_env_var="TELEGRAM_MICRO50_BOT_TOKEN",
        chat_id_env_var="TELEGRAM_MICRO50_CHAT_ID",
        default_starting_balance=50.0,
        risk_config=RiskConfig(
            risk_per_trade_pct=0.12,
            standard_risk_per_trade_pct=0.08,
            max_risk_per_trade_pct=0.18,
            max_portfolio_heat_pct=0.28,
            daily_loss_limit_pct=0.25,
            max_drawdown_breaker_pct=0.50,
            max_open_positions=2,
            max_synthetic_open_positions=2,
            max_jump_open_positions=0,
            force_min_lot=True,
            require_a_plus_only=False,
            cooldown_consecutive_losses=2,
            cooldown_hours=12.0,
            enable_session_filter=True,
            enable_news_filter=False,
        ),
    ),
}


def get_account_profile(name: str = "demo") -> AccountProfile:
    """Resolve an isolated Mero Trade account profile by name."""
    key = str(name or "demo").strip().lower()
    if key not in ACCOUNT_PROFILES:
        valid = ", ".join(ACCOUNT_PROFILES.keys())
        raise ValueError(f"Unknown account profile '{name}'. Choose from: {valid}")
    return ACCOUNT_PROFILES[key]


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

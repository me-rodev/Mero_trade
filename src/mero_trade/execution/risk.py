"""Hard risk management engine enforcing per-trade risk, daily loss caps, drawdown circuit breakers, and kill switch."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional

from mero_trade.config import ALL_INSTRUMENTS, RiskConfig


class ExecutionMode(str, Enum):
    SIGNAL_ONLY = "SIGNAL_ONLY"
    SEMI_AUTO = "SEMI_AUTO"
    FULL_AUTO = "FULL_AUTO"


@dataclass
class TradeSignal:
    """Standardized trading signal emitted by strategy or AI engine."""

    symbol: str
    direction: int  # +1 for BUY, -1 for SELL
    entry_price: float
    stop_loss: float
    take_profit: float
    confidence: float
    strategy_id: str
    regime_label: str = "regime_0"
    notes: str = ""


@dataclass
class OrderDecision:
    """Result of evaluating a TradeSignal through the RiskManager."""

    approved: bool
    mode: ExecutionMode
    reason: str
    position_size_units: float
    risk_amount_currency: float
    signal: TradeSignal


@dataclass
class AccountState:
    """Live or simulated account equity, daily PnL, and active position tracking."""

    starting_balance: float = 10_000.0
    current_equity: float = 10_000.0
    peak_equity: float = 10_000.0
    daily_start_equity: float = 10_000.0
    open_positions: Dict[str, TradeSignal] = field(default_factory=dict)
    kill_switch_engaged: bool = False


class RiskManager:
    """Enforces non-bypassable risk controls across all execution modes."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()

    def evaluate_signal(
        self,
        signal: TradeSignal,
        state: AccountState,
        mode: ExecutionMode = ExecutionMode.SIGNAL_ONLY,
    ) -> OrderDecision:
        """Validate a trade signal against account circuit breakers and compute position size."""
        if state.kill_switch_engaged:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason="REJECTED: Kill switch is engaged.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 1. Max drawdown circuit breaker check
        drawdown_pct = (state.peak_equity - state.current_equity) / max(state.peak_equity, 1e-9)
        if drawdown_pct >= self.config.max_drawdown_breaker_pct:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason=f"REJECTED: Max drawdown circuit breaker triggered ({drawdown_pct:.2%} >= {self.config.max_drawdown_breaker_pct:.2%}).",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 2. Daily loss limit check
        daily_loss_pct = (state.daily_start_equity - state.current_equity) / max(state.daily_start_equity, 1e-9)
        if daily_loss_pct >= self.config.daily_loss_limit_pct:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason=f"REJECTED: Daily loss limit reached ({daily_loss_pct:.2%} >= {self.config.daily_loss_limit_pct:.2%}).",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 3. Max concurrent open positions check
        if len(state.open_positions) >= self.config.max_open_positions:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason=f"REJECTED: Max open positions reached ({len(state.open_positions)}/{self.config.max_open_positions}).",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 4. Duplicate symbol exposure check
        if signal.symbol in state.open_positions:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason=f"REJECTED: Position already open for {signal.symbol}.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 5. Model confidence threshold check
        if signal.confidence < self.config.min_confidence_threshold:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason=f"REJECTED: Signal confidence {signal.confidence:.3f} below threshold {self.config.min_confidence_threshold:.3f}.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        # 6. Stop distance validation and position sizing
        stop_dist = abs(signal.entry_price - signal.stop_loss)
        if stop_dist <= 0:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason="REJECTED: Invalid zero stop-loss distance.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        if signal.direction == 1 and signal.stop_loss >= signal.entry_price:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason="REJECTED: Long signal must have stop_loss < entry_price.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )
        if signal.direction == -1 and signal.stop_loss <= signal.entry_price:
            return OrderDecision(
                approved=False,
                mode=mode,
                reason="REJECTED: Short signal must have stop_loss > entry_price.",
                position_size_units=0.0,
                risk_amount_currency=0.0,
                signal=signal,
            )

        risk_pct = min(self.config.risk_per_trade_pct, self.config.max_risk_per_trade_pct)
        risk_amount = round(state.current_equity * risk_pct, 2)

        spec = ALL_INSTRUMENTS.get(signal.symbol)
        if spec is not None:
            raw_lots = risk_amount / max(stop_dist * spec.contract_size, 1e-12)
            stepped_lots = math.floor(raw_lots / spec.lot_step) * spec.lot_step
            units = round(min(spec.max_lot, max(spec.min_lot, stepped_lots)), 4)
        else:
            units = round(risk_amount / stop_dist, 4)

        return OrderDecision(
            approved=True,
            mode=mode,
            reason=f"APPROVED ({mode.value}): Risking {risk_pct:.2%} ({risk_amount:.2f}) with stop distance {stop_dist:.5f} ({units} lots).",
            position_size_units=units,
            risk_amount_currency=risk_amount,
            signal=signal,
        )

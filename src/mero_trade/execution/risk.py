"""Hard risk management engine enforcing per-trade risk, daily loss caps, drawdown circuit breakers, and kill switch."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional

from mero_trade.config import ALL_INSTRUMENTS, JPY_DIRECTIONAL_EXPOSURE, RiskConfig, USD_DIRECTIONAL_EXPOSURE


class ExecutionMode(str, Enum):
    SIGNAL_ONLY = "SIGNAL_ONLY"
    SEMI_AUTO = "SEMI_AUTO"
    FULL_AUTO = "FULL_AUTO"


@dataclass
class LiveSymbolSpec:
    """Live MT5 symbol pricing and contract specification snapshot exported by the bridge EA."""

    symbol: str
    bid: float
    ask: float
    spread_points: float
    point: float
    tick_value: float
    tick_size: float
    contract_size: float
    min_lot: float
    lot_step: float
    max_lot: float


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
    conviction_tier: str = "A_PLUS"
    atr: float = 0.0
    h4_trend: int = 0
    tp_hit_prob: float = 0.0
    expected_r: float = 0.0
    news_context: str = ""
    macro_sentiment: float = 0.0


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
    open_risk_by_symbol: Dict[str, float] = field(default_factory=dict)
    kill_switch_engaged: bool = False


class RiskManager:
    """Enforces non-bypassable risk controls across all execution modes."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()

    def _reject(self, mode: ExecutionMode, signal: TradeSignal, reason: str) -> OrderDecision:
        return OrderDecision(
            approved=False,
            mode=mode,
            reason=reason,
            position_size_units=0.0,
            risk_amount_currency=0.0,
            signal=signal,
        )

    def evaluate_signal(
        self,
        signal: TradeSignal,
        state: AccountState,
        mode: ExecutionMode = ExecutionMode.SIGNAL_ONLY,
        live_spec: Optional[LiveSymbolSpec] = None,
        cooldown_reason: Optional[str] = None,
        news_block_reason: Optional[str] = None,
    ) -> OrderDecision:
        """Validate a trade signal against account/portfolio guardrails and compute position size."""
        if state.kill_switch_engaged:
            return self._reject(mode, signal, "REJECTED: Kill switch is engaged.")

        if cooldown_reason:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Strategy cooldown active for {signal.symbol}/{signal.strategy_id} ({cooldown_reason}).",
            )

        if news_block_reason:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Macro news guard ({news_block_reason}).",
            )

        # 1. Max drawdown circuit breaker check
        drawdown_pct = (state.peak_equity - state.current_equity) / max(state.peak_equity, 1e-9)
        if drawdown_pct >= self.config.max_drawdown_breaker_pct:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Max drawdown circuit breaker triggered ({drawdown_pct:.2%} >= {self.config.max_drawdown_breaker_pct:.2%}).",
            )

        # 2. Daily loss limit check
        daily_loss_pct = (state.daily_start_equity - state.current_equity) / max(state.daily_start_equity, 1e-9)
        if daily_loss_pct >= self.config.daily_loss_limit_pct:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Daily loss limit reached ({daily_loss_pct:.2%} >= {self.config.daily_loss_limit_pct:.2%}).",
            )

        # 3. Max concurrent open positions check
        if len(state.open_positions) >= self.config.max_open_positions:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Max open positions reached ({len(state.open_positions)}/{self.config.max_open_positions}).",
            )

        # 4. Duplicate symbol exposure check
        if signal.symbol in state.open_positions:
            return self._reject(mode, signal, f"REJECTED: Position already open for {signal.symbol}.")

        # 4b. Reserve slots for macro financial markets by capping concurrent synthetic positions
        sig_spec = ALL_INSTRUMENTS.get(signal.symbol)
        if sig_spec is not None and sig_spec.category.startswith("synthetic_"):
            open_syn = sum(
                1
                for sym in state.open_positions
                if sym in ALL_INSTRUMENTS and ALL_INSTRUMENTS[sym].category.startswith("synthetic_")
            )
            if open_syn >= self.config.max_synthetic_open_positions:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Max synthetic positions reached ({open_syn}/{self.config.max_synthetic_open_positions}; reserving slots for financial markets).",
                )

        # 4c. Cap concurrent Jump-index positions to limit sudden bidirectional gap risk
        if sig_spec is not None and sig_spec.category == "synthetic_jump":
            open_jump = sum(
                1
                for sym in state.open_positions
                if sym in ALL_INSTRUMENTS and ALL_INSTRUMENTS[sym].category == "synthetic_jump"
            )
            if open_jump >= self.config.max_jump_open_positions:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Max Jump-index positions reached ({open_jump}/{self.config.max_jump_open_positions}; gap-risk cap).",
                )

        # 5. Counter-spike gap protection for Jump-Drift synthetic indices
        is_counter_spike = (signal.symbol.startswith("CRASH") and signal.direction == 1) or (
            signal.symbol.startswith("BOOM") and signal.direction == -1
        )
        if not self.config.allow_counter_spike and is_counter_spike:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Counter-spike trade blocked ({signal.symbol} dir={signal.direction:+d}) to prevent SL gap slippage.",
            )

        # 6a. Net-USD directional correlation cap (USDJPY is inverted vs EURUSD/GBPUSD/XAUUSD/US100)
        if signal.symbol in USD_DIRECTIONAL_EXPOSURE:
            sig_usd_dir = signal.direction * USD_DIRECTIONAL_EXPOSURE[signal.symbol]
            same_dir_usd = sum(
                1
                for sym, pos in state.open_positions.items()
                if sym in USD_DIRECTIONAL_EXPOSURE
                and sym != signal.symbol
                and (pos.direction * USD_DIRECTIONAL_EXPOSURE[sym]) == sig_usd_dir
            )
            if same_dir_usd >= self.config.max_correlated_usd_positions:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: USD correlation cap reached ({same_dir_usd}/{self.config.max_correlated_usd_positions} same-direction USD trades open).",
                )

        # 6b. Net-JPY directional correlation cap across USDJPY, EURJPY, GBPJPY
        if signal.symbol in JPY_DIRECTIONAL_EXPOSURE:
            sig_jpy_dir = signal.direction * JPY_DIRECTIONAL_EXPOSURE[signal.symbol]
            same_dir_jpy = sum(
                1
                for sym, pos in state.open_positions.items()
                if sym in JPY_DIRECTIONAL_EXPOSURE
                and sym != signal.symbol
                and (pos.direction * JPY_DIRECTIONAL_EXPOSURE[sym]) == sig_jpy_dir
            )
            if same_dir_jpy >= self.config.max_correlated_jpy_positions:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: JPY correlation cap reached ({same_dir_jpy}/{self.config.max_correlated_jpy_positions} same-direction JPY trades open).",
                )

        # 7. Model confidence threshold check
        if signal.confidence < self.config.min_confidence_threshold:
            return self._reject(
                mode,
                signal,
                f"REJECTED: Signal confidence {signal.confidence:.3f} below threshold {self.config.min_confidence_threshold:.3f}.",
            )

        if self.config.require_a_plus_only and signal.conviction_tier != "A_PLUS":
            return self._reject(
                mode,
                signal,
                f"REJECTED: Profile requires A_PLUS (AI-confirmed) setups only (got {signal.conviction_tier}).",
            )

        if signal.symbol in self.config.ai_only_symbols:
            is_ai_confirmed = (
                signal.conviction_tier == "A_PLUS"
                or signal.strategy_id == "AI_TripleBarrier_H1"
                or "_AI_" in signal.strategy_id
            )
            if not is_ai_confirmed:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: {signal.symbol} requires AI-confirmed setup (A_PLUS or AI_TripleBarrier_H1; got {signal.strategy_id}/{signal.conviction_tier}).",
                )

        # 8. Stop distance validation & live spread spike check
        stop_dist = abs(signal.entry_price - signal.stop_loss)
        if stop_dist <= 0:
            return self._reject(mode, signal, "REJECTED: Invalid zero stop-loss distance.")

        if signal.direction == 1 and signal.stop_loss >= signal.entry_price:
            return self._reject(mode, signal, "REJECTED: Long signal must have stop_loss < entry_price.")
        if signal.direction == -1 and signal.stop_loss <= signal.entry_price:
            return self._reject(mode, signal, "REJECTED: Short signal must have stop_loss > entry_price.")
        if signal.stop_loss <= 0.0 or signal.take_profit <= 0.0:
            return self._reject(mode, signal, "REJECTED: Invalid non-positive stop_loss or take_profit price.")
        if signal.direction == 1 and signal.take_profit <= signal.entry_price:
            return self._reject(mode, signal, "REJECTED: Long signal must have take_profit > entry_price.")
        if signal.direction == -1 and signal.take_profit >= signal.entry_price:
            return self._reject(mode, signal, "REJECTED: Short signal must have take_profit < entry_price.")

        if live_spec is not None and live_spec.spread_points > 0.0:
            spread_ratio = live_spec.spread_points / stop_dist
            if spread_ratio > self.config.max_spread_to_sl_ratio:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Spread spike guard ({spread_ratio:.1%} > {self.config.max_spread_to_sl_ratio:.1%} of SL distance).",
                )

        # 9. Conviction-tiered risk & portfolio heat cap
        base_pct = (
            self.config.standard_risk_per_trade_pct
            if signal.conviction_tier == "STANDARD"
            else self.config.risk_per_trade_pct
        )
        risk_pct = min(base_pct, self.config.max_risk_per_trade_pct)
        planned_risk = round(state.current_equity * risk_pct, 2)

        used_heat = sum(float(v) for k, v in state.open_risk_by_symbol.items() if k in state.open_positions)
        if used_heat > 0.0:
            max_heat = state.current_equity * self.config.max_portfolio_heat_pct
            remaining_heat = round(max_heat - used_heat, 2)
            if remaining_heat < max(state.current_equity * 0.001, 1.0):
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Portfolio heat cap reached (${used_heat:.2f}/${max_heat:.2f}).",
                )
            risk_amount = min(planned_risk, remaining_heat)
        else:
            risk_amount = planned_risk

        # 10. Lot sizing using live MT5 tick value when available, else static config spec
        spec = ALL_INSTRUMENTS.get(signal.symbol)
        value_per_point = 1.0
        if live_spec is not None and live_spec.tick_value > 0.0 and live_spec.tick_size > 0.0:
            derived_vpp = live_spec.tick_value / live_spec.tick_size
            expected_vpp = (
                live_spec.contract_size
                if live_spec.contract_size > 0.0
                else (spec.contract_size if spec is not None else 0.0)
            )
            is_synthetic = spec is not None and spec.category.startswith("synthetic_")
            if is_synthetic and expected_vpp > 0.0 and derived_vpp < (expected_vpp * 0.5):
                value_per_point = expected_vpp
            else:
                value_per_point = derived_vpp
            if self.config.force_min_lot:
                units = round(live_spec.min_lot, 4)
            else:
                raw_lots = risk_amount / max(stop_dist * value_per_point, 1e-12)
                step = max(live_spec.lot_step, 1e-4)
                stepped_lots = math.floor((raw_lots / step) + 1e-9) * step
                units = round(min(live_spec.max_lot, max(live_spec.min_lot, stepped_lots)), 4)
        elif spec is not None:
            value_per_point = spec.contract_size
            if self.config.force_min_lot:
                units = round(spec.min_lot, 4)
            else:
                raw_lots = risk_amount / max(stop_dist * value_per_point, 1e-12)
                stepped_lots = math.floor((raw_lots / spec.lot_step) + 1e-9) * spec.lot_step
                units = round(min(spec.max_lot, max(spec.min_lot, stepped_lots)), 4)
        else:
            units = round(risk_amount / stop_dist, 4)

        effective_risk = round(units * stop_dist * value_per_point, 2)
        if self.config.force_min_lot:
            max_allowed_risk = round(state.current_equity * self.config.max_risk_per_trade_pct, 2)
            if state.current_equity > 0.0 and effective_risk > max_allowed_risk:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Minimum lot effective SL risk (${effective_risk:.2f}) exceeds max cap (${max_allowed_risk:.2f}).",
                )
            max_heat = state.current_equity * self.config.max_portfolio_heat_pct
            if used_heat > 0.0 and (used_heat + effective_risk) > (max_heat + 1e-6):
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Portfolio heat cap reached (${used_heat + effective_risk:.2f}/${max_heat:.2f}).",
                )
            reported_risk = effective_risk
            reported_pct = effective_risk / max(state.current_equity, 1e-9)
        else:
            max_allowed_risk = round(max(state.current_equity * self.config.max_risk_per_trade_pct, risk_amount * 2.0), 2)
            if state.current_equity > 0.0 and effective_risk > max_allowed_risk:
                return self._reject(
                    mode,
                    signal,
                    f"REJECTED: Minimum lot effective SL risk (${effective_risk:.2f}) exceeds max cap (${max_allowed_risk:.2f}).",
                )
            reported_risk = risk_amount
            reported_pct = risk_pct

        return OrderDecision(
            approved=True,
            mode=mode,
            reason=(
                f"APPROVED ({mode.value}, {signal.conviction_tier}): Risking {reported_pct:.2%} "
                f"(${reported_risk:.2f}) with stop distance {stop_dist:.5f} ({units} lots)."
            ),
            position_size_units=units,
            risk_amount_currency=reported_risk,
            signal=signal,
        )

"""Broker adapter layer decoupling strategy/risk logic from Deriv MT5 or Deriv WebSocket execution."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from mero_trade.execution.risk import ExecutionMode, OrderDecision


class BrokerAdapter(ABC):
    """Abstract interface for signal notification and order execution."""

    @abstractmethod
    def dispatch_decision(self, decision: OrderDecision) -> Dict[str, Any]:
        """Execute or notify an approved OrderDecision according to its ExecutionMode."""

    @abstractmethod
    def trigger_kill_switch(self) -> Dict[str, Any]:
        """Close all open positions and halt automated trading."""


class PaperSignalBrokerAdapter(BrokerAdapter):
    """Paper-trading and multi-channel signal dispatcher for Demo validation."""

    def __init__(self) -> None:
        self.dispatched_log: List[Dict[str, Any]] = []
        self.active_orders: Dict[str, Dict[str, Any]] = {}

    def dispatch_decision(self, decision: OrderDecision) -> Dict[str, Any]:
        if not decision.approved:
            record = {
                "status": "BLOCKED_BY_RISK",
                "mode": decision.mode.value,
                "symbol": decision.signal.symbol,
                "reason": decision.reason,
            }
            self.dispatched_log.append(record)
            return record

        side = "BUY" if decision.signal.direction == 1 else "SELL"
        if decision.mode == ExecutionMode.SIGNAL_ONLY:
            record = {
                "status": "SIGNAL_PUBLISHED",
                "mode": decision.mode.value,
                "symbol": decision.signal.symbol,
                "side": side,
                "entry": decision.signal.entry_price,
                "sl": decision.signal.stop_loss,
                "tp": decision.signal.take_profit,
                "units": decision.position_size_units,
                "confidence": decision.signal.confidence,
            }
        elif decision.mode == ExecutionMode.SEMI_AUTO:
            record = {
                "status": "AWAITING_USER_CONFIRMATION",
                "mode": decision.mode.value,
                "symbol": decision.signal.symbol,
                "side": side,
                "entry": decision.signal.entry_price,
                "sl": decision.signal.stop_loss,
                "tp": decision.signal.take_profit,
                "units": decision.position_size_units,
                "confidence": decision.signal.confidence,
            }
        else:
            record = {
                "status": "ORDER_EXECUTED_DEMO",
                "mode": decision.mode.value,
                "symbol": decision.signal.symbol,
                "side": side,
                "entry": decision.signal.entry_price,
                "sl": decision.signal.stop_loss,
                "tp": decision.signal.take_profit,
                "units": decision.position_size_units,
                "confidence": decision.signal.confidence,
            }
            self.active_orders[decision.signal.symbol] = record

        self.dispatched_log.append(record)
        return record

    def trigger_kill_switch(self) -> Dict[str, Any]:
        closed_count = len(self.active_orders)
        self.active_orders.clear()
        record = {"status": "KILL_SWITCH_EXECUTED", "closed_positions": closed_count}
        self.dispatched_log.append(record)
        return record

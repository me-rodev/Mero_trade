"""Deriv MetaTrader 5 (MT5) Broker Execution Adapter with per-order queue, live account/position sync, and Demo guardrails."""

import csv
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mero_trade.config import MT5_BRIDGE_DIR
from mero_trade.data.mt5_client import HAS_MT5_PKG, get_mt5_common_files_dir, mt5
from mero_trade.execution.broker_base import BrokerAdapter
from mero_trade.execution.risk import AccountState, ExecutionMode, OrderDecision, TradeSignal


class MT5BrokerAdapter(BrokerAdapter):
    """Production & Demo MT5 adapter supporting per-order queue files and live MT5 position/balance sync."""

    MAGIC_NUMBER = 20261123

    def __init__(
        self,
        bridge_dir: Optional[Path] = None,
        allow_live_trading: bool = False,
        account_state: Optional[AccountState] = None,
    ) -> None:
        common = get_mt5_common_files_dir()
        candidate = bridge_dir or ((common / "mero_trade") if common else MT5_BRIDGE_DIR)
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            self.bridge_dir = candidate
        except (PermissionError, OSError):
            MT5_BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
            self.bridge_dir = MT5_BRIDGE_DIR

        self.inbox_dir = self.bridge_dir / "inbox"
        self.ack_dir = self.bridge_dir / "ack"
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.ack_dir.mkdir(parents=True, exist_ok=True)

        self.allow_live_trading = allow_live_trading
        self.account_state = account_state or AccountState()
        self.pending_approvals: Dict[str, OrderDecision] = {}
        self.active_orders: Dict[str, Dict[str, Any]] = {}
        self.mt5_positions_detail: List[Dict[str, Any]] = []
        self.audit_log: List[Dict[str, Any]] = []
        self._recently_dispatched_ts: Dict[str, float] = {}
        self._last_daily_reset_date: Optional[str] = None
        self._has_synced_once: bool = False
        self._pending_store_path = self.bridge_dir / "pending_approvals.json"
        self._load_persisted_pending()

    def _save_persisted_pending(self) -> None:
        try:
            self.bridge_dir.mkdir(parents=True, exist_ok=True)
            serializable = {}
            for oid, dec in self.pending_approvals.items():
                serializable[oid] = {
                    "approved": dec.approved,
                    "mode": dec.mode.value,
                    "reason": dec.reason,
                    "position_size_units": dec.position_size_units,
                    "risk_amount_currency": dec.risk_amount_currency,
                    "signal": {
                        "symbol": dec.signal.symbol,
                        "direction": dec.signal.direction,
                        "entry_price": dec.signal.entry_price,
                        "stop_loss": dec.signal.stop_loss,
                        "take_profit": dec.signal.take_profit,
                        "confidence": dec.signal.confidence,
                        "strategy_id": dec.signal.strategy_id,
                        "regime_label": dec.signal.regime_label,
                        "notes": dec.signal.notes,
                    },
                }
            self._pending_store_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _load_persisted_pending(self) -> None:
        if not self._pending_store_path.exists():
            return
        try:
            data = json.loads(self._pending_store_path.read_text(encoding="utf-8"))
            for oid, item in data.items():
                sig_d = item["signal"]
                sig = TradeSignal(**sig_d)
                self.pending_approvals[oid] = OrderDecision(
                    approved=bool(item["approved"]),
                    mode=ExecutionMode(item["mode"]),
                    reason=str(item["reason"]),
                    position_size_units=float(item["position_size_units"]),
                    risk_amount_currency=float(item["risk_amount_currency"]),
                    signal=sig,
                )
        except Exception:
            pass

    def _verify_demo_safety(self) -> Tuple[bool, str]:
        """Ensure real-money execution is blocked unless explicitly unlocked."""
        if self.allow_live_trading:
            return True, "Live trading explicitly unlocked."
        if HAS_MT5_PKG and mt5 is not None and mt5.initialize():
            info = mt5.account_info()
            if info is not None and getattr(info, "trade_mode", 0) != getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0):
                return False, "SECURITY BLOCK: Connected MT5 account is NOT a Demo account and allow_live_trading=False."
        return True, "Demo safety check passed."

    def _write_ea_inbox_command(
        self,
        order_id: str,
        cmd: str,
        symbol: str,
        lots: float,
        sl: float,
        tp: float,
        sl_dist: float = 0.0,
        tp_dist: float = 0.0,
    ) -> Path:
        """Atomically queue a per-order command CSV and optionally mirror legacy inbox if v2.00 EA is not yet active."""
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.inbox_dir / f"{order_id}.tmp"
        final_path = self.inbox_dir / f"{order_id}.csv"
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    order_id,
                    cmd,
                    symbol,
                    f"{lots:.4f}",
                    f"{sl:.5f}",
                    f"{tp:.5f}",
                    f"{sl_dist:.5f}",
                    f"{tp_dist:.5f}",
                ]
            )
        os.replace(tmp_path, final_path)

        # Seamless fallback for users who have not yet recompiled MeroTradeBridgeEA v2.00
        v2_active = (self.bridge_dir / "account_state.csv").exists()
        legacy_inbox = self.bridge_dir / "orders_inbox.csv"
        if not v2_active and not legacy_inbox.exists():
            with open(legacy_inbox, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([order_id, cmd, symbol, f"{lots:.4f}", f"{sl:.5f}", f"{tp:.5f}"])

        return final_path

    def wait_for_ack(self, order_id: str, wait_sec: float = 5.0) -> Optional[str]:
        """Poll per-order ack directory (and legacy orders_ack.csv fallback) until MT5 responds or timeout."""
        per_order_ack = self.ack_dir / f"{order_id}.csv"
        legacy_ack = self.bridge_dir / "orders_ack.csv"

        deadline = time.time() + wait_sec
        while time.time() < deadline:
            for ack_p in (per_order_ack, legacy_ack):
                try:
                    if ack_p.exists():
                        content = ack_p.read_text(encoding="utf-8").strip()
                        if order_id in content:
                            return content
                except OSError:
                    pass
            time.sleep(0.35)
        return None

    def sync_account_state(self, grace_period_sec: float = 15.0) -> Dict[str, Any]:
        """Reconcile Python AccountState and open_positions with live exports from MeroTradeBridgeEA v2.00."""
        acc_file = self.bridge_dir / "account_state.csv"
        pos_file = self.bridge_dir / "open_positions.csv"

        synced_acc = False
        balance = self.account_state.starting_balance
        equity = self.account_state.current_equity
        margin_free = equity

        if acc_file.exists():
            try:
                with open(acc_file, "r", newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    row = rows[-1]
                    balance = float(row.get("balance", balance))
                    equity = float(row.get("equity", equity))
                    margin_free = float(row.get("margin_free", equity))
                    if not self._has_synced_once:
                        self.account_state.starting_balance = balance
                        self.account_state.peak_equity = equity
                        self.account_state.daily_start_equity = equity
                        self._has_synced_once = True
                    self.account_state.current_equity = equity
                    self.account_state.peak_equity = max(self.account_state.peak_equity, equity)
                    today_utc = time.strftime("%Y-%m-%d", time.gmtime())
                    if self._last_daily_reset_date != today_utc:
                        self.account_state.daily_start_equity = equity
                        self._last_daily_reset_date = today_utc
                    synced_acc = True
            except (OSError, ValueError, KeyError):
                pass

        synced_pos = False
        live_positions: List[Dict[str, Any]] = []
        live_symbols: set[str] = set()
        if pos_file.exists():
            try:
                with open(pos_file, "r", newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    canon_sym = str(row.get("canonical_symbol", "")).strip()
                    if not canon_sym:
                        continue
                    pos_type = str(row.get("type", "BUY")).strip().upper()
                    vol = float(row.get("volume", 0.0))
                    p_open = float(row.get("price_open", 0.0))
                    sl_val = float(row.get("sl", 0.0))
                    tp_val = float(row.get("tp", 0.0))
                    profit_val = float(row.get("profit", 0.0))
                    ticket_val = str(row.get("ticket", ""))
                    comment_val = str(row.get("comment", ""))
                    live_symbols.add(canon_sym)
                    live_positions.append(
                        {
                            "ticket": ticket_val,
                            "symbol": canon_sym,
                            "broker_symbol": str(row.get("broker_symbol", canon_sym)),
                            "type": pos_type,
                            "volume": vol,
                            "price_open": p_open,
                            "sl": sl_val,
                            "tp": tp_val,
                            "profit": profit_val,
                            "comment": comment_val,
                        }
                    )
                    if canon_sym not in self.account_state.open_positions:
                        self.account_state.open_positions[canon_sym] = TradeSignal(
                            symbol=canon_sym,
                            direction=1 if pos_type == "BUY" else -1,
                            entry_price=p_open,
                            stop_loss=sl_val,
                            take_profit=tp_val,
                            confidence=0.55,
                            strategy_id="MT5_LIVE_SYNC",
                            notes=comment_val,
                        )
                    if canon_sym not in self.active_orders:
                        self.active_orders[canon_sym] = {
                            "order_id": comment_val.replace("MeroTrade:", "") or f"MT5-{ticket_val}",
                            "status": "OPEN_ON_MT5",
                            "symbol": canon_sym,
                            "side": pos_type,
                            "entry": p_open,
                            "sl": sl_val,
                            "tp": tp_val,
                            "units": vol,
                            "profit": profit_val,
                        }
                synced_pos = True
            except (OSError, ValueError, KeyError):
                pass

        if synced_pos:
            now = time.time()
            for sym in list(self.account_state.open_positions.keys()):
                if sym not in live_symbols:
                    dispatched_at = self._recently_dispatched_ts.get(sym, 0.0)
                    if (now - dispatched_at) >= grace_period_sec:
                        self.account_state.open_positions.pop(sym, None)
                        self.active_orders.pop(sym, None)
                        self._recently_dispatched_ts.pop(sym, None)

        self.mt5_positions_detail = live_positions
        return {
            "synced": synced_acc or synced_pos,
            "synced_account": synced_acc,
            "synced_positions": synced_pos,
            "balance": balance,
            "equity": equity,
            "margin_free": margin_free,
            "open_positions_count": len(self.account_state.open_positions),
            "positions": live_positions,
        }

    def _execute_on_mt5(self, order_id: str, decision: OrderDecision) -> Dict[str, Any]:
        safe, msg = self._verify_demo_safety()
        if not safe:
            rec = {
                "order_id": order_id,
                "status": "BLOCKED_BY_DEMO_GUARDRAIL",
                "symbol": decision.signal.symbol,
                "reason": msg,
            }
            self.audit_log.append(rec)
            return rec

        side = "BUY" if decision.signal.direction == 1 else "SELL"
        sl_dist = abs(decision.signal.entry_price - decision.signal.stop_loss)
        tp_dist = abs(decision.signal.take_profit - decision.signal.entry_price)
        inbox_path = self._write_ea_inbox_command(
            order_id=order_id,
            cmd=side,
            symbol=decision.signal.symbol,
            lots=decision.position_size_units,
            sl=decision.signal.stop_loss,
            tp=decision.signal.take_profit,
            sl_dist=sl_dist,
            tp_dist=tp_dist,
        )

        rec = {
            "order_id": order_id,
            "status": "ORDER_SENT_TO_MT5_DEMO",
            "mode": decision.mode.value,
            "symbol": decision.signal.symbol,
            "side": side,
            "entry": decision.signal.entry_price,
            "sl": decision.signal.stop_loss,
            "tp": decision.signal.take_profit,
            "units": decision.position_size_units,
            "risk_currency": decision.risk_amount_currency,
            "confidence": decision.signal.confidence,
            "bridge_inbox": str(inbox_path),
            "timestamp": int(time.time()),
        }
        self._recently_dispatched_ts[decision.signal.symbol] = time.time()
        self.active_orders[decision.signal.symbol] = rec
        self.account_state.open_positions[decision.signal.symbol] = decision.signal
        self.audit_log.append(rec)
        return rec

    def dispatch_decision(self, decision: OrderDecision) -> Dict[str, Any]:
        order_id = f"MERO-{uuid.uuid4().hex[:8].upper()}"
        if not decision.approved:
            rec = {
                "order_id": order_id,
                "status": "BLOCKED_BY_RISK",
                "mode": decision.mode.value,
                "symbol": decision.signal.symbol,
                "reason": decision.reason,
            }
            self.audit_log.append(rec)
            return rec

        side = "BUY" if decision.signal.direction == 1 else "SELL"
        if decision.mode == ExecutionMode.SIGNAL_ONLY:
            rec = {
                "order_id": order_id,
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
            self.audit_log.append(rec)
            return rec

        if decision.mode == ExecutionMode.SEMI_AUTO:
            self.pending_approvals[order_id] = decision
            self._save_persisted_pending()
            rec = {
                "order_id": order_id,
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
            self.audit_log.append(rec)
            return rec

        return self._execute_on_mt5(order_id, decision)

    def approve_pending_order(self, order_id: str) -> Dict[str, Any]:
        """Called when the user clicks [Approve & Execute] in Telegram or the Web Dashboard."""
        if self.account_state.kill_switch_engaged:
            return {
                "order_id": order_id,
                "status": "BLOCKED_KILL_SWITCH_ENGAGED",
                "reason": "Kill switch is engaged. Send /resume before approving orders.",
            }
        if order_id not in self.pending_approvals:
            return {"order_id": order_id, "status": "NOT_FOUND_OR_ALREADY_PROCESSED"}
        decision = self.pending_approvals.pop(order_id)
        self._save_persisted_pending()
        return self._execute_on_mt5(order_id, decision)

    def reject_pending_order(self, order_id: str) -> Dict[str, Any]:
        """Called when the user clicks [Reject Signal] in Telegram or the Web Dashboard."""
        if order_id not in self.pending_approvals:
            return {"order_id": order_id, "status": "NOT_FOUND_OR_ALREADY_PROCESSED"}
        decision = self.pending_approvals.pop(order_id)
        self._save_persisted_pending()
        rec = {
            "order_id": order_id,
            "status": "REJECTED_BY_USER",
            "symbol": decision.signal.symbol,
        }
        self.audit_log.append(rec)
        return rec

    def trigger_kill_switch(self) -> Dict[str, Any]:
        """Engage account kill switch, clear pending approvals, and instruct MT5 EA to close all positions."""
        self.account_state.kill_switch_engaged = True
        cancelled_pending = len(self.pending_approvals)
        closed_active = len(self.active_orders)
        self.pending_approvals.clear()
        self._save_persisted_pending()
        self.active_orders.clear()
        self.account_state.open_positions.clear()
        self._recently_dispatched_ts.clear()

        kill_id = f"KILL-{uuid.uuid4().hex[:6].upper()}"
        self._write_ea_inbox_command(kill_id, "KILL_SWITCH", "ALL", 0.0, 0.0, 0.0)

        rec = {
            "order_id": kill_id,
            "status": "KILL_SWITCH_EXECUTED",
            "closed_positions": closed_active,
            "cancelled_pending_signals": cancelled_pending,
            "kill_switch_engaged": True,
        }
        self.audit_log.append(rec)
        return rec

    def resume_trading(self) -> Dict[str, Any]:
        """Disengage the kill switch so new signals and approvals can resume."""
        was_engaged = self.account_state.kill_switch_engaged
        self.account_state.kill_switch_engaged = False
        rec = {
            "status": "TRADING_RESUMED",
            "was_kill_switch_engaged": was_engaged,
            "kill_switch_engaged": False,
            "timestamp": int(time.time()),
        }
        self.audit_log.append(rec)
        return rec

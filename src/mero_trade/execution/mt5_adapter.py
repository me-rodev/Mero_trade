"""Deriv MetaTrader 5 (MT5) Broker Execution Adapter with per-order queue, live account/position sync, and Demo guardrails."""

import csv
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mero_trade.config import ALL_INSTRUMENTS, APP_VERSION, MT5_BRIDGE_DIR
from mero_trade.data.mt5_client import HAS_MT5_PKG, get_mt5_common_files_dir, mt5
from mero_trade.execution.broker_base import BrokerAdapter
from mero_trade.execution.feedback import TradeFeedbackEngine
from mero_trade.execution.risk import (
    AccountState,
    ExecutionMode,
    LiveSymbolSpec,
    OrderDecision,
    RiskManager,
    TradeSignal,
)


class MT5BrokerAdapter(BrokerAdapter):
    """Production & Demo MT5 adapter supporting per-order queue files, persisted risk state, and live feedback."""

    MAGIC_NUMBER = 20261123

    def __init__(
        self,
        bridge_dir: Optional[Path] = None,
        allow_live_trading: bool = False,
        account_state: Optional[AccountState] = None,
        risk_manager: Optional[RiskManager] = None,
        feedback_engine: Optional[TradeFeedbackEngine] = None,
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
        self.risk_manager = risk_manager or RiskManager()
        self.feedback_engine = feedback_engine or TradeFeedbackEngine(
            bridge_dir=self.bridge_dir,
            cooldown_consecutive_losses=self.risk_manager.config.cooldown_consecutive_losses,
            cooldown_hours=self.risk_manager.config.cooldown_hours,
        )

        self.pending_approvals: Dict[str, OrderDecision] = {}
        self._pending_created_at: Dict[str, float] = {}
        self.active_orders: Dict[str, Dict[str, Any]] = {}
        self.mt5_positions_detail: List[Dict[str, Any]] = []
        self.live_symbol_specs: Dict[str, LiveSymbolSpec] = {}
        self.audit_log: List[Dict[str, Any]] = []
        self._recently_dispatched_ts: Dict[str, float] = {}
        self._last_daily_reset_date: Optional[str] = None
        self._has_synced_once: bool = False
        self._pending_store_path = self.bridge_dir / "pending_approvals.json"
        self._risk_state_path = self.bridge_dir / "risk_state.json"

        self._load_risk_state()
        self._load_persisted_pending()
        self.load_live_symbol_specs()

    def _load_risk_state(self) -> None:
        if not self._risk_state_path.exists():
            return
        try:
            data = json.loads(self._risk_state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "peak_equity" in data:
                self.account_state.starting_balance = float(data.get("starting_balance", self.account_state.starting_balance))
                self.account_state.peak_equity = float(data.get("peak_equity", self.account_state.peak_equity))
                self.account_state.daily_start_equity = float(
                    data.get("daily_start_equity", self.account_state.daily_start_equity)
                )
                self._last_daily_reset_date = data.get("last_daily_reset_date")
                self.account_state.kill_switch_engaged = bool(
                    data.get("kill_switch_engaged", self.account_state.kill_switch_engaged)
                )
                self._has_synced_once = True
        except (OSError, ValueError):
            pass

    def _save_risk_state(self) -> None:
        try:
            payload = {
                "starting_balance": round(float(self.account_state.starting_balance), 2),
                "current_equity": round(float(self.account_state.current_equity), 2),
                "peak_equity": round(float(self.account_state.peak_equity), 2),
                "daily_start_equity": round(float(self.account_state.daily_start_equity), 2),
                "last_daily_reset_date": self._last_daily_reset_date,
                "kill_switch_engaged": bool(self.account_state.kill_switch_engaged),
                "updated_epoch": int(time.time()),
            }
            self._risk_state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def load_live_symbol_specs(self) -> Dict[str, LiveSymbolSpec]:
        """Load live bid/ask/spread and broker contract specs exported by MeroTradeBridgeEA."""
        specs_file = self.bridge_dir / "symbol_specs.csv"
        if not specs_file.exists():
            return self.live_symbol_specs
        loaded: Dict[str, LiveSymbolSpec] = {}
        try:
            with open(specs_file, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    canon = str(row.get("canonical_symbol", "")).strip()
                    if not canon:
                        continue
                    loaded[canon] = LiveSymbolSpec(
                        symbol=canon,
                        bid=float(row.get("bid", 0.0) or 0.0),
                        ask=float(row.get("ask", 0.0) or 0.0),
                        spread_points=float(row.get("spread_points", 0.0) or 0.0),
                        point=float(row.get("point", 0.0) or 0.0),
                        tick_value=float(row.get("tick_value", 0.0) or 0.0),
                        tick_size=float(row.get("tick_size", 0.0) or 0.0),
                        contract_size=float(row.get("contract_size", 1.0) or 1.0),
                        min_lot=float(row.get("min_lot", 0.01) or 0.01),
                        lot_step=float(row.get("lot_step", 0.01) or 0.01),
                        max_lot=float(row.get("max_lot", 50.0) or 50.0),
                    )
            if loaded:
                self.live_symbol_specs = loaded
        except (OSError, ValueError):
            pass
        return self.live_symbol_specs

    def get_live_symbol_spec(self, symbol: str) -> Optional[LiveSymbolSpec]:
        """Return the latest MT5 LiveSymbolSpec snapshot for symbol if exported."""
        self.load_live_symbol_specs()
        return self.live_symbol_specs.get(symbol)

    def _save_persisted_pending(self) -> None:
        try:
            self.bridge_dir.mkdir(parents=True, exist_ok=True)
            serializable = {}
            for oid, dec in self.pending_approvals.items():
                serializable[oid] = {
                    "created_at": self._pending_created_at.get(oid, time.time()),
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
                        "conviction_tier": dec.signal.conviction_tier,
                        "atr": dec.signal.atr,
                        "h4_trend": dec.signal.h4_trend,
                        "tp_hit_prob": dec.signal.tp_hit_prob,
                        "expected_r": dec.signal.expected_r,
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
                sig_d = dict(item["signal"])
                sig = TradeSignal(
                    symbol=str(sig_d["symbol"]),
                    direction=int(sig_d["direction"]),
                    entry_price=float(sig_d["entry_price"]),
                    stop_loss=float(sig_d["stop_loss"]),
                    take_profit=float(sig_d["take_profit"]),
                    confidence=float(sig_d["confidence"]),
                    strategy_id=str(sig_d["strategy_id"]),
                    regime_label=str(sig_d.get("regime_label", "regime_0")),
                    notes=str(sig_d.get("notes", "")),
                    conviction_tier=str(sig_d.get("conviction_tier", "A_PLUS")),
                    atr=float(sig_d.get("atr", 0.0)),
                    h4_trend=int(sig_d.get("h4_trend", 0)),
                    tp_hit_prob=float(sig_d.get("tp_hit_prob", 0.0)),
                    expected_r=float(sig_d.get("expected_r", 0.0)),
                )
                self.pending_approvals[oid] = OrderDecision(
                    approved=bool(item["approved"]),
                    mode=ExecutionMode(item["mode"]),
                    reason=str(item["reason"]),
                    position_size_units=float(item["position_size_units"]),
                    risk_amount_currency=float(item["risk_amount_currency"]),
                    signal=sig,
                )
                self._pending_created_at[oid] = float(item.get("created_at", time.time()))
        except Exception:
            pass

    def _verify_demo_safety(self) -> Tuple[bool, str]:
        """Ensure real-money execution is blocked unless explicitly unlocked."""
        if self.allow_live_trading:
            return True, "Live trading explicitly unlocked."
        acc_file = self.bridge_dir / "account_state.csv"
        if acc_file.exists():
            try:
                with open(acc_file, "r", newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                if rows:
                    t_mode = int(float(rows[-1].get("trade_mode", 0) or 0))
                    if t_mode != 0:
                        return (
                            False,
                            f"SECURITY BLOCK: Connected MT5 bridge account is NOT Demo (trade_mode={t_mode}) and allow_live_trading=False.",
                        )
            except (OSError, ValueError):
                pass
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
        """Atomically queue a per-order command CSV with UTC creation timestamp and legacy fallback."""
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.inbox_dir / f"{order_id}.tmp"
        final_path = self.inbox_dir / f"{order_id}.csv"
        created_epoch = int(time.time())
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
                    str(created_epoch),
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

    def get_mt5_heartbeat_status(self, max_stale_sec: float = 90.0) -> Tuple[bool, float]:
        """Check whether Deriv MT5 EA has updated account_state.csv within max_stale_sec."""
        acc_file = self.bridge_dir / "account_state.csv"
        if not acc_file.exists():
            return False, -1.0
        try:
            age_sec = max(0.0, time.time() - acc_file.stat().st_mtime)
            return age_sec <= float(max_stale_sec), age_sec
        except OSError:
            return False, -1.0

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

        self.load_live_symbol_specs()
        feedback_sync = self.feedback_engine.sync_closed_trades()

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
                    sl_at_be = (
                        sl_val > 0.0
                        and ((pos_type == "BUY" and sl_val >= p_open) or (pos_type == "SELL" and sl_val <= p_open))
                    )
                    if sl_at_be:
                        est_risk = 0.0
                    elif canon_sym in self.account_state.open_risk_by_symbol:
                        est_risk = float(self.account_state.open_risk_by_symbol[canon_sym])
                    elif sl_val > 0.0:
                        live_sp = self.live_symbol_specs.get(canon_sym)
                        cfg_sp = ALL_INSTRUMENTS.get(canon_sym)
                        if live_sp and live_sp.tick_value > 0.0 and live_sp.tick_size > 0.0:
                            val_pt = live_sp.tick_value / live_sp.tick_size
                            is_syn = cfg_sp is not None and cfg_sp.category.startswith("synthetic_")
                            if is_syn and live_sp.contract_size > 0.0 and val_pt < (live_sp.contract_size * 0.5):
                                val_pt = live_sp.contract_size
                        elif cfg_sp is not None:
                            val_pt = cfg_sp.contract_size
                        else:
                            val_pt = 1.0
                        est_risk = round(abs(p_open - sl_val) * vol * val_pt, 2)
                    else:
                        est_risk = 0.0
                    self.account_state.open_risk_by_symbol[canon_sym] = est_risk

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

        mt5_online, stale_sec = self.get_mt5_heartbeat_status(max_stale_sec=90.0)

        if synced_pos and mt5_online:
            now = time.time()
            for sym in list(self.account_state.open_positions.keys()):
                if sym not in live_symbols:
                    dispatched_at = self._recently_dispatched_ts.get(sym, 0.0)
                    if (now - dispatched_at) >= grace_period_sec:
                        self.account_state.open_positions.pop(sym, None)
                        self.account_state.open_risk_by_symbol.pop(sym, None)
                        self.active_orders.pop(sym, None)
                        self._recently_dispatched_ts.pop(sym, None)

        if synced_acc:
            self._save_risk_state()

        self.mt5_positions_detail = live_positions
        return {
            "synced": synced_acc or synced_pos,
            "synced_account": synced_acc,
            "synced_positions": synced_pos,
            "mt5_online": mt5_online,
            "stale_seconds": round(stale_sec, 1),
            "balance": balance,
            "equity": equity,
            "margin_free": margin_free,
            "open_positions_count": len(self.account_state.open_positions),
            "open_risk_total": round(sum(self.account_state.open_risk_by_symbol.values()), 2),
            "positions": live_positions,
            "feedback_sync": feedback_sync,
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
        self.account_state.open_risk_by_symbol[decision.signal.symbol] = float(decision.risk_amount_currency)
        self.feedback_engine.register_order(
            order_id=order_id,
            symbol=decision.signal.symbol,
            strategy_id=decision.signal.strategy_id,
            conviction_tier=decision.signal.conviction_tier,
            entry_price=decision.signal.entry_price,
            sl=decision.signal.stop_loss,
            tp=decision.signal.take_profit,
            app_version=APP_VERSION,
        )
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
            self._pending_created_at[order_id] = time.time()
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
        """Re-validate TTL, price drift, cooldowns, and RiskManager limits before executing an approved order."""
        if self.account_state.kill_switch_engaged:
            return {
                "order_id": order_id,
                "status": "BLOCKED_KILL_SWITCH_ENGAGED",
                "reason": "Kill switch is engaged. Send /resume before approving orders.",
            }
        if order_id not in self.pending_approvals:
            return {"order_id": order_id, "status": "NOT_FOUND_OR_ALREADY_PROCESSED"}

        decision = self.pending_approvals[order_id]
        if (self.bridge_dir / "account_state.csv").exists():
            mt5_online, stale_sec = self.get_mt5_heartbeat_status(max_stale_sec=90.0)
            if not mt5_online:
                stale_min = max(1, int(stale_sec // 60))
                rec = {
                    "order_id": order_id,
                    "status": "MT5_TERMINAL_OFFLINE",
                    "symbol": decision.signal.symbol,
                    "reason": (
                        f"Deriv MT5 / MeroTradeBridgeEA has been offline for {stale_min}m. "
                        "Open Deriv MT5, attach MeroTradeBridgeEA v3.12, and turn Algo Trading GREEN before approving."
                    ),
                }
                self.audit_log.append(rec)
                return rec

        created_at = self._pending_created_at.get(order_id, time.time())
        age_sec = time.time() - created_at
        if age_sec > float(self.risk_manager.config.signal_ttl_sec):
            self.pending_approvals.pop(order_id, None)
            self._pending_created_at.pop(order_id, None)
            self._save_persisted_pending()
            rec = {
                "order_id": order_id,
                "status": "EXPIRED_SIGNAL_TTL",
                "symbol": decision.signal.symbol,
                "reason": f"Pending signal expired after {int(age_sec // 60)}m (limit {self.risk_manager.config.signal_ttl_sec // 60}m).",
            }
            self.audit_log.append(rec)
            return rec

        live_spec = self.get_live_symbol_spec(decision.signal.symbol)
        if live_spec is not None and decision.signal.atr > 0.0:
            live_px = live_spec.ask if decision.signal.direction == 1 else live_spec.bid
            max_drift = decision.signal.atr * self.risk_manager.config.max_entry_drift_atr
            if live_px > 0.0 and abs(live_px - decision.signal.entry_price) > max_drift:
                self.pending_approvals.pop(order_id, None)
                self._pending_created_at.pop(order_id, None)
                self._save_persisted_pending()
                rec = {
                    "order_id": order_id,
                    "status": "EXPIRED_PRICE_DRIFT",
                    "symbol": decision.signal.symbol,
                    "reason": (
                        f"Price moved too far since signal ({live_px} vs {decision.signal.entry_price}; "
                        f"limit {max_drift:.4f})."
                    ),
                }
                self.audit_log.append(rec)
                return rec

        in_cd, cd_reason = self.feedback_engine.is_in_cooldown(decision.signal.symbol, decision.signal.strategy_id)
        recheck = self.risk_manager.evaluate_signal(
            decision.signal,
            self.account_state,
            mode=decision.mode,
            live_spec=live_spec,
            cooldown_reason=cd_reason if in_cd else None,
        )
        if not recheck.approved:
            self.pending_approvals.pop(order_id, None)
            self._pending_created_at.pop(order_id, None)
            self._save_persisted_pending()
            rec = {
                "order_id": order_id,
                "status": "BLOCKED_BY_RISK",
                "symbol": decision.signal.symbol,
                "reason": recheck.reason,
            }
            self.audit_log.append(rec)
            return rec

        self.pending_approvals.pop(order_id, None)
        self._pending_created_at.pop(order_id, None)
        self._save_persisted_pending()
        return self._execute_on_mt5(order_id, recheck)

    def reject_pending_order(self, order_id: str) -> Dict[str, Any]:
        """Called when the user clicks [Reject Signal] in Telegram or the Web Dashboard."""
        if order_id not in self.pending_approvals:
            return {"order_id": order_id, "status": "NOT_FOUND_OR_ALREADY_PROCESSED"}
        decision = self.pending_approvals.pop(order_id)
        self._pending_created_at.pop(order_id, None)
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
        self._pending_created_at.clear()
        self._save_persisted_pending()
        self.active_orders.clear()
        self.account_state.open_positions.clear()
        self.account_state.open_risk_by_symbol.clear()
        self._recently_dispatched_ts.clear()
        self._save_risk_state()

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
        self._save_risk_state()
        rec = {
            "status": "TRADING_RESUMED",
            "was_kill_switch_engaged": was_engaged,
            "kill_switch_engaged": False,
            "timestamp": int(time.time()),
        }
        self.audit_log.append(rec)
        return rec

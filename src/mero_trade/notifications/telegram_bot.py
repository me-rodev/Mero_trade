"""Interactive Telegram Signal & Execution Control Bot supporting Approve, Reject, and 2-step Kill Switch confirmation."""

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from mero_trade.config import REPORTS_DIR
from mero_trade.execution.mt5_adapter import MT5BrokerAdapter
from mero_trade.execution.risk import OrderDecision


class TelegramSignalBot:
    """Formats and dispatches trading signals with inline interactive control buttons to Telegram."""

    def __init__(
        self,
        adapter: MT5BrokerAdapter,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        outbox_path: Optional[Path] = None,
    ) -> None:
        self.adapter = adapter
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")
        self.outbox_path = outbox_path or (REPORTS_DIR / "telegram_outbox.json")
        self.messages_sent: List[Dict[str, Any]] = []
        self._pending_kill_token: Optional[str] = None
        self._pending_kill_expires_at: float = 0.0

    def format_signal_card(self, order_record: Dict[str, Any], decision: OrderDecision, timeframe: str = "H1") -> str:
        """Render a rich HTML signal card for Telegram."""
        sig = decision.signal
        side_emoji = "🟢 BUY" if sig.direction == 1 else "🔴 SELL"
        stop_dist = abs(sig.entry_price - sig.stop_loss)
        tp_dist = abs(sig.take_profit - sig.entry_price)
        rr_ratio = (tp_dist / stop_dist) if stop_dist > 0 else 0.0
        h4_str = "BULL ↑" if sig.h4_trend == 1 else ("BEAR ↓" if sig.h4_trend == -1 else "RANGE ↔")
        a_pct = self.adapter.risk_manager.config.risk_per_trade_pct
        s_pct = self.adapter.risk_manager.config.standard_risk_per_trade_pct
        tier_label = f"A+ ({a_pct:.2%} Risk)" if sig.conviction_tier == "A_PLUS" else f"STANDARD ({s_pct:.2%} Risk)"
        tp_line = (
            f"<b>TP-Hit Prob / Exp R:</b> <code>{sig.tp_hit_prob:.1%}</code> | <code>{sig.expected_r:+.2f}R</code>\n"
            if sig.tp_hit_prob > 0.0
            else ""
        )
        news_line = f"<b>Macro / News:</b> <code>{sig.news_context}</code>\n" if sig.news_context else ""

        return (
            f"<b>📊 MERO TRADE AI SIGNAL [{timeframe}]</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Instrument:</b> <code>{sig.symbol}</code>\n"
            f"<b>Action:</b> {side_emoji} ({decision.mode.value})\n"
            f"<b>Strategy / Model:</b> <code>{sig.strategy_id}</code>\n"
            f"<b>H4 Bias:</b> <code>{h4_str}</code> | <b>Tier:</b> <code>{tier_label}</code>\n"
            f"<b>Market Regime:</b> <code>{sig.regime_label}</code>\n"
            f"<b>Calibrated Confidence:</b> <b>{sig.confidence:.1%}</b>\n"
            f"{tp_line}"
            f"{news_line}"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Entry Price:</b> <code>{sig.entry_price}</code>\n"
            f"<b>Stop Loss (SL):</b> <code>{sig.stop_loss}</code>\n"
            f"<b>Take Profit (TP):</b> <code>{sig.take_profit}</code>\n"
            f"<b>Reward / Risk:</b> <code>1 : {rr_ratio:.2f}</code>\n"
            f"<b>Position Size:</b> <code>{decision.position_size_units} lots</code> "
            f"(Risk: <code>${decision.risk_amount_currency:.2f}</code>)\n"
            f"<b>Trade Mgmt:</b> <code>BE @ +1.0R | Trail @ +1.3R | 45m TTL</code>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Order ID:</b> <code>{order_record['order_id']}</code>\n"
            f"<b>Status:</b> <code>{order_record['status']}</code>"
        )

    def build_inline_keyboard(self, order_id: str, status: str) -> Dict[str, Any]:
        """Construct Telegram inline_keyboard payload solely for pending user order approvals."""
        if status == "AWAITING_USER_CONFIRMATION":
            return {
                "inline_keyboard": [
                    [
                        {"text": "✅ Approve Demo Order", "callback_data": f"approve:{order_id}"},
                        {"text": "❌ Reject Signal", "callback_data": f"reject:{order_id}"},
                    ]
                ]
            }
        return {"inline_keyboard": []}

    def request_kill_switch(self, ttl_sec: float = 30.0) -> str:
        """Create a short-lived confirmation token before closing all open positions."""
        token = uuid.uuid4().hex[:6].upper()
        self._pending_kill_token = token
        self._pending_kill_expires_at = time.time() + ttl_sec
        return token

    def build_kill_confirm_keyboard(self, kill_token: str) -> Dict[str, Any]:
        """Construct the explicit 2-step confirmation keyboard for Emergency Kill Switch."""
        return {
            "inline_keyboard": [
                [
                    {"text": "⚠️ YES, CLOSE ALL DEMO POSITIONS", "callback_data": f"confirm_kill:{kill_token}"},
                    {"text": "↩️ Cancel (Keep Trades Open)", "callback_data": f"cancel_kill:{kill_token}"},
                ]
            ]
        }

    def publish_decision(self, decision: OrderDecision, timeframe: str = "H1") -> Dict[str, Any]:
        """Dispatch an OrderDecision through the MT5 adapter and broadcast the interactive Telegram alert."""
        order_rec = self.adapter.dispatch_decision(decision)
        order_id = order_rec["order_id"]
        html_text = self.format_signal_card(order_rec, decision, timeframe=timeframe)
        reply_markup = self.build_inline_keyboard(order_id, order_rec["status"])

        payload: Dict[str, Any] = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "order_id": order_id,
            "chat_id": self.chat_id or "LOCAL_DEMO_OUTBOX",
            "parse_mode": "HTML",
            "text": html_text,
            "reply_markup": reply_markup,
            "adapter_status": order_rec["status"],
            "delivered_live_telegram": False,
        }

        if self.bot_token and self.chat_id:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            tg_msg: Dict[str, Any] = {
                "chat_id": self.chat_id,
                "text": html_text,
                "parse_mode": "HTML",
            }
            if reply_markup.get("inline_keyboard"):
                tg_msg["reply_markup"] = reply_markup
            req_body = json.dumps(tg_msg).encode("utf-8")
            for attempt, backoff in enumerate((0.6, 1.5, 0.0)):
                req = urllib.request.Request(url, data=req_body, headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=8) as resp:
                        payload["delivered_live_telegram"] = resp.status == 200
                        payload.pop("delivery_error", None)
                        break
                except urllib.error.HTTPError as exc:
                    payload["delivery_error"] = str(exc)
                    if exc.code == 429 and backoff > 0.0:
                        time.sleep(backoff)
                        continue
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    payload["delivery_error"] = str(exc)
                    if backoff > 0.0:
                        time.sleep(backoff)
                        continue
                    break
                except Exception as exc:
                    payload["delivery_error"] = str(exc)
                    break

        self.messages_sent.append(payload)
        self._persist_outbox()
        return payload

    def handle_callback(self, callback_data: str) -> Dict[str, Any]:
        """Process an incoming button press from Telegram (approve:<id>, reject:<id>, or 2-step kill callbacks)."""
        if callback_data == "kill_switch":
            res = {
                "status": "KILL_SWITCH_CONFIRMATION_REQUIRED",
                "message": "Direct 1-tap kill switch is disabled for safety. Send /kill and tap Confirm within 30s to close all positions.",
            }
        elif callback_data.startswith("confirm_kill:"):
            tok = callback_data.split(":", 1)[1]
            now = time.time()
            if self._pending_kill_token and tok == self._pending_kill_token and now <= self._pending_kill_expires_at:
                self._pending_kill_token = None
                self._pending_kill_expires_at = 0.0
                res = self.adapter.trigger_kill_switch()
            else:
                if self._pending_kill_token and now > self._pending_kill_expires_at:
                    self._pending_kill_token = None
                    self._pending_kill_expires_at = 0.0
                res = {
                    "status": "KILL_SWITCH_EXPIRED_OR_INVALID",
                    "message": "Kill switch confirmation expired or invalid. No positions were closed.",
                }
        elif callback_data.startswith("cancel_kill:"):
            tok = callback_data.split(":", 1)[1]
            if self._pending_kill_token == tok:
                self._pending_kill_token = None
                self._pending_kill_expires_at = 0.0
            res = {
                "status": "KILL_SWITCH_CANCELLED",
                "message": "Kill switch cancelled. All open positions remain untouched.",
            }
        elif callback_data.startswith("approve:"):
            order_id = callback_data.split(":", 1)[1]
            res = self.adapter.approve_pending_order(order_id)
        elif callback_data.startswith("reject:"):
            order_id = callback_data.split(":", 1)[1]
            res = self.adapter.reject_pending_order(order_id)
        else:
            res = {"status": "UNKNOWN_CALLBACK", "callback_data": callback_data}

        self.messages_sent.append(
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "callback_processed": callback_data,
                "result": res,
            }
        )
        self._persist_outbox()
        return res

    def _persist_outbox(self) -> None:
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.outbox_path, "w", encoding="utf-8") as f:
            json.dump(self.messages_sent, f, indent=2)

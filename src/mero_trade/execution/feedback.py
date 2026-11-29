"""Closed-trade telemetry ingestion, per-strategy performance tracking, and automatic cooldown engine."""

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ClosedTradeRecord:
    """Normalized record of a closed Deriv MT5 deal belonging to Mero Trade."""

    deal_ticket: str
    epoch: int
    order_id: str
    symbol: str
    strategy_id: str
    side: str
    volume: float
    price_close: float
    profit: float
    swap: float
    commission: float
    net_pnl: float
    close_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TradeFeedbackEngine:
    """Tracks live MT5 closed deals per (symbol, strategy) and enforces automatic loss cooldowns."""

    def __init__(
        self,
        bridge_dir: Path,
        cooldown_consecutive_losses: int = 2,
        cooldown_hours: float = 12.0,
    ) -> None:
        self.bridge_dir = bridge_dir
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_consecutive_losses = max(1, int(cooldown_consecutive_losses))
        self.cooldown_hours = max(0.5, float(cooldown_hours))

        self.registry_path = self.bridge_dir / "order_registry.json"
        self.state_path = self.bridge_dir / "feedback_state.json"

        self.order_registry: Dict[str, Dict[str, Any]] = {}
        self.processed_deals: List[str] = []
        self._processed_set: set[str] = set()
        self.stats_by_pair: Dict[str, Dict[str, Any]] = {}
        self.cooldowns: Dict[str, Dict[str, Any]] = {}
        self.recent_trades: List[Dict[str, Any]] = []
        self._load_state()

    @staticmethod
    def _pair_key(symbol: str, strategy_id: str) -> str:
        return f"{symbol}::{strategy_id}"

    @staticmethod
    def _clean_order_id(raw_id: str) -> str:
        val = str(raw_id or "").strip()
        if val.startswith("MeroTrade:"):
            val = val.split(":", 1)[1].strip()
        return val

    def _load_state(self) -> None:
        if self.registry_path.exists():
            try:
                loaded = json.loads(self.registry_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.order_registry = loaded
            except (OSError, ValueError):
                pass

        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.processed_deals = [str(x) for x in data.get("processed_deals", [])]
                    self._processed_set = set(self.processed_deals)
                    self.stats_by_pair = dict(data.get("stats_by_pair", {}))
                    self.cooldowns = dict(data.get("cooldowns", {}))
                    self.recent_trades = list(data.get("recent_trades", []))
            except (OSError, ValueError):
                pass

    def _save_registry(self) -> None:
        try:
            if len(self.order_registry) > 500:
                keys = list(self.order_registry.keys())[-500:]
                self.order_registry = {k: self.order_registry[k] for k in keys}
            self.registry_path.write_text(json.dumps(self.order_registry, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _save_state(self) -> None:
        try:
            payload = {
                "processed_deals": self.processed_deals[-1000:],
                "stats_by_pair": self.stats_by_pair,
                "cooldowns": self.cooldowns,
                "recent_trades": self.recent_trades[-200:],
                "updated_epoch": int(time.time()),
            }
            self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def register_order(
        self,
        order_id: str,
        symbol: str,
        strategy_id: str,
        conviction_tier: str,
        entry_price: float,
        sl: float,
        tp: float,
    ) -> None:
        """Persist order-to-strategy attribution so closed deals can update strategy stats."""
        clean_id = self._clean_order_id(order_id)
        if not clean_id:
            return
        self.order_registry[clean_id] = {
            "order_id": clean_id,
            "symbol": symbol,
            "strategy_id": strategy_id,
            "conviction_tier": conviction_tier,
            "entry_price": float(entry_price),
            "sl": float(sl),
            "tp": float(tp),
            "registered_at": int(time.time()),
        }
        self._save_registry()

    def _prune_expired_cooldowns(self, now_ts: Optional[float] = None) -> bool:
        now = time.time() if now_ts is None else now_ts
        expired = [k for k, v in self.cooldowns.items() if now >= float(v.get("until_epoch", 0.0))]
        for k in expired:
            self.cooldowns.pop(k, None)
        return len(expired) > 0

    def is_in_cooldown(self, symbol: str, strategy_id: str) -> Tuple[bool, str]:
        """Return (True, human_reason) if (symbol, strategy_id) is currently muted after consecutive losses."""
        pruned = self._prune_expired_cooldowns()
        if pruned:
            self._save_state()
        key = self._pair_key(symbol, strategy_id)
        entry = self.cooldowns.get(key)
        if not entry:
            return False, ""
        remaining_min = max(1, int((float(entry.get("until_epoch", 0.0)) - time.time()) / 60.0))
        streak = int(entry.get("consecutive_losses", self.cooldown_consecutive_losses))
        return True, f"{streak} consecutive losses; {remaining_min}m remaining"

    def reset_cooldowns(self) -> int:
        """Manually clear all active strategy cooldowns and streak locks."""
        cleared = len(self.cooldowns)
        self.cooldowns.clear()
        for st in self.stats_by_pair.values():
            st["consecutive_losses"] = 0
        self._save_state()
        return cleared

    def sync_closed_trades(self) -> Dict[str, Any]:
        """Ingest new deals from MT5 closed_trades.csv, update attribution stats, and enforce cooldowns."""
        closed_csv = self.bridge_dir / "closed_trades.csv"
        if not closed_csv.exists():
            pruned = self._prune_expired_cooldowns()
            if pruned:
                self._save_state()
            return {"synced": False, "new_deals": 0, "active_cooldowns": len(self.cooldowns)}

        new_rows: List[ClosedTradeRecord] = []
        try:
            with open(closed_csv, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ticket = str(row.get("deal_ticket", "")).strip()
                    if not ticket or ticket in self._processed_set:
                        continue
                    order_id = self._clean_order_id(str(row.get("order_id", "")))
                    symbol = str(row.get("canonical_symbol") or row.get("symbol") or "").strip()
                    if not symbol:
                        continue
                    reg = self.order_registry.get(order_id, {})
                    strategy_id = str(reg.get("strategy_id") or row.get("strategy_id") or "MT5_LEGACY").strip()
                    epoch = int(float(row.get("epoch", 0) or 0))
                    side = str(row.get("side", "")).strip().upper()
                    vol = float(row.get("volume", 0.0) or 0.0)
                    p_close = float(row.get("price_close", 0.0) or 0.0)
                    profit = float(row.get("profit", 0.0) or 0.0)
                    swap = float(row.get("swap", 0.0) or 0.0)
                    commission = float(row.get("commission", 0.0) or 0.0)
                    net_pnl = round(profit + swap + commission, 2)
                    close_reason = str(row.get("close_reason", "UNKNOWN")).strip().upper()
                    new_rows.append(
                        ClosedTradeRecord(
                            deal_ticket=ticket,
                            epoch=epoch,
                            order_id=order_id,
                            symbol=symbol,
                            strategy_id=strategy_id,
                            side=side,
                            volume=vol,
                            price_close=p_close,
                            profit=profit,
                            swap=swap,
                            commission=commission,
                            net_pnl=net_pnl,
                            close_reason=close_reason,
                        )
                    )
        except (OSError, ValueError):
            return {"synced": False, "new_deals": 0, "active_cooldowns": len(self.cooldowns)}

        new_rows.sort(key=lambda r: (r.epoch, r.deal_ticket))
        now = time.time()
        window_sec = self.cooldown_hours * 3600.0

        for rec in new_rows:
            self._processed_set.add(rec.deal_ticket)
            self.processed_deals.append(rec.deal_ticket)
            key = self._pair_key(rec.symbol, rec.strategy_id)
            st = self.stats_by_pair.setdefault(
                key,
                {
                    "symbol": rec.symbol,
                    "strategy_id": rec.strategy_id,
                    "wins": 0,
                    "losses": 0,
                    "gross_profit": 0.0,
                    "gross_loss": 0.0,
                    "net_pnl": 0.0,
                    "consecutive_losses": 0,
                    "last_close_epoch": 0,
                    "last_close_reason": "",
                },
            )
            st["last_close_epoch"] = max(int(st.get("last_close_epoch", 0)), rec.epoch)
            st["last_close_reason"] = rec.close_reason
            st["net_pnl"] = round(float(st["net_pnl"]) + rec.net_pnl, 2)

            if rec.net_pnl > 0.0:
                st["wins"] = int(st["wins"]) + 1
                st["gross_profit"] = round(float(st["gross_profit"]) + rec.net_pnl, 2)
                st["consecutive_losses"] = 0
                self.cooldowns.pop(key, None)
            elif rec.net_pnl < 0.0 or rec.close_reason == "SL":
                st["losses"] = int(st["losses"]) + 1
                st["gross_loss"] = round(float(st["gross_loss"]) + abs(rec.net_pnl), 2)
                st["consecutive_losses"] = int(st["consecutive_losses"]) + 1
                if st["consecutive_losses"] >= self.cooldown_consecutive_losses:
                    # Only lock future entries when loss occurred within active cooldown window (not legacy backlog)
                    if rec.epoch <= 0 or (now - rec.epoch) <= window_sec:
                        until_ts = now + window_sec
                    else:
                        until_ts = rec.epoch + window_sec
                    if until_ts > now:
                        self.cooldowns[key] = {
                            "symbol": rec.symbol,
                            "strategy_id": rec.strategy_id,
                            "until_epoch": until_ts,
                            "consecutive_losses": st["consecutive_losses"],
                            "reason": f"Auto-muted after {st['consecutive_losses']} consecutive losses",
                        }

            self.recent_trades.append(rec.to_dict())

        self._prune_expired_cooldowns(now)
        if new_rows or self.state_path.exists():
            self._save_state()

        return {
            "synced": True,
            "new_deals": len(new_rows),
            "active_cooldowns": len(self.cooldowns),
        }

    def get_performance_summary(self) -> Dict[str, Any]:
        """Aggregate live closed-trade performance metrics across all attributed pairs."""
        self._prune_expired_cooldowns()
        total_wins = sum(int(s.get("wins", 0)) for s in self.stats_by_pair.values())
        total_losses = sum(int(s.get("losses", 0)) for s in self.stats_by_pair.values())
        total_trades = total_wins + total_losses
        gross_profit = round(sum(float(s.get("gross_profit", 0.0)) for s in self.stats_by_pair.values()), 2)
        gross_loss = round(sum(float(s.get("gross_loss", 0.0)) for s in self.stats_by_pair.values()), 2)
        net_pnl = round(sum(float(s.get("net_pnl", 0.0)) for s in self.stats_by_pair.values()), 2)
        win_rate = (total_wins / total_trades) if total_trades > 0 else 0.0
        pf = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        return {
            "total_trades": total_trades,
            "wins": total_wins,
            "losses": total_losses,
            "win_rate": round(win_rate, 4),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "net_pnl": net_pnl,
            "profit_factor": round(pf, 2) if pf != float("inf") else 99.0,
            "active_cooldowns": list(self.cooldowns.values()),
            "by_pair": sorted(self.stats_by_pair.values(), key=lambda x: float(x.get("net_pnl", 0.0)), reverse=True),
        }

    def format_performance_html(self) -> str:
        """Render concise Telegram HTML report of live closed-trade performance and cooldowns."""
        summary = self.get_performance_summary()
        lines = [
            "<b>📊 MERO TRADE LIVE PERFORMANCE &amp; FEEDBACK</b>",
            "━━━━━━━━━━━━━━━━━━━━",
            f"<b>Closed Deals:</b> <code>{summary['total_trades']}</code> "
            f"(<code>{summary['wins']}W</code> / <code>{summary['losses']}L</code>, "
            f"WR: <code>{summary['win_rate']:.1%}</code>)",
            f"<b>Net Realized PnL:</b> <code>${summary['net_pnl']:+.2f}</code> | "
            f"<b>Profit Factor:</b> <code>{summary['profit_factor']:.2f}</code>",
        ]

        if summary["by_pair"]:
            lines.append("<b>By Symbol / Strategy:</b>")
            for pair in summary["by_pair"][:8]:
                t_cnt = int(pair["wins"]) + int(pair["losses"])
                lines.append(
                    f"  • <b>{pair['symbol']}</b> [<code>{pair['strategy_id']}</code>]: "
                    f"<code>{pair['wins']}W/{pair['losses']}L</code> ({t_cnt}) | "
                    f"<code>${float(pair['net_pnl']):+.2f}</code>"
                )
        else:
            lines.append("<i>No closed Mero Trade deals synced yet from closed_trades.csv.</i>")

        lines.append("━━━━━━━━━━━━━━━━━━━━")
        if summary["active_cooldowns"]:
            lines.append("<b>⏸️ Active Loss Cooldowns:</b>")
            for cd in summary["active_cooldowns"]:
                rem_min = max(1, int((float(cd["until_epoch"]) - time.time()) / 60.0))
                lines.append(
                    f"  • <b>{cd['symbol']}</b> [<code>{cd['strategy_id']}</code>]: "
                    f"<code>{rem_min}m left</code> ({cd['consecutive_losses']} losses)"
                )
            lines.append("<i>Use /reset_cooldown if you intentionally want to clear mutes.</i>")
        else:
            lines.append("<b>Cooldowns:</b> <code>None active</code>")
        return "\n".join(lines)

"""Closed-trade telemetry ingestion, version-attributed performance tracking, and automatic cooldown engine."""

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from mero_trade.config import APP_VERSION, infer_release_version


def _version_sort_key(version: str, max_epoch: int = 0) -> Tuple[int, Tuple[int, ...], int]:
    """Return a monotonic sort key placing newest releases first and legacy v2.x last."""
    ver = str(version or "").strip()
    if not ver or ver == "v2.x_legacy":
        return (0, (0,), max_epoch)
    head = ver.lstrip("vV").split("-", 1)[0]
    nums: List[int] = []
    for part in head.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
    if not nums:
        return (1, (0,), max_epoch)
    # Distinguish v3.1.0-v3.1.1 as slightly newer than plain v3.1.0 if both ever appear
    patch_boost = 1 if "-" in ver else 0
    return (1, tuple(nums) + (patch_boost,), max_epoch)


def _compute_pf(gross_profit: float, gross_loss: float) -> float:
    if gross_loss > 0.0:
        return round(gross_profit / gross_loss, 2)
    return 99.0 if gross_profit > 0.0 else 0.0


def _accumulate_deal(bucket: Dict[str, Any], net_pnl: float, close_reason: str) -> None:
    bucket["net_pnl"] = round(float(bucket.get("net_pnl", 0.0)) + net_pnl, 2)
    if net_pnl > 0.0:
        bucket["wins"] = int(bucket.get("wins", 0)) + 1
        bucket["gross_profit"] = round(float(bucket.get("gross_profit", 0.0)) + net_pnl, 2)
    elif net_pnl < 0.0 or close_reason.upper() == "SL":
        bucket["losses"] = int(bucket.get("losses", 0)) + 1
        bucket["gross_loss"] = round(float(bucket.get("gross_loss", 0.0)) + abs(net_pnl), 2)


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
    app_version: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TradeFeedbackEngine:
    """Tracks live MT5 closed deals per (symbol, strategy, version) and enforces automatic loss cooldowns."""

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

    def _resolve_trade_version(
        self,
        order_id: str,
        strategy_id: str,
        close_epoch: int = 0,
        existing_version: str = "",
    ) -> str:
        clean_id = self._clean_order_id(order_id)
        reg = self.order_registry.get(clean_id, {})
        explicit = str(existing_version or reg.get("app_version") or "").strip()
        reg_ep = int(reg.get("registered_at", 0) or 0)
        return infer_release_version(
            registered_epoch=reg_ep,
            strategy_id=strategy_id,
            explicit_version=explicit,
        )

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
                    raw_trades = list(data.get("recent_trades", []))
                    for tr in raw_trades:
                        if isinstance(tr, dict):
                            tr["app_version"] = self._resolve_trade_version(
                                order_id=str(tr.get("order_id", "")),
                                strategy_id=str(tr.get("strategy_id", "")),
                                close_epoch=int(tr.get("epoch", 0) or 0),
                                existing_version=str(tr.get("app_version", "")),
                            )
                            self.recent_trades.append(tr)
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
                "recent_trades": self.recent_trades[-1000:],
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
        app_version: Optional[str] = None,
    ) -> None:
        """Persist order-to-strategy and release-version attribution for future closed-deal reports."""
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
            "app_version": str(app_version or APP_VERSION),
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
                    app_ver = self._resolve_trade_version(order_id=order_id, strategy_id=strategy_id, close_epoch=epoch)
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
                            app_version=app_ver,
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
        pf = _compute_pf(gross_profit, gross_loss)
        return {
            "total_trades": total_trades,
            "wins": total_wins,
            "losses": total_losses,
            "win_rate": round(win_rate, 4),
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "net_pnl": net_pnl,
            "profit_factor": pf,
            "active_cooldowns": list(self.cooldowns.values()),
            "by_pair": sorted(self.stats_by_pair.values(), key=lambda x: float(x.get("net_pnl", 0.0)), reverse=True),
        }

    def get_version_performance_summary(self) -> Dict[str, Any]:
        """Aggregate closed-trade performance segmented by Mero Trade release version and optimal pairs."""
        by_ver: Dict[str, Dict[str, Any]] = {}
        symbol_versions: Dict[str, Dict[str, Dict[str, Any]]] = {}
        enriched_deals: List[Dict[str, Any]] = []

        for raw in self.recent_trades:
            if not isinstance(raw, dict):
                continue
            sym = str(raw.get("symbol", "")).strip()
            if not sym:
                continue
            strat = str(raw.get("strategy_id", "MT5_LEGACY")).strip()
            ep = int(raw.get("epoch", 0) or 0)
            ver = self._resolve_trade_version(
                order_id=str(raw.get("order_id", "")),
                strategy_id=strat,
                close_epoch=ep,
                existing_version=str(raw.get("app_version", "")),
            )
            net_pnl = round(float(raw.get("net_pnl", 0.0) or 0.0), 2)
            close_reason = str(raw.get("close_reason", "UNKNOWN")).strip().upper()

            deal_copy = dict(raw)
            deal_copy["app_version"] = ver
            enriched_deals.append(deal_copy)

            vb = by_ver.setdefault(
                ver,
                {
                    "version": ver,
                    "wins": 0,
                    "losses": 0,
                    "gross_profit": 0.0,
                    "gross_loss": 0.0,
                    "net_pnl": 0.0,
                    "max_epoch": 0,
                    "symbols": {},
                    "pairs": {},
                },
            )
            vb["max_epoch"] = max(int(vb["max_epoch"]), ep)
            _accumulate_deal(vb, net_pnl, close_reason)

            sb = vb["symbols"].setdefault(sym, {"symbol": sym, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0, "net_pnl": 0.0})
            _accumulate_deal(sb, net_pnl, close_reason)

            pk = self._pair_key(sym, strat)
            pb = vb["pairs"].setdefault(
                pk,
                {"symbol": sym, "strategy_id": strat, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0, "net_pnl": 0.0},
            )
            _accumulate_deal(pb, net_pnl, close_reason)

            sv = symbol_versions.setdefault(sym, {}).setdefault(
                ver,
                {"version": ver, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0, "net_pnl": 0.0, "max_epoch": 0},
            )
            sv["max_epoch"] = max(int(sv["max_epoch"]), ep)
            _accumulate_deal(sv, net_pnl, close_reason)

        versions_list: List[Dict[str, Any]] = []
        for ver, vb in sorted(
            by_ver.items(),
            key=lambda item: _version_sort_key(item[0], int(item[1]["max_epoch"])),
            reverse=True,
        ):
            t_cnt = int(vb["wins"]) + int(vb["losses"])
            by_symbol = []
            for sb in sorted(vb["symbols"].values(), key=lambda x: float(x["net_pnl"]), reverse=True):
                s_cnt = int(sb["wins"]) + int(sb["losses"])
                by_symbol.append(
                    {
                        "symbol": sb["symbol"],
                        "wins": int(sb["wins"]),
                        "losses": int(sb["losses"]),
                        "trades": s_cnt,
                        "win_rate": round((int(sb["wins"]) / s_cnt) if s_cnt > 0 else 0.0, 4),
                        "net_pnl": round(float(sb["net_pnl"]), 2),
                    }
                )
            by_pair = []
            for pb in sorted(vb["pairs"].values(), key=lambda x: float(x["net_pnl"]), reverse=True):
                p_cnt = int(pb["wins"]) + int(pb["losses"])
                by_pair.append(
                    {
                        "symbol": pb["symbol"],
                        "strategy_id": pb["strategy_id"],
                        "wins": int(pb["wins"]),
                        "losses": int(pb["losses"]),
                        "trades": p_cnt,
                        "net_pnl": round(float(pb["net_pnl"]), 2),
                    }
                )
            versions_list.append(
                {
                    "version": ver,
                    "total_trades": t_cnt,
                    "wins": int(vb["wins"]),
                    "losses": int(vb["losses"]),
                    "win_rate": round((int(vb["wins"]) / t_cnt) if t_cnt > 0 else 0.0, 4),
                    "gross_profit": round(float(vb["gross_profit"]), 2),
                    "gross_loss": round(float(vb["gross_loss"]), 2),
                    "net_pnl": round(float(vb["net_pnl"]), 2),
                    "profit_factor": _compute_pf(float(vb["gross_profit"]), float(vb["gross_loss"])),
                    "by_symbol": by_symbol,
                    "by_pair": by_pair,
                }
            )

        optimal_by_symbol: List[Dict[str, Any]] = []
        for sym, ver_map in symbol_versions.items():
            best_row = max(
                ver_map.values(),
                key=lambda x: (
                    float(x["net_pnl"]),
                    (int(x["wins"]) / max(1, int(x["wins"]) + int(x["losses"]))),
                    _version_sort_key(str(x["version"]), int(x["max_epoch"])),
                ),
            )
            b_cnt = int(best_row["wins"]) + int(best_row["losses"])
            optimal_by_symbol.append(
                {
                    "symbol": sym,
                    "best_version": best_row["version"],
                    "wins": int(best_row["wins"]),
                    "losses": int(best_row["losses"]),
                    "trades": b_cnt,
                    "win_rate": round((int(best_row["wins"]) / b_cnt) if b_cnt > 0 else 0.0, 4),
                    "net_pnl": round(float(best_row["net_pnl"]), 2),
                    "versions_tested": len(ver_map),
                }
            )
        optimal_by_symbol.sort(key=lambda x: float(x["net_pnl"]), reverse=True)

        recent_deals = sorted(
            enriched_deals,
            key=lambda d: (int(d.get("epoch", 0) or 0), str(d.get("deal_ticket", ""))),
            reverse=True,
        )
        return {
            "versions": versions_list,
            "optimal_version_by_symbol": optimal_by_symbol,
            "recent_deals": recent_deals,
        }

    def _match_version_entry(self, versions: List[Dict[str, Any]], version_filter: str) -> Optional[Dict[str, Any]]:
        q = str(version_filter or "").strip().lower().lstrip("v")
        if not q:
            return None
        for entry in versions:
            if str(entry["version"]).lower().lstrip("v") == q:
                return entry
        for entry in versions:
            if str(entry["version"]).lower().lstrip("v").startswith(q):
                return entry
        return None

    def format_performance_html(self, version_filter: Optional[str] = None) -> str:
        """Render Telegram HTML report with version-by-version attribution, optimal pairs, and latest trades."""
        summary = self.get_performance_summary()
        ver_summary = self.get_version_performance_summary()
        versions = ver_summary["versions"]

        lines = [
            "<b>📊 MERO TRADE LIVE PERFORMANCE &amp; FEEDBACK</b>",
            "━━━━━━━━━━━━━━━━━━━━",
            f"<b>Active Build:</b> <code>{APP_VERSION}</code> | "
            f"<b>Closed Deals:</b> <code>{summary['total_trades']}</code> "
            f"(<code>{summary['wins']}W/{summary['losses']}L</code>, WR: <code>{summary['win_rate']:.1%}</code>)",
            f"<b>Net Realized PnL:</b> <code>${summary['net_pnl']:+.2f}</code> | "
            f"<b>Profit Factor:</b> <code>{summary['profit_factor']:.2f}</code>",
        ]

        if version_filter:
            matched = self._match_version_entry(versions, version_filter)
            lines.append("━━━━━━━━━━━━━━━━━━━━")
            if matched is None:
                avail = ", ".join(v["version"] for v in versions) or "None"
                lines.append(
                    f"<i>No trades matched version <code>{version_filter}</code>. "
                    f"Available: <code>{avail}</code></i>"
                )
            else:
                lines.append(
                    f"<b>🔎 VERSION DEEP DIVE: {matched['version']}</b>\n"
                    f"• <b>Summary:</b> <code>{matched['wins']}W/{matched['losses']}L</code> "
                    f"({matched['total_trades']}, WR <code>{matched['win_rate']:.1%}</code>) | "
                    f"<code>${matched['net_pnl']:+.2f}</code> | PF <code>{matched['profit_factor']:.2f}</code>"
                )
                if matched["by_pair"]:
                    lines.append("<b>By Symbol / Strategy:</b>")
                    for pair in matched["by_pair"]:
                        p_cnt = int(pair["wins"]) + int(pair["losses"])
                        lines.append(
                            f"  • <b>{pair['symbol']}</b> [<code>{pair['strategy_id']}</code>]: "
                            f"<code>{pair['wins']}W/{pair['losses']}L</code> ({p_cnt}) | "
                            f"<code>${float(pair['net_pnl']):+.2f}</code>"
                        )
                ver_deals = [d for d in ver_summary["recent_deals"] if d.get("app_version") == matched["version"]][:15]
                if ver_deals:
                    lines.append(f"<b>Latest {len(ver_deals)} Closed Deals ({matched['version']}):</b>")
                    for tr in ver_deals:
                        side_short = str(tr.get("side", "")).replace("_CLOSED", "")
                        lines.append(
                            f"  • <b>{tr['symbol']}</b> {side_short} <code>${float(tr['net_pnl']):+.2f}</code> "
                            f"(<code>{tr.get('close_reason', '')}</code>)"
                        )
        elif versions:
            lines.append("━━━━━━━━━━━━━━━━━━━━")
            lines.append("<b>📦 Breakdown by Release Version:</b>")
            for ver in versions:
                lines.append(
                    f"• <b>{ver['version']}</b>: <code>{ver['wins']}W/{ver['losses']}L</code> "
                    f"({ver['total_trades']}, WR <code>{ver['win_rate']:.1%}</code>) | "
                    f"<code>${ver['net_pnl']:+.2f}</code> | PF <code>{ver['profit_factor']:.2f}</code>"
                )
                sym_items = [
                    f"<code>{s['symbol']}</code> {s['wins']}W/{s['losses']}L <code>${s['net_pnl']:+.2f}</code>"
                    for s in ver["by_symbol"]
                ]
                for idx in range(0, len(sym_items), 3):
                    lines.append("   " + " | ".join(sym_items[idx : idx + 3]))

            opt_list = ver_summary["optimal_version_by_symbol"]
            if opt_list:
                lines.append("━━━━━━━━━━━━━━━━━━━━")
                lines.append("<b>🏆 Optimal Version per Pair:</b>")
                for opt in opt_list:
                    lines.append(
                        f"  • <b>{opt['symbol']}</b> → <code>{opt['best_version']}</code>: "
                        f"<code>{opt['wins']}W/{opt['losses']}L</code> | <code>${opt['net_pnl']:+.2f}</code>"
                    )

            latest = ver_summary["recent_deals"][:8]
            if latest:
                lines.append("━━━━━━━━━━━━━━━━━━━━")
                lines.append("<b>🕒 Latest Closed Trades (Last 8):</b>")
                for tr in latest:
                    side_short = str(tr.get("side", "")).replace("_CLOSED", "")
                    lines.append(
                        f"  • [<code>{tr['app_version']}</code>] <b>{tr['symbol']}</b> {side_short} "
                        f"<code>${float(tr['net_pnl']):+.2f}</code> (<code>{tr.get('close_reason', '')}</code>)"
                    )
        elif summary["by_pair"]:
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
        lines.append("<i>Tip: Send /performance v3.1.3 for a single-version deep dive.</i>")
        return "\n".join(lines)

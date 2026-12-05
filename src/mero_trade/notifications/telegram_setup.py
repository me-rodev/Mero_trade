"""Interactive Telegram Bot setup, live H1 AI scanner daemon, mode switching, and MT5 execution callbacks."""

import argparse
from dataclasses import replace
import json
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from mero_trade.config import (
    ALL_INSTRUMENTS,
    APP_VERSION,
    AccountProfile,
    DEFAULT_LIVE_PORTFOLIO,
    ENV_FILE_PATH,
    MT5_BRIDGE_DIR,
    REPORTS_DIR,
    get_account_profile,
    load_dotenv_file,
)
from mero_trade.data.mt5_client import get_mt5_common_files_dir
from mero_trade.data.news_client import MacroNewsEngine
from mero_trade.execution.mt5_adapter import MT5BrokerAdapter
from mero_trade.execution.risk import AccountState, ExecutionMode, RiskManager
from mero_trade.ml.live_scanner import LiveH1Scanner, LiveSignalCandidate, symbol_price_decimals
from mero_trade.notifications.telegram_bot import TelegramSignalBot

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mero_trade.telegram_setup")


def _tg_api_call(token: str, method: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 8) -> Dict[str, Any]:
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    last_exc: Optional[Exception] = None
    for backoff in (0.6, 1.5, 0.0):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 429 and backoff > 0.0:
                time.sleep(backoff)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if backoff > 0.0:
                time.sleep(backoff)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Telegram API call failed unexpectedly.")


def _clear_inline_keyboard(token: str, chat_id: str, message_id: Optional[int]) -> None:
    """Remove stale inline keyboard buttons after a callback is processed."""
    if token and chat_id and message_id is not None:
        try:
            _tg_api_call(
                token,
                "editMessageReplyMarkup",
                {"chat_id": chat_id, "message_id": message_id, "reply_markup": {"inline_keyboard": []}},
            )
        except Exception:
            pass


def split_html_chunks(text: str, max_len: int = 3800) -> List[str]:
    """Split long HTML messages cleanly on newline boundaries below Telegram's 4096-char ceiling."""
    if len(text) <= max_len:
        return [text]
    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_len = 0
    for line in text.splitlines():
        add_len = len(line) + (1 if cur_lines else 0)
        if cur_lines and (cur_len + add_len) > max_len:
            chunks.append("\n".join(cur_lines))
            cur_lines = []
            cur_len = 0
        if len(line) > max_len:
            if cur_lines:
                chunks.append("\n".join(cur_lines))
                cur_lines = []
                cur_len = 0
            for start in range(0, len(line), max_len):
                chunks.append(line[start : start + max_len])
        else:
            cur_lines.append(line)
            cur_len += len(line) + (1 if len(cur_lines) > 1 else 0)
    if cur_lines:
        chunks.append("\n".join(cur_lines))
    return chunks or [text[:max_len]]


def _send_html_chunked(token: str, chat_id: str, text: str) -> None:
    """Deliver multi-chunk HTML messages sequentially to Telegram."""
    for part in split_html_chunks(text):
        _tg_api_call(token, "sendMessage", {"chat_id": chat_id, "text": part, "parse_mode": "HTML"})


def save_chat_id_to_env(chat_id: str, env_key: str = "TELEGRAM_CHAT_ID") -> None:
    """Persist discovered Telegram chat ID into local .env file."""
    os.environ[env_key] = chat_id
    if ENV_FILE_PATH.exists():
        lines = ENV_FILE_PATH.read_text(encoding="utf-8").splitlines()
        new_lines = []
        replaced = False
        for line in lines:
            if line.strip().startswith(f"{env_key}="):
                new_lines.append(f"{env_key}={chat_id}")
                replaced = True
            else:
                new_lines.append(line)
        if not replaced:
            new_lines.append(f"{env_key}={chat_id}")
        ENV_FILE_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def sync_inbox_to_mt5_common(adapter: MT5BrokerAdapter, bridge_subfolder: str = "mero_trade") -> None:
    """Atomically sync all per-order inbox files (and legacy inbox) to MetaQuotes Common/Files/<bridge_subfolder>."""
    common = get_mt5_common_files_dir()
    if common is None:
        return
    dst_dir = common / bridge_subfolder
    if adapter.bridge_dir.resolve() == dst_dir.resolve():
        return
    dst_inbox_dir = dst_dir / "inbox"
    try:
        dst_inbox_dir.mkdir(parents=True, exist_ok=True)
        for src_file in adapter.inbox_dir.glob("*.csv"):
            tmp_dst = dst_inbox_dir / f"{src_file.stem}.tmp"
            final_dst = dst_inbox_dir / src_file.name
            shutil.copy2(src_file, tmp_dst)
            os.replace(tmp_dst, final_dst)
        src_legacy = adapter.bridge_dir / "orders_inbox.csv"
        dst_legacy = dst_dir / "orders_inbox.csv"
        if src_legacy.exists():
            shutil.copy2(src_legacy, dst_legacy)
    except OSError:
        pass


MT5_RETCODE_HINTS: Dict[str, str] = {
    "EXECUTED_OK": "✅ Order executed on your Deriv MT5 Demo account!",
    "FAILED_10027": "⚠️ MT5 Retcode 10027 (Autotrading disabled by client): Press Ctrl+E or click 'Algo Trading' in MT5 so it turns GREEN.",
    "FAILED_10014": "⚠️ MT5 Retcode 10014 (Invalid lot volume).",
    "FAILED_10016": "⚠️ MT5 Retcode 10016 (Invalid SL/TP stop distance).",
    "FAILED_10018": "⚠️ MT5 Retcode 10018 (Market is currently closed).",
    "FAILED_10019": "⚠️ MT5 Retcode 10019 (Insufficient free margin on Demo account).",
    "EXPIRED_STALE_INBOX": "⌛ Order arrived at MT5 >3m late and was skipped for safety.",
}


def format_mt5_ack_explanation(ack: Optional[str]) -> str:
    if not ack:
        return "⏳ Pending EA timer poll (ensure MeroTradeBridgeEA v3.12 is attached to 1 open chart and Algo Trading is GREEN)."
    for code, hint in MT5_RETCODE_HINTS.items():
        if code in ack:
            return f"<code>{ack}</code>\n{hint}"
    return f"<code>{ack}</code>"


def wait_for_mt5_ack(adapter: MT5BrokerAdapter, order_id: str, wait_sec: float = 5.0) -> Optional[str]:
    """Wait for per-order MT5 acknowledgement via adapter or MetaQuotes Common/Files fallback."""
    ack = adapter.wait_for_ack(order_id, wait_sec=min(2.5, wait_sec))
    if ack:
        return ack
    common = get_mt5_common_files_dir()
    if common is not None and adapter.bridge_dir.resolve() != (common / "mero_trade").resolve():
        per_order_ack = common / "mero_trade" / "ack" / f"{order_id}.csv"
        legacy_ack = common / "mero_trade" / "orders_ack.csv"
        deadline = time.time() + max(0.5, wait_sec - 2.5)
        while time.time() < deadline:
            for p in (per_order_ack, legacy_ack):
                try:
                    if p.exists():
                        content = p.read_text(encoding="utf-8").strip()
                        if order_id in content:
                            return content
                except OSError:
                    pass
            time.sleep(0.35)
    return None


def build_welcome_html(
    bot_username: str,
    mode: ExecutionMode,
    max_positions: int,
    sync_info: Optional[Dict[str, Any]] = None,
    profile: Optional[AccountProfile] = None,
    risk_manager: Optional[RiskManager] = None,
    allow_live: bool = False,
) -> str:
    prof = profile or get_account_profile("demo")
    rc = risk_manager.config if risk_manager is not None else prof.risk_config
    equity_str = f"${sync_info['equity']:,.2f}" if sync_info and sync_info.get("synced") else f"${prof.default_starting_balance:,.2f} (waiting MT5)"
    open_cnt = sync_info.get("open_positions_count", 0) if sync_info else 0
    syn_cnt = sum(1 for s in prof.portfolio if ALL_INSTRUMENTS[s].category.startswith("synthetic_"))
    fin_cnt = len(prof.portfolio) - syn_cnt
    if fin_cnt > 0 and syn_cnt > 0:
        port_desc = f"{fin_cnt} Financial + {syn_cnt} Deriv Synthetics"
    elif syn_cnt > 0:
        port_desc = f"{syn_cnt} Volatility Indices ({', '.join(prof.portfolio)})"
    else:
        port_desc = f"{fin_cnt} Financial Pairs"
    lot_tag = "MIN-LOT | " if rc.force_min_lot else ""
    tier_tag = " | A+ ONLY" if rc.require_a_plus_only else ""
    live_tag = "REAL/DEMO UNLOCKED" if allow_live else "DEMO GUARDED"
    risk_str = (
        f"min_lot (cap <code>{rc.max_risk_per_trade_pct:.0%}</code>) | <code>{rc.max_portfolio_heat_pct:.0%}</code> heat | "
        f"<code>{rc.daily_loss_limit_pct:.0%}</code> daily | <code>{rc.max_drawdown_breaker_pct:.0%}</code> DD"
        if rc.force_min_lot
        else f"<code>{rc.standard_risk_per_trade_pct:.2%}–{rc.risk_per_trade_pct:.2%}</code>/trade | "
        f"<code>{rc.max_portfolio_heat_pct:.1%}</code> heat | <code>{rc.daily_loss_limit_pct:.1%}</code> daily | "
        f"<code>{rc.max_drawdown_breaker_pct:.1%}</code> DD"
    )
    return (
        f"<b>🤖 Mero Trade {APP_VERSION} AI &amp; MT5 Control (@{bot_username})</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"✅ <b>Profile:</b> <code>{prof.label}</code> (<code>{lot_tag}{live_tag}{tier_tag}</code>)\n"
        f"✅ <b>Deriv MT5 Bridge:</b> <code>MeroTradeBridgeEA v3.12+</code> (<code>{prof.bridge_subfolder}</code>)\n"
        f"✅ <b>Engine:</b> <code>H4+H1 Confluence</code> | <code>Triple-Barrier AI</code> | <code>Macro News Guard</code>\n"
        f"✅ <b>Execution Mode:</b> <code>{mode.value}</code>\n"
        f"✅ <b>Account Equity:</b> <code>{equity_str}</code> | <b>Open Slots:</b> <code>{open_cnt}/{max_positions}</code> (max {rc.max_synthetic_open_positions} syn / {rc.max_jump_open_positions} jump)\n"
        f"✅ <b>Portfolio ({len(prof.portfolio)} pairs):</b> <code>{port_desc}</code>\n"
        f"✅ <b>Risk Guardrails:</b> {risk_str}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Commands:</b>\n"
        f"• /scan — Multi-timeframe H4+H1 scan across all {len(prof.portfolio)} markets\n"
        f"• /news — Upcoming USD/EUR economic calendar &amp; live macro sentiment\n"
        f"• /signal [SYMBOL] — Evaluate H4+H1 setup (e.g. <code>/signal XAUUSD</code>)\n"
        f"• /status — Live balance, portfolio heat, open trades &amp; cooldowns\n"
        f"• /performance [ver] — All-version PnL, optimal pairs &amp; recent trades\n"
        f"• /reset_cooldown — Clear strategy loss cooldown locks\n"
        f"• /mode [semi|auto|signal] — Switch execution mode\n"
        f"• /kill — Request Emergency Kill Switch (2-step confirmation required)\n"
        f"• /resume — Re-enable trading after a Kill Switch"
    )


def format_scan_summary_html(candidates: List[LiveSignalCandidate]) -> str:
    """Render grouped H4+H1 portfolio scan summary organized cleanly across 4 asset buckets."""
    lines = [
        f"<b>🔎 LIVE DERIV MT5 H4+H1 SCAN ({len(candidates)} MARKETS)</b>",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    buckets: List[Tuple[str, List[LiveSignalCandidate]]] = [
        ("🌍 Macro Financial (News-Guarded)", []),
        ("⚡ Volatility Indices", []),
        ("💥 Boom / Crash / Step", []),
        ("🦘 Jump Indices", []),
    ]
    for cand in candidates:
        spec = ALL_INSTRUMENTS.get(cand.symbol)
        cat = spec.category if spec else ""
        if not cat.startswith("synthetic_"):
            buckets[0][1].append(cand)
        elif cat == "synthetic_continuous":
            buckets[1][1].append(cand)
        elif cat in ("synthetic_jump_drift", "synthetic_step"):
            buckets[2][1].append(cand)
        else:
            buckets[3][1].append(cand)

    for header, group in buckets:
        if not group:
            continue
        lines.append(f"\n<b>{header}:</b>")
        for cand in group:
            if cand.data_source != "deriv_mt5_ea_bridge_live":
                lines.append(
                    f"• <b>{cand.symbol}</b> 📡 <code>Waiting for MT5 EA (no live bars)</code> — /signal_{cand.symbol}"
                )
                continue
            decimals = symbol_price_decimals(cand.symbol)
            h4_icon = "H4↑" if cand.h4_trend == 1 else ("H4↓" if cand.h4_trend == -1 else "H4↔")
            tier_tag = " [A+]" if cand.conviction_tier == "A_PLUS" else (" [STD]" if cand.conviction_tier == "STANDARD" else "")
            if cand.direction == 1:
                sig_badge = f"🟢 BUY{tier_tag}"
            elif cand.direction == -1:
                sig_badge = f"🔴 SELL{tier_tag}"
            else:
                sig_badge = f"⚪ {cand.strategy_id}"
            lines.append(
                f"• <b>{cand.symbol}</b> {sig_badge} | <code>{h4_icon}</code> ADX <code>{cand.adx_14:.0f}</code> | "
                f"Px <code>{cand.entry_price:.{decimals}f}</code> | TP <b>{cand.tp_hit_prob:.0%}</b> — /signal_{cand.symbol}"
            )

    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<i>Tap any <code>/signal_SYMBOL</code> link to inspect setup (neutral bars stay flat).</i>")
    return "\n".join(lines)


def format_status_html(
    state: AccountState,
    adapter: MT5BrokerAdapter,
    rm: RiskManager,
    mode: ExecutionMode,
    sync_info: Dict[str, Any],
    profile: Optional[AccountProfile] = None,
) -> str:
    prof = profile or get_account_profile("demo")
    open_cnt = len(state.open_positions)
    max_pos = rm.config.max_open_positions
    pos_lines = []
    if adapter.mt5_positions_detail:
        for p in adapter.mt5_positions_detail:
            pos_lines.append(
                f"  • <code>#{p['ticket']}</code> <b>{p['symbol']}</b> {p['type']} "
                f"<code>{p['volume']:.2f} lots</code> (PnL: <code>${p['profit']:+.2f}</code>)"
            )
    elif state.open_positions:
        for sym, sig in state.open_positions.items():
            side = "BUY" if sig.direction == 1 else "SELL"
            pos_lines.append(f"  • <b>{sym}</b> {side} (pending sync)")
    else:
        pos_lines.append("  • None")

    heat_used = sum(float(v) for k, v in state.open_risk_by_symbol.items() if k in state.open_positions)
    max_heat = state.current_equity * rm.config.max_portfolio_heat_pct
    perf = adapter.feedback_engine.get_performance_summary()
    cd_cnt = len(perf["active_cooldowns"])

    if sync_info.get("synced"):
        if sync_info.get("mt5_online", True):
            sync_badge = f"Live MT5 Synced ({prof.bridge_subfolder})"
        else:
            stale_min = max(1, int(float(sync_info.get("stale_seconds", 0.0)) // 60))
            sync_badge = f"⚠️ MT5 EA OFFLINE (last sync {stale_min}m ago)"
    else:
        sync_badge = f"Local State ({prof.bridge_subfolder})"
    return (
        f"<b>📈 MERO TRADE {APP_VERSION} ACCOUNT STATUS</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"<b>Profile:</b> <code>{prof.label}</code>\n"
        f"<b>Sync Source:</b> <code>{sync_badge}</code>\n"
        f"<b>Execution Mode:</b> <code>{mode.value}</code>\n"
        f"<b>Balance / Equity:</b> <code>${sync_info.get('balance', state.starting_balance):,.2f}</code> / "
        f"<code>${state.current_equity:,.2f}</code>\n"
        f"<b>Free Margin:</b> <code>${sync_info.get('margin_free', state.current_equity):,.2f}</code>\n"
        f"<b>Portfolio Heat:</b> <code>${heat_used:.2f} / ${max_heat:.2f}</code>\n"
        f"<b>Concurrent Positions:</b> <code>{open_cnt} / {max_pos}</code> (max <code>{rm.config.max_synthetic_open_positions}</code> syn, <code>{rm.config.max_jump_open_positions}</code> jump)\n"
        + "\n".join(pos_lines)
        + f"\n<b>Closed Deals:</b> <code>{perf['wins']}W/{perf['losses']}L (${perf['net_pnl']:+.2f})</code> | "
        f"<b>Cooldowns:</b> <code>{cd_cnt}</code>\n"
        f"<b>Pending Approvals:</b> <code>{list(adapter.pending_approvals.keys()) or 'None'}</code>\n"
        f"<b>Kill Switch Engaged:</b> <code>{state.kill_switch_engaged}</code>"
    )


def dispatch_candidate_to_bot(
    cand: LiveSignalCandidate,
    scanner: LiveH1Scanner,
    rm: RiskManager,
    state: AccountState,
    adapter: MT5BrokerAdapter,
    bot: TelegramSignalBot,
    mode: ExecutionMode,
    token: str,
    chat_id: str,
    notify_if_blocked: bool = False,
    require_live_data: bool = False,
    bridge_subfolder: str = "mero_trade",
) -> Dict[str, Any]:
    """Evaluate a LiveSignalCandidate through RiskManager, publish approved signals to Telegram, and handle FULL_AUTO MT5 sync."""
    if require_live_data and cand.data_source != "deriv_mt5_ea_bridge_live":
        reason = (
            f"No live MT5 candle export found for {cand.symbol} (source={cand.data_source}). "
            "Open Deriv MT5, reload MeroTradeBridgeEA v3.12 on 1 chart, and ensure Algo Trading is GREEN."
        )
        logger.warning("Refused non-live signal dispatch for %s: %s", cand.symbol, reason)
        if notify_if_blocked and token and chat_id:
            _tg_api_call(
                token,
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": f"⚠️ <b>No Live MT5 Data ({cand.symbol}):</b>\n<code>{reason}</code>",
                    "parse_mode": "HTML",
                },
            )
        return {
            "order_id": "NONE",
            "adapter_status": "BLOCKED_NON_LIVE_DATA",
            "reason": reason,
            "delivered_live_telegram": False,
        }

    sig = scanner.to_trade_signal(cand)
    live_spec = adapter.get_live_symbol_spec(cand.symbol)
    in_cd, cd_reason = adapter.feedback_engine.is_in_cooldown(cand.symbol, cand.strategy_id)

    news_block_reason: Optional[str] = None
    news_eng = getattr(scanner, "news_engine", None)
    if rm.config.enable_news_filter and news_eng is not None:
        assess = news_eng.evaluate_symbol_news(cand.symbol)
        if assess.in_blackout:
            news_block_reason = assess.blackout_reason

    decision = rm.evaluate_signal(
        sig,
        state,
        mode=mode,
        live_spec=live_spec,
        cooldown_reason=(cd_reason if in_cd else None),
        news_block_reason=news_block_reason,
    )

    if not decision.approved:
        order_rec = adapter.dispatch_decision(decision)
        logger.info("Signal blocked by RiskManager (%s): %s", cand.symbol, decision.reason)
        is_circuit_breaker = any(k in decision.reason for k in ("Daily loss limit", "Max drawdown"))
        if (notify_if_blocked or is_circuit_breaker) and token and chat_id:
            _tg_api_call(
                token,
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": f"⚠️ <b>Signal Blocked ({cand.symbol}):</b>\n<code>{decision.reason}</code>",
                    "parse_mode": "HTML",
                },
            )
        return {
            "order_id": order_rec["order_id"],
            "adapter_status": order_rec["status"],
            "reason": decision.reason,
            "delivered_live_telegram": False,
        }

    sent = bot.publish_decision(decision, timeframe="H1")

    if mode == ExecutionMode.FULL_AUTO and decision.approved:
        sync_inbox_to_mt5_common(adapter, bridge_subfolder=bridge_subfolder)
        ack = wait_for_mt5_ack(adapter, sent["order_id"], wait_sec=5.0)
        if token and chat_id:
            _tg_api_call(
                token,
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": (
                        f"🚀 <b>AUTO-EXECUTED ({cand.symbol})</b>\n"
                        f"<b>Order ID:</b> <code>{sent['order_id']}</code>\n"
                        f"<b>Lot Size:</b> <code>{decision.position_size_units} lots</code>\n"
                        f"<b>MT5 Ack:</b> {format_mt5_ack_explanation(ack)}"
                    ),
                    "parse_mode": "HTML",
                },
            )
    return sent


def run_telegram_bot_service(
    listen_seconds: int = 60,
    daemon: bool = False,
    scan_interval_sec: int = 60,
    scan_once: bool = False,
    profile_name: str = "demo",
    allow_live: bool = False,
    a_plus_only: bool = False,
) -> None:
    """Connect to Telegram, sync MT5 state, run automated closed-bar H1 scanning, and handle commands/callbacks."""
    load_dotenv_file()
    profile = get_account_profile(profile_name)
    token = os.environ.get(profile.token_env_var, "").strip() or os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get(profile.chat_id_env_var, "").strip() or os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if not token:
        logger.error("Telegram bot token (%s / TELEGRAM_BOT_TOKEN) is not set in %s.", profile.token_env_var, ENV_FILE_PATH)
        return

    me = _tg_api_call(token, "getMe", timeout=6)
    bot_username = me.get("result", {}).get("username", "mero_trade_bot")
    logger.info("Connected to Telegram Bot: @%s (profile=%s)", bot_username, profile.name)

    risk_cfg = replace(profile.risk_config, require_a_plus_only=True) if a_plus_only else profile.risk_config
    state = AccountState(
        starting_balance=profile.default_starting_balance,
        current_equity=profile.default_starting_balance,
        peak_equity=profile.default_starting_balance,
        daily_start_equity=profile.default_starting_balance,
    )
    rm = RiskManager(config=risk_cfg)
    common = get_mt5_common_files_dir()
    if common is not None:
        bridge_dir = common / profile.bridge_subfolder
    else:
        bridge_dir = MT5_BRIDGE_DIR if profile.bridge_subfolder == "mero_trade" else (MT5_BRIDGE_DIR / profile.bridge_subfolder)

    adapter = MT5BrokerAdapter(
        bridge_dir=bridge_dir,
        account_state=state,
        allow_live_trading=allow_live,
        risk_manager=rm,
    )
    bot = TelegramSignalBot(
        adapter=adapter,
        bot_token=token,
        chat_id=chat_id,
        outbox_path=REPORTS_DIR / profile.outbox_filename,
    )
    news_engine = MacroNewsEngine(
        bridge_dir=adapter.bridge_dir,
        blackout_before_min=rm.config.news_blackout_minutes_before,
        blackout_after_min=rm.config.news_blackout_minutes_after,
        allow_network=True,
    )
    scanner = LiveH1Scanner(bridge_dir=adapter.bridge_dir, risk_config=rm.config, news_engine=news_engine)
    active_portfolio = profile.portfolio
    current_mode = ExecutionMode.SEMI_AUTO

    sync_info = adapter.sync_account_state()

    updates_resp = _tg_api_call(token, "getUpdates", {"timeout": 2}, timeout=8)
    updates = updates_resp.get("result", [])
    offset = 0
    for upd in updates:
        offset = int(upd["update_id"]) + 1
        msg = upd.get("message") or upd.get("callback_query", {}).get("message")
        if msg and "chat" in msg and "id" in msg["chat"]:
            discovered_id = str(msg["chat"]["id"])
            if discovered_id != chat_id:
                chat_id = discovered_id
                bot.chat_id = chat_id
                save_chat_id_to_env(chat_id, env_key=profile.chat_id_env_var)
                logger.info("Auto-discovered and saved %s=%s to .env", profile.chat_id_env_var, chat_id)

    if not chat_id:
        logger.warning("Still no messages in getUpdates for @%s. Make sure you tapped Start.", bot_username)
        return

    if scan_once:
        candidates = [scanner.analyze_symbol(sym) for sym in active_portfolio]
        _send_html_chunked(token, chat_id, format_scan_summary_html(candidates))
        logger.info("Completed one-shot H1 scan and delivered summary to chat_id=%s.", chat_id)
        return

    _tg_api_call(
        token,
        "sendMessage",
        {
            "chat_id": chat_id,
            "text": build_welcome_html(
                bot_username,
                current_mode,
                rm.config.max_open_positions,
                sync_info,
                profile=profile,
                risk_manager=rm,
                allow_live=allow_live,
            ),
            "parse_mode": "HTML",
        },
    )
    logger.info(
        "Online status card delivered to chat_id=%s (profile=%s, mode=%s, max_positions=%d).",
        chat_id,
        profile.name,
        current_mode.value,
        rm.config.max_open_positions,
    )

    if listen_seconds <= 0 and not daemon:
        return

    logger.info(
        "Bot daemon active [%s]: scanning %d symbols every %ds and listening for commands/callbacks...",
        profile.name,
        len(active_portfolio),
        scan_interval_sec,
    )
    end_time = float("inf") if daemon else (time.time() + listen_seconds)
    last_scan_ts = 0.0
    last_digest_date = time.strftime("%Y-%m-%d", time.gmtime())
    alerted_event_ids: set = set()

    while time.time() < end_time:
        now = time.time()
        today_utc = time.strftime("%Y-%m-%d", time.gmtime())
        if daemon and today_utc != last_digest_date:
            try:
                sync_info = adapter.sync_account_state()
                # Wait for Deriv MT5 to come online after wake-up so overnight closed deals export first
                mt5_ready = not (sync_info.get("synced") and not sync_info.get("mt5_online", True))
                if mt5_ready:
                    digest_html = (
                        "📅 <b>MERO TRADE DAILY P&amp;L DIGEST</b>\n"
                        + adapter.feedback_engine.format_performance_html()
                    )
                    _send_html_chunked(token, chat_id, digest_html)
                    last_digest_date = today_utc
            except Exception as exc:
                logger.warning("Daily digest error: %s", exc)
                last_digest_date = today_utc

        if (now - last_scan_ts) >= scan_interval_sec:
            try:
                adapter.sync_account_state()
                for ev, affected_syms in news_engine.get_imminent_high_impact_events(
                    list(state.open_positions.keys()), within_minutes=15
                ):
                    if ev.event_id not in alerted_event_ids:
                        alerted_event_ids.add(ev.event_id)
                        mins_left = max(1, round((ev.epoch - now) / 60.0))
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": (
                                    f"⏰ <b>HIGH-IMPACT NEWS WARNING ({ev.currency} in {mins_left}m)</b>\n"
                                    f"<b>Event:</b> {ev.title}\n"
                                    f"<b>Open Exposure:</b> <code>{', '.join(affected_syms)}</code>\n"
                                    "<i>Consider tightening SL or monitoring spread volatility.</i>"
                                ),
                                "parse_mode": "HTML",
                            },
                        )

                new_cands = scanner.scan_new_closed_bars(active_portfolio, max_cold_trains_per_cycle=4)
                for cand in new_cands:
                    logger.info(
                        "New closed H1 signal: %s dir=%+d conf=%.2f%% (%s)",
                        cand.symbol,
                        cand.direction,
                        cand.confidence * 100.0,
                        cand.strategy_id,
                    )
                    dispatch_candidate_to_bot(
                        cand=cand,
                        scanner=scanner,
                        rm=rm,
                        state=state,
                        adapter=adapter,
                        bot=bot,
                        mode=current_mode,
                        token=token,
                        chat_id=chat_id,
                        notify_if_blocked=False,
                        require_live_data=True,
                        bridge_subfolder=profile.bridge_subfolder,
                    )
                last_scan_ts = time.time()
            except Exception as exc:
                logger.warning("Periodic H1 scan error: %s", exc)
                last_scan_ts = time.time()

        try:
            resp = _tg_api_call(token, "getUpdates", {"offset": offset, "timeout": 10}, timeout=15)
            for upd in resp.get("result", []):
                offset = int(upd["update_id"]) + 1

                cb = upd.get("callback_query")
                if cb:
                    cb_id = cb["id"]
                    cb_data = cb.get("data", "")
                    cb_msg = cb.get("message") or {}
                    cb_msg_id = cb_msg.get("message_id")
                    cb_chat_id = str((cb_msg.get("chat") or {}).get("id") or chat_id)
                    adapter.sync_account_state()
                    res = bot.handle_callback(cb_data)
                    status = str(res.get("status", ""))
                    _clear_inline_keyboard(token, cb_chat_id, cb_msg_id)
                    mt5_ack = None
                    if status in ("ORDER_SENT_TO_MT5_DEMO", "KILL_SWITCH_EXECUTED"):
                        sync_inbox_to_mt5_common(adapter, bridge_subfolder=profile.bridge_subfolder)
                        mt5_ack = wait_for_mt5_ack(adapter, str(res.get("order_id", "")), wait_sec=5.0)
                    _tg_api_call(
                        token,
                        "answerCallbackQuery",
                        {"callback_query_id": cb_id, "text": f"Mero Trade: {status or 'OK'}"},
                    )
                    if status == "KILL_SWITCH_CONFIRMATION_REQUIRED":
                        reply_html = (
                            "🛡️ <b>1-Tap Kill Switch Disabled</b>\n"
                            "Direct kill buttons on old cards are disabled for safety. "
                            "Send /kill if you want to close all open positions."
                        )
                    elif status == "KILL_SWITCH_CANCELLED":
                        reply_html = "✅ <b>Kill Switch Cancelled</b>\nAll open positions remain untouched."
                    elif status == "KILL_SWITCH_EXPIRED_OR_INVALID":
                        reply_html = (
                            "ℹ️ <b>Kill Switch Request Expired</b>\n"
                            "No positions were closed. Send /kill again if needed."
                        )
                    elif status == "KILL_SWITCH_EXECUTED":
                        reply_html = (
                            "🛑 <b>EMERGENCY KILL SWITCH EXECUTED</b>\n"
                            f"<b>Closed Positions:</b> <code>{res.get('closed_positions', 0)}</code>\n"
                            f"<b>MT5 Terminal Ack:</b> {format_mt5_ack_explanation(mt5_ack)}\n"
                            "<i>Send /resume when you are ready to trade again.</i>"
                        )
                    elif status == "BLOCKED_KILL_SWITCH_ENGAGED":
                        reply_html = "⚠️ <b>Order Blocked:</b> Kill switch is currently engaged. Send /resume first."
                    elif status == "MT5_TERMINAL_OFFLINE":
                        reply_html = f"⚠️ <b>Order Not Sent — MT5 Terminal Offline:</b>\n<code>{res.get('reason', 'Deriv MT5 is offline.')}</code>"
                    elif status == "EXPIRED_SIGNAL_TTL":
                        reply_html = f"⌛ <b>Signal Card Expired:</b>\n<code>{res.get('reason', 'Exceeded 45m TTL.')}</code>"
                    elif status == "EXPIRED_PRICE_DRIFT":
                        reply_html = f"⌛ <b>Price Moved Too Far:</b>\n<code>{res.get('reason', 'Entry drifted > 0.5x ATR.')}</code>"
                    elif status == "BLOCKED_BY_RISK":
                        reply_html = f"⚠️ <b>Blocked at Approval Check:</b>\n<code>{res.get('reason', 'Risk limits reached.')}</code>"
                    else:
                        status_emoji = "🚀" if "SENT_TO_MT5" in status else "ℹ️"
                        ack_line = f"\n<b>MT5 Terminal Ack:</b> {format_mt5_ack_explanation(mt5_ack)}" if mt5_ack else ""
                        lot_line = f"\n<b>Lot Size:</b> <code>{res.get('units', 0)} lots</code>" if res.get("units", 0) else ""
                        reply_html = (
                            f"{status_emoji} <b>Action Executed:</b> <code>{cb_data}</code>\n"
                            f"<b>MT5 Demo Status:</b> <code>{status}</code>"
                            f"{ack_line}"
                            f"{lot_line}"
                        )
                    _tg_api_call(
                        token,
                        "sendMessage",
                        {
                            "chat_id": cb_chat_id,
                            "text": reply_html,
                            "parse_mode": "HTML",
                        },
                    )
                    logger.info("Processed button callback: %s -> %s", cb_data, res)
                    continue

                msg = upd.get("message")
                if msg and "text" in msg:
                    text = msg["text"].strip().lower()
                    c_id = str(msg["chat"]["id"])
                    if c_id != chat_id:
                        chat_id = c_id
                        bot.chat_id = chat_id
                        save_chat_id_to_env(chat_id, env_key=profile.chat_id_env_var)

                    if text.startswith("/start") or text == "hello":
                        sync_info = adapter.sync_account_state()
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": build_welcome_html(
                                    bot_username,
                                    current_mode,
                                    rm.config.max_open_positions,
                                    sync_info,
                                    profile=profile,
                                    risk_manager=rm,
                                    allow_live=allow_live,
                                ),
                                "parse_mode": "HTML",
                            },
                        )
                    elif text.startswith("/scan"):
                        if len(scanner._model_cache) < len(active_portfolio):
                            _tg_api_call(
                                token,
                                "sendMessage",
                                {
                                    "chat_id": chat_id,
                                    "text": f"⏳ Scanning &amp; warming models across all {len(active_portfolio)} markets...",
                                    "parse_mode": "HTML",
                                },
                            )
                        cands = [scanner.analyze_symbol(sym) for sym in active_portfolio]
                        _send_html_chunked(token, chat_id, format_scan_summary_html(cands))
                    elif text.startswith("/news"):
                        _send_html_chunked(token, chat_id, news_engine.format_news_briefing_html())
                    elif text.startswith("/signal"):
                        adapter.sync_account_state()
                        parts = text.replace("/signal_", "/signal ").split()
                        req_sym = "EURUSD"
                        if len(parts) > 1:
                            cand_str = parts[1].upper()
                            symbol_aliases = {
                                "NDAQ": "US100",
                                "NDAQ.OQ": "US100",
                                "NASDAQ": "US100",
                                "USTEC": "US100",
                                "NAS100": "US100",
                                "NDX": "US100",
                                "GOLD": "XAUUSD",
                            }
                            cand_str = symbol_aliases.get(cand_str, cand_str)
                            for known in ALL_INSTRUMENTS:
                                if known.upper() == cand_str:
                                    req_sym = known
                                    break
                        cand = scanner.analyze_symbol(req_sym, force_directional=False)
                        if cand.data_source != "deriv_mt5_ea_bridge_live":
                            _tg_api_call(
                                token,
                                "sendMessage",
                                {
                                    "chat_id": chat_id,
                                    "text": (
                                        f"⚠️ <b>No Live MT5 Data for {cand.symbol}</b>\n"
                                        "Open Deriv MT5, reload <code>MeroTradeBridgeEA v3.12</code> on 1 chart, "
                                        "and make sure Algo Trading is GREEN (Ctrl+E)."
                                    ),
                                    "parse_mode": "HTML",
                                },
                            )
                        elif cand.direction == 0:
                            news_line = f"<b>Macro / News:</b> <code>{cand.news_context}</code>\n" if cand.news_context else ""
                            _tg_api_call(
                                token,
                                "sendMessage",
                                {
                                    "chat_id": chat_id,
                                    "text": (
                                        f"⚪ <b>{cand.symbol} — NEUTRAL (No Trade)</b>\n"
                                        f"<b>Reason:</b> <code>{cand.strategy_id}</code>\n"
                                        f"<b>H4 Bias:</b> <code>{cand.h4_label}</code> | <b>ADX:</b> <code>{cand.adx_14:.1f}</code>\n"
                                        f"<b>TP-Hit Prob:</b> <code>{cand.tp_hit_prob:.1%}</code> | "
                                        f"<b>Exp R:</b> <code>{cand.expected_r:+.2f}R</code>\n"
                                        f"{news_line}"
                                        "<i>Waiting for clean H4+H1 confluence rather than forcing a trade.</i>"
                                    ),
                                    "parse_mode": "HTML",
                                },
                            )
                        else:
                            dispatch_candidate_to_bot(
                                cand=cand,
                                scanner=scanner,
                                rm=rm,
                                state=state,
                                adapter=adapter,
                                bot=bot,
                                mode=current_mode,
                                token=token,
                                chat_id=chat_id,
                                notify_if_blocked=True,
                                require_live_data=True,
                                bridge_subfolder=profile.bridge_subfolder,
                            )
                    elif text.startswith("/performance") or text.startswith("/report"):
                        adapter.sync_account_state()
                        parts = text.split()
                        ver_arg = parts[1].strip() if len(parts) > 1 else None
                        _send_html_chunked(
                            token,
                            chat_id,
                            adapter.feedback_engine.format_performance_html(version_filter=ver_arg),
                        )
                    elif text.startswith("/reset_cooldown"):
                        cleared = adapter.feedback_engine.reset_cooldowns()
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": f"✅ <b>Cooldowns Reset:</b> Cleared <code>{cleared}</code> active strategy mute(s).",
                                "parse_mode": "HTML",
                            },
                        )
                    elif text.startswith("/mode"):
                        parts = text.split()
                        if len(parts) > 1:
                            arg = parts[1].strip()
                            if arg in ("auto", "full", "full_auto"):
                                current_mode = ExecutionMode.FULL_AUTO
                            elif arg in ("signal", "signal_only"):
                                current_mode = ExecutionMode.SIGNAL_ONLY
                            elif arg in ("semi", "semi_auto"):
                                current_mode = ExecutionMode.SEMI_AUTO
                            _tg_api_call(
                                token,
                                "sendMessage",
                                {
                                    "chat_id": chat_id,
                                    "text": f"⚙️ <b>Execution Mode Updated:</b> <code>{current_mode.value}</code>",
                                    "parse_mode": "HTML",
                                },
                            )
                        else:
                            _tg_api_call(
                                token,
                                "sendMessage",
                                {
                                    "chat_id": chat_id,
                                    "text": (
                                        f"⚙️ <b>Current Mode:</b> <code>{current_mode.value}</code>\n"
                                        f"Switch with: <code>/mode semi</code>, <code>/mode auto</code>, or <code>/mode signal</code>"
                                    ),
                                    "parse_mode": "HTML",
                                },
                            )
                    elif text.startswith("/status"):
                        sync_info = adapter.sync_account_state()
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": format_status_html(state, adapter, rm, current_mode, sync_info, profile=profile),
                                "parse_mode": "HTML",
                            },
                        )
                    elif text.startswith("/kill"):
                        sync_info = adapter.sync_account_state()
                        open_cnt = sync_info.get("open_positions_count", len(state.open_positions))
                        kill_token = bot.request_kill_switch(ttl_sec=30.0)
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": (
                                    "⚠️ <b>CONFIRM EMERGENCY KILL SWITCH</b>\n"
                                    f"This will immediately close all open Mero Trade Demo positions "
                                    f"(currently <code>{open_cnt}</code> open) and pause new signals.\n"
                                    "Tap below within 30 seconds to confirm or cancel:"
                                ),
                                "parse_mode": "HTML",
                                "reply_markup": bot.build_kill_confirm_keyboard(kill_token),
                            },
                        )
                    elif text.startswith("/resume"):
                        adapter.resume_trading()
                        _tg_api_call(
                            token,
                            "sendMessage",
                            {
                                "chat_id": chat_id,
                                "text": (
                                    "✅ <b>Trading Resumed</b>\n"
                                    "Kill switch disengaged. Automated H1 scanning and order approvals are active again."
                                ),
                                "parse_mode": "HTML",
                            },
                        )
        except Exception as exc:
            logger.warning("Polling retry (%s)", exc)
            time.sleep(2)


def execute_live_demo_verification(symbol: str = "EURUSD") -> None:
    """Execute a live risk-sized Demo order on MT5 using live scanned prices and report the MT5 Ack to Telegram."""
    load_dotenv_file()
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    state = AccountState()
    rm = RiskManager()
    adapter = MT5BrokerAdapter(account_state=state, allow_live_trading=False)
    adapter.sync_account_state()
    scanner = LiveH1Scanner(bridge_dir=adapter.bridge_dir)

    cand = scanner.analyze_symbol(symbol, force_directional=True)
    sig = scanner.to_trade_signal(cand)
    decision = rm.evaluate_signal(sig, state, mode=ExecutionMode.FULL_AUTO)
    order_rec = adapter.dispatch_decision(decision)
    sync_inbox_to_mt5_common(adapter)
    ack = wait_for_mt5_ack(adapter, order_rec["order_id"], wait_sec=5.0)
    logger.info("MT5 Order %s (%s %s lots) -> MT5 Ack: %s", order_rec["order_id"], symbol, decision.position_size_units, ack)

    if token and chat_id:
        _tg_api_call(
            token,
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": (
                    f"🚀 <b>MT5 DEMO ORDER VERIFICATION</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"<b>Order ID:</b> <code>{order_rec['order_id']}</code>\n"
                    f"<b>Instrument:</b> <code>{symbol}</code> ({'BUY' if sig.direction == 1 else 'SELL'})\n"
                    f"<b>MT5 Lot Size:</b> <code>{decision.position_size_units} lots</code> (Risk: <code>${decision.risk_amount_currency:.2f}</code>)\n"
                    f"<b>Live Reference Price:</b> <code>{sig.entry_price}</code>\n"
                    f"<b>Stop Loss / Take Profit:</b> <code>{sig.stop_loss}</code> / <code>{sig.take_profit}</code>\n"
                    f"<b>MT5 Terminal Ack:</b> {format_mt5_ack_explanation(ack)}"
                ),
                "parse_mode": "HTML",
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mero Trade Telegram Bot Service")
    parser.add_argument("--listen", type=int, default=0, help="Seconds to listen for button presses")
    parser.add_argument("--daemon", action="store_true", help="Run continuously as a background service")
    parser.add_argument("--scan-interval", type=int, default=60, help="Seconds between closed-bar H1 scans")
    parser.add_argument("--scan-once", action="store_true", help="Run one H1 portfolio scan and exit")
    parser.add_argument("--execute-approved", type=str, default="", help="Execute a live risk-sized Demo order on symbol")
    parser.add_argument("--profile", type=str, default="demo", choices=["demo", "micro50"], help="Account profile")
    parser.add_argument("--allow-live", action="store_true", help="Unlock execution on non-Demo MT5 accounts")
    parser.add_argument("--a-plus-only", action="store_true", help="Restrict entries strictly to AI-confirmed A_PLUS setups")
    args = parser.parse_args()
    if args.execute_approved:
        execute_live_demo_verification(symbol=args.execute_approved)
    else:
        run_telegram_bot_service(
            listen_seconds=args.listen,
            daemon=args.daemon,
            scan_interval_sec=args.scan_interval,
            scan_once=args.scan_once,
            profile_name=args.profile,
            allow_live=args.allow_live,
            a_plus_only=args.a_plus_only,
        )


if __name__ == "__main__":
    main()

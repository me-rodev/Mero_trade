"""Unit test suite for Mero Trade data cleaning, randomness audit, leak-free ML split, backtester, risk engine, MT5 queue/sync, and H1 scanner."""

import csv
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from mero_trade.analytics.randomness import audit_crash_boom_spikes, run_randomness_audit
from mero_trade.backtest.engine import evaluate_signal_series
from mero_trade.config import ALL_INSTRUMENTS, RiskConfig, SYNTHETIC_INSTRUMENTS
from mero_trade.data.deriv_client import generate_structural_synthetic_data, validate_and_clean_candles
from mero_trade.data.mt5_client import generate_higher_timeframe_data
from mero_trade.execution.broker_base import PaperSignalBrokerAdapter
from mero_trade.execution.mt5_adapter import MT5BrokerAdapter
from mero_trade.execution.risk import AccountState, ExecutionMode, RiskManager, TradeSignal
from mero_trade.ml.live_scanner import LiveH1Scanner, LiveSignalCandidate
from mero_trade.ml.pipeline import build_feature_table, chronological_split, run_walk_forward_ml_suite
from mero_trade.notifications.telegram_bot import TelegramSignalBot
from mero_trade.notifications.telegram_setup import dispatch_candidate_to_bot


def test_data_validation_and_cleaning() -> None:
    spec = SYNTHETIC_INSTRUMENTS["R_75"]
    df_candles, _ = generate_structural_synthetic_data(spec, n_candles=300, n_ticks=1000, seed=1)
    corrupt = df_candles.copy()
    corrupt.loc[10, "high"] = corrupt.loc[10, "low"] - 10.0
    corrupt = pd.concat([corrupt, corrupt.iloc[[5]]], ignore_index=True)

    cleaned, report = validate_and_clean_candles(corrupt)
    assert report["invalid_ohlc_rows"] == 1
    assert report["duplicate_timestamps"] >= 1
    assert len(cleaned) == 299


def test_randomness_audit_on_synthetic_martingale() -> None:
    spec = SYNTHETIC_INSTRUMENTS["CRASH500"]
    df_candles, df_ticks = generate_structural_synthetic_data(spec, n_candles=2000, n_ticks=10000, seed=7)
    res = run_randomness_audit(df_candles, df_ticks, symbol="CRASH500")
    assert res.spike_audit is not None
    assert res.spike_audit["detected_spikes"] > 5
    assert res.spike_audit["is_memoryless"] is True


def test_chronological_split_has_zero_temporal_overlap() -> None:
    spec = SYNTHETIC_INSTRUMENTS["R_100"]
    df_candles, _ = generate_structural_synthetic_data(spec, n_candles=1000, n_ticks=3000, seed=11)
    feat_df, prep = build_feature_table(df_candles, horizon_bars=5)
    assert prep["remaining_feature_nans_post_trim"] == 0

    tr, va, te = chronological_split(feat_df, 0.6, 0.2)
    assert tr["epoch"].max() < va["epoch"].min()
    assert va["epoch"].max() < te["epoch"].min()


def test_walk_forward_ml_and_backtest_pipeline() -> None:
    spec = SYNTHETIC_INSTRUMENTS["stpRNG"]
    df_candles, _ = generate_structural_synthetic_data(spec, n_candles=1500, n_ticks=4500, seed=21)
    ml_out = run_walk_forward_ml_suite(df_candles, horizon_bars=5)
    assert "NaiveBaseline" in ml_out["models"]
    assert "HistGradientBoosting" in ml_out["models"]

    test_df = ml_out["test_df"]
    signals = np.ones(len(test_df), dtype=int)
    bt = evaluate_signal_series(test_df, signals, spec, "AlwaysLongTest", horizon_bars=5)
    assert bt.total_trades > 10
    assert bt.spread_cost_points > 0
    assert round(bt.gross_total_points - bt.spread_cost_points, 2) == bt.net_total_points


def test_risk_manager_circuit_breakers_and_sizing() -> None:
    rm = RiskManager(RiskConfig(risk_per_trade_pct=0.005, daily_loss_limit_pct=0.03, max_drawdown_breaker_pct=0.10))
    state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
    sig = TradeSignal(
        symbol="R_75",
        direction=1,
        entry_price=150000.0,
        stop_loss=149500.0,
        take_profit=151000.0,
        confidence=0.60,
        strategy_id="S1",
    )

    decision = rm.evaluate_signal(sig, state, mode=ExecutionMode.FULL_AUTO)
    assert decision.approved is True
    assert decision.risk_amount_currency == 50.0  # 0.5% of 10,000
    assert decision.position_size_units == 0.1  # 50 / 500

    state.current_equity = 9650.0
    blocked_daily = rm.evaluate_signal(sig, state, mode=ExecutionMode.FULL_AUTO)
    assert blocked_daily.approved is False
    assert "Daily loss limit" in blocked_daily.reason

    adapter = PaperSignalBrokerAdapter()
    exec_rec = adapter.dispatch_decision(decision)
    assert exec_rec["status"] == "ORDER_EXECUTED_DEMO"
    ks_rec = adapter.trigger_kill_switch()
    assert ks_rec["closed_positions"] == 1


def test_mt5_bridge_and_telegram_interactive_callbacks() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager()
        mt5_adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False)
        bot = TelegramSignalBot(
            adapter=mt5_adapter,
            outbox_path=tmp_path / "telegram_outbox.json",
        )

        sig = TradeSignal(
            symbol="XAUUSD",
            direction=1,
            entry_price=2350.0,
            stop_loss=2340.0,
            take_profit=2370.0,
            confidence=0.58,
            strategy_id="AI_H1_Gold",
        )
        decision = rm.evaluate_signal(sig, state, mode=ExecutionMode.SEMI_AUTO)
        msg = bot.publish_decision(decision, timeframe="H1")
        order_id = msg["order_id"]
        assert msg["adapter_status"] == "AWAITING_USER_CONFIRMATION"
        assert order_id in mt5_adapter.pending_approvals
        kb_rows = msg["reply_markup"]["inline_keyboard"]
        assert len(kb_rows) == 1
        assert all(btn["callback_data"] != "kill_switch" for row in kb_rows for btn in row)

        approved = bot.handle_callback(f"approve:{order_id}")
        assert approved["status"] == "ORDER_SENT_TO_MT5_DEMO"
        assert "XAUUSD" in mt5_adapter.active_orders
        assert (tmp_path / "inbox" / f"{order_id}.csv").exists()

        # Legacy 1-tap kill_switch callback must NOT close trades
        legacy_ks = bot.handle_callback("kill_switch")
        assert legacy_ks["status"] == "KILL_SWITCH_CONFIRMATION_REQUIRED"
        assert state.kill_switch_engaged is False
        assert "XAUUSD" in mt5_adapter.active_orders

        # Explicit 2-step confirmation flow must close trades
        kill_token = bot.request_kill_switch(ttl_sec=30.0)
        ks = bot.handle_callback(f"confirm_kill:{kill_token}")
        assert ks["status"] == "KILL_SWITCH_EXECUTED"
        assert ks["closed_positions"] == 1
        assert state.kill_switch_engaged is True


def test_higher_timeframe_financial_instruments() -> None:
    for sym in ("XAUUSD", "EURUSD", "US100"):
        spec = ALL_INSTRUMENTS[sym]
        df_c, df_t = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=800, seed=55)
        assert len(df_c) == 800
        assert len(df_t) > 100


def test_five_simultaneous_positions_and_per_order_queue() -> None:
    assert RiskConfig().max_open_positions == 5
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False)

        five_signals = [
            TradeSignal("stpRNG", 1, 8500.0, 8490.0, 8520.0, 0.58, "AI_H1"),
            TradeSignal("BOOM500", 1, 4500.0, 4480.0, 4540.0, 0.57, "S5_H1"),
            TradeSignal("CRASH500", -1, 4500.0, 4520.0, 4460.0, 0.56, "S4_H1"),
            TradeSignal("EURUSD", 1, 1.0850, 1.0825, 1.0900, 0.58, "S1_H1"),
            TradeSignal("XAUUSD", 1, 2650.0, 2635.0, 2680.0, 0.59, "S1_H1"),
        ]
        order_ids = []
        for s in five_signals:
            dec = rm.evaluate_signal(s, state, mode=ExecutionMode.FULL_AUTO)
            assert dec.approved is True
            rec = adapter.dispatch_decision(dec)
            assert rec["status"] == "ORDER_SENT_TO_MT5_DEMO"
            order_ids.append(rec["order_id"])

        assert len(state.open_positions) == 5
        queued_files = list((tmp_path / "inbox").glob("MERO-*.csv"))
        assert len(queued_files) == 5
        for oid in order_ids:
            assert (tmp_path / "inbox" / f"{oid}.csv").exists()

        sixth_sig = TradeSignal("R_100", 1, 1800.0, 1780.0, 1840.0, 0.60, "S5_H1")
        sixth_dec = rm.evaluate_signal(sixth_sig, state, mode=ExecutionMode.FULL_AUTO)
        assert sixth_dec.approved is False
        assert "Max open positions reached (5/5)" in sixth_dec.reason


def test_mt5_account_and_open_position_sync() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False)

        with open(tmp_path / "account_state.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "balance", "equity", "margin_free", "trade_mode", "open_mero_count", "total_account_positions"])
            w.writerow([1795462000, "10250.00", "10310.50", "9800.00", 0, 2, 2])

        with open(tmp_path / "open_positions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ticket", "canonical_symbol", "broker_symbol", "type", "volume", "price_open", "sl", "tp", "profit", "magic", "comment"])
            w.writerow([8839052333, "EURUSD", "EURUSD", "BUY", "0.1600", "1.08984", "1.08554", "1.09446", "42.50", 20261123, "MeroTrade:MERO-1"])
            w.writerow([8839052444, "XAUUSD", "XAUUSD", "BUY", "0.0500", "2650.00", "2640.00", "2670.00", "18.00", 20261123, "MeroTrade:MERO-2"])

        sync1 = adapter.sync_account_state(grace_period_sec=0.0)
        assert sync1["synced"] is True
        assert state.current_equity == 10310.50
        assert sync1["open_positions_count"] == 2
        assert "EURUSD" in state.open_positions and "XAUUSD" in state.open_positions

        # Simulate XAUUSD closing via Take Profit while EURUSD stays open
        with open(tmp_path / "open_positions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ticket", "canonical_symbol", "broker_symbol", "type", "volume", "price_open", "sl", "tp", "profit", "magic", "comment"])
            w.writerow([8839052333, "EURUSD", "EURUSD", "BUY", "0.1600", "1.08984", "1.08554", "1.09446", "45.00", 20261123, "MeroTrade:MERO-1"])

        sync2 = adapter.sync_account_state(grace_period_sec=0.0)
        assert sync2["open_positions_count"] == 1
        assert "EURUSD" in state.open_positions
        assert "XAUUSD" not in state.open_positions


def test_live_h1_scanner_and_bar_deduplication() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for idx, sym in enumerate(("EURUSD", "stpRNG")):
            spec = ALL_INSTRUMENTS[sym]
            df_c, _ = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=400, seed=10 + idx)
            df_c[["epoch", "open", "high", "low", "close"]].to_csv(tmp_path / f"{sym}_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        cand = scanner.analyze_symbol("EURUSD", force_directional=True)
        assert cand.symbol == "EURUSD"
        assert cand.direction in (-1, 1)
        assert 0.0 < cand.ai_prob_up < 1.0
        assert cand.atr > 0.0
        assert cand.stop_loss != cand.entry_price
        assert cand.take_profit != cand.entry_price

        # First closed-bar scan processes current bar epoch; second call on same bar epoch must return []
        _ = scanner.scan_new_closed_bars(("EURUSD", "stpRNG"))
        second_pass = scanner.scan_new_closed_bars(("EURUSD", "stpRNG"))
        assert second_pass == []


def test_kill_switch_safety_and_blocked_spam_suppression() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False)
        bot = TelegramSignalBot(adapter=adapter, outbox_path=tmp_path / "telegram_outbox.json")
        scanner = LiveH1Scanner(bridge_dir=tmp_path)

        # 1. Blocked and Signal-Only keyboards must contain ZERO buttons (no kill_switch)
        assert bot.build_inline_keyboard("MERO-X", "BLOCKED_BY_RISK")["inline_keyboard"] == []
        assert bot.build_inline_keyboard("MERO-X", "SIGNAL_PUBLISHED")["inline_keyboard"] == []

        # 2. Open one EURUSD position, then test cancel_kill and expired tokens leave it untouched
        sig_eur = TradeSignal("EURUSD", 1, 1.0850, 1.0825, 1.0900, 0.58, "S1_H1")
        dec_eur = rm.evaluate_signal(sig_eur, state, mode=ExecutionMode.FULL_AUTO)
        bot.publish_decision(dec_eur, timeframe="H1")
        assert "EURUSD" in adapter.active_orders

        tok_cancel = bot.request_kill_switch(ttl_sec=30.0)
        cancel_res = bot.handle_callback(f"cancel_kill:{tok_cancel}")
        assert cancel_res["status"] == "KILL_SWITCH_CANCELLED"
        assert state.kill_switch_engaged is False
        assert "EURUSD" in adapter.active_orders

        # Cancelled token cannot subsequently confirm
        after_cancel = bot.handle_callback(f"confirm_kill:{tok_cancel}")
        assert after_cancel["status"] == "KILL_SWITCH_EXPIRED_OR_INVALID"
        assert "EURUSD" in adapter.active_orders

        # Expired token cannot execute kill switch
        tok_exp = bot.request_kill_switch(ttl_sec=-1.0)
        exp_res = bot.handle_callback(f"confirm_kill:{tok_exp}")
        assert exp_res["status"] == "KILL_SWITCH_EXPIRED_OR_INVALID"
        assert state.kill_switch_engaged is False
        assert "EURUSD" in adapter.active_orders

        # 3. Approving a pending order while kill_switch_engaged=True must block until resume_trading()
        sig_xau = TradeSignal("XAUUSD", 1, 2650.0, 2635.0, 2680.0, 0.59, "S1_H1")
        dec_xau = rm.evaluate_signal(sig_xau, state, mode=ExecutionMode.SEMI_AUTO)
        pending_msg = bot.publish_decision(dec_xau, timeframe="H1")
        pending_oid = pending_msg["order_id"]
        state.kill_switch_engaged = True
        blocked_approve = bot.handle_callback(f"approve:{pending_oid}")
        assert blocked_approve["status"] == "BLOCKED_KILL_SWITCH_ENGAGED"

        resumed = adapter.resume_trading()
        assert resumed["status"] == "TRADING_RESUMED"
        assert state.kill_switch_engaged is False
        ok_approve = bot.handle_callback(f"approve:{pending_oid}")
        assert ok_approve["status"] == "ORDER_SENT_TO_MT5_DEMO"

        # 4. Periodic blocked signals (notify_if_blocked=False) must NOT send Telegram cards or buttons
        for sym in ("stpRNG", "BOOM500", "CRASH500"):
            state.open_positions[sym] = TradeSignal(sym, 1, 100.0, 95.0, 110.0, 0.56, "S1_H1")
        assert len(state.open_positions) == 5

        msgs_before = len(bot.messages_sent)
        cand_r100 = LiveSignalCandidate(
            symbol="R_100",
            timeframe="H1",
            bar_epoch=1795520000,
            direction=1,
            entry_price=500.0,
            stop_loss=485.0,
            take_profit=530.0,
            atr=10.0,
            confidence=0.60,
            ai_prob_up=0.60,
            strategy_id="AI_H1",
            regime_label="regime_0",
        )
        blocked_dispatch = dispatch_candidate_to_bot(
            cand=cand_r100,
            scanner=scanner,
            rm=rm,
            state=state,
            adapter=adapter,
            bot=bot,
            mode=ExecutionMode.SEMI_AUTO,
            token="",
            chat_id="",
            notify_if_blocked=False,
        )
        assert blocked_dispatch["adapter_status"] == "BLOCKED_BY_RISK"
        assert blocked_dispatch["delivered_live_telegram"] is False
        assert len(bot.messages_sent) == msgs_before


if __name__ == "__main__":
    test_data_validation_and_cleaning()
    test_randomness_audit_on_synthetic_martingale()
    test_chronological_split_has_zero_temporal_overlap()
    test_walk_forward_ml_and_backtest_pipeline()
    test_risk_manager_circuit_breakers_and_sizing()
    test_mt5_bridge_and_telegram_interactive_callbacks()
    test_higher_timeframe_financial_instruments()
    test_five_simultaneous_positions_and_per_order_queue()
    test_mt5_account_and_open_position_sync()
    test_live_h1_scanner_and_bar_deduplication()
    test_kill_switch_safety_and_blocked_spam_suppression()
    print("ALL 11 UNIT TEST SUITES PASSED.")

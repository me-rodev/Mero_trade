"""Unit test suite for Mero Trade data cleaning, randomness audit, leak-free ML split, backtester, risk engine, MT5 queue/sync, and H1 scanner."""

import csv
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from mero_trade.analytics.randomness import audit_crash_boom_spikes, run_randomness_audit
from mero_trade.backtest.engine import evaluate_signal_series, simulate_execution_matched_backtest
from mero_trade.config import ALL_INSTRUMENTS, APP_VERSION, DEFAULT_LIVE_PORTFOLIO, RiskConfig, SYNTHETIC_INSTRUMENTS, get_account_profile
from mero_trade.data.deriv_client import generate_structural_synthetic_data, validate_and_clean_candles
from mero_trade.data.mt5_client import generate_higher_timeframe_data
from mero_trade.data.news_client import MacroNewsEngine
from mero_trade.execution.broker_base import PaperSignalBrokerAdapter
from mero_trade.execution.mt5_adapter import MT5BrokerAdapter
from mero_trade.execution.risk import AccountState, ExecutionMode, LiveSymbolSpec, RiskManager, TradeSignal
from mero_trade.ml.compat import PlattCalibrator
from mero_trade.ml.live_scanner import LiveH1Scanner, LiveSignalCandidate
from mero_trade.ml.pipeline import FEATURE_COLUMNS, build_feature_table, chronological_split, run_walk_forward_ml_suite
from mero_trade.notifications.telegram_bot import TelegramSignalBot
from mero_trade.notifications.telegram_setup import dispatch_candidate_to_bot, format_scan_summary_html, split_html_chunks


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
    for sym in ("XAUUSD", "EURUSD", "US100", "USDJPY", "GBPUSD", "EURJPY", "GBPJPY"):
        spec = ALL_INSTRUMENTS[sym]
        df_c, df_t = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=800, seed=55)
        assert len(df_c) == 800
        assert len(df_t) > 100


def test_five_simultaneous_positions_and_per_order_queue() -> None:
    cfg = RiskConfig()
    assert cfg.max_open_positions == 20
    assert cfg.max_synthetic_open_positions == 13
    assert cfg.max_jump_open_positions == 3
    assert cfg.max_correlated_jpy_positions == 2
    assert cfg.enable_s2_pullback is False
    assert cfg.require_a_plus_only is False
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        # Allow 3 same-dir USD solely in this 20-slot queue capacity test (production default remains 2)
        rm = RiskManager(RiskConfig(max_correlated_usd_positions=3))
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)

        # Open 20 distinct positions (7 Financial + 13 non-Jump Synthetics) in STANDARD tier ($18 each = $360 < $400 heat)
        twenty_signals = [
            TradeSignal("EURUSD", 1, 1.0850, 1.0825, 1.0900, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("XAUUSD", 1, 2650.0, 2635.0, 2680.0, 0.59, "AI_TripleBarrier_H1", conviction_tier="STANDARD"),
            TradeSignal("US100", -1, 18500.0, 18600.0, 18300.0, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("GBPUSD", -1, 1.2650, 1.2680, 1.2590, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("USDJPY", 1, 154.00, 153.50, 155.00, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("EURJPY", 1, 166.00, 165.40, 167.20, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("GBPJPY", -1, 194.50, 195.20, 193.10, 0.58, "S1_H1", conviction_tier="STANDARD"),
            TradeSignal("R_10", 1, 6500.0, 6480.0, 6540.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("1HZ10V", 1, 9500.0, 9480.0, 9540.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("R_25", -1, 2200.0, 2215.0, 2170.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("1HZ25V", -1, 18000.0, 18100.0, 17800.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("R_50", 1, 180.0, 178.0, 184.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("1HZ50V", 1, 25000.0, 24800.0, 25400.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("R_75", -1, 43500.0, 44000.0, 42500.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("1HZ75V", -1, 3300.0, 3340.0, 3220.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("R_100", 1, 1800.0, 1780.0, 1840.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("1HZ100V", 1, 900.0, 890.0, 920.0, 0.56, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("BOOM500", 1, 4500.0, 4480.0, 4540.0, 0.57, "S5_H1", conviction_tier="STANDARD"),
            TradeSignal("CRASH500", -1, 4500.0, 4520.0, 4460.0, 0.56, "S4_H1", conviction_tier="STANDARD"),
            TradeSignal("stpRNG", 1, 8500.0, 8490.0, 8520.0, 0.58, "S4_H1", conviction_tier="STANDARD"),
        ]
        order_ids = []
        for s in twenty_signals:
            dec = rm.evaluate_signal(s, state, mode=ExecutionMode.FULL_AUTO)
            assert dec.approved is True, f"Rejected unexpectedly on {s.symbol}: {dec.reason}"
            rec = adapter.dispatch_decision(dec)
            assert rec["status"] == "ORDER_SENT_TO_MT5_DEMO"
            order_ids.append(rec["order_id"])

        assert len(state.open_positions) == 20
        queued_files = list((tmp_path / "inbox").glob("MERO-*.csv"))
        assert len(queued_files) == 20
        for oid in order_ids:
            assert (tmp_path / "inbox" / f"{oid}.csv").exists()

        twenty_first = TradeSignal("JD10", 1, 3800.0, 3760.0, 3880.0, 0.60, "S1_H1", conviction_tier="STANDARD")
        blocked_21 = rm.evaluate_signal(twenty_first, state, mode=ExecutionMode.FULL_AUTO)
        assert blocked_21.approved is False
        assert "Max open positions reached (20/20)" in blocked_21.reason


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
        rm = RiskManager(RiskConfig(max_open_positions=5, max_synthetic_open_positions=3))
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)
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


def test_triple_barrier_labels_purged_split_and_platt_calibration() -> None:
    spec = ALL_INSTRUMENTS["EURUSD"]
    df_c, _ = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=600, seed=77)
    feat_df, prep = build_feature_table(df_c, horizon_bars=4, spread_points=spec.typical_spread_points, max_barrier_bars=12)
    assert len(FEATURE_COLUMNS) == 26
    assert all(col in feat_df.columns for col in FEATURE_COLUMNS)
    assert prep["remaining_feature_nans_post_trim"] == 0
    assert {"tb_long_win", "tb_short_win", "tb_long_r", "tb_short_r"}.issubset(feat_df.columns)
    assert set(feat_df["tb_long_win"].unique()).issubset({0, 1})

    tr, va, te = chronological_split(feat_df, train_frac=0.60, val_frac=0.20, embargo_bars=12)
    assert (va.index.min() - tr.index.max()) == 13
    assert (te.index.min() - va.index.max()) == 13

    rng = np.random.default_rng(12)
    raw_probs = rng.uniform(0.25, 0.75, size=120)
    y_cal = (rng.random(120) < raw_probs).astype(int)
    cal = PlattCalibrator().fit(raw_probs, y_cal)
    transformed = cal.transform(raw_probs)
    assert np.all((transformed > 0.0) & (transformed < 1.0))


def test_execution_matched_backtest_sl_tp_breakeven_trailing() -> None:
    # Construct 12 cycles (120 bars) where price reaches +1.2R (triggering BE) before pulling back past entry
    rows = []
    signals = []
    base_epoch = 1795000000
    for c in range(12):
        for k in range(10):
            ep = base_epoch + (c * 10 + k) * 3600
            if k == 0:
                o, h, l, cl = 100.0, 100.5, 99.5, 100.0
                signals.append(1)
            elif k == 1:
                # Reaches +1.2R (sl_dist=3.0 -> +3.6) triggering BE move, never hits +2R TP
                o, h, l, cl = 100.0, 103.6, 99.8, 102.0
                signals.append(0)
            elif k == 2:
                # Drops below original entry to 96.5 -> protected by BE SL instead of full -3.0 SL!
                o, h, l, cl = 102.0, 102.0, 96.5, 98.0
                signals.append(0)
            else:
                o, h, l, cl = 100.0, 100.4, 99.6, 100.0
                signals.append(0)
            rows.append({"epoch": ep, "open": o, "high": h, "low": l, "close": cl, "atr_14": 2.0})

    df_bt = pd.DataFrame(rows)
    spec_eu = ALL_INSTRUMENTS["stpRNG"]
    em = simulate_execution_matched_backtest(
        df_bt,
        np.asarray(signals, dtype=int),
        spec_eu,
        "BE_Protection_Test",
        timeframe="H1",
    )
    assert em.total_trades == 12
    assert em.net_total_points >= -2.0  # Breakeven saved 12 * 3.0 = 36 points of SL losses

    # Counter-spike CRASH500 BUY stopping immediately should reflect gap slippage
    gap_rows = []
    gap_sigs = []
    for c in range(12):
        for k in range(4):
            ep = base_epoch + (c * 4 + k) * 3600
            if k == 0:
                gap_rows.append({"epoch": ep, "open": 2800.0, "high": 2801.0, "low": 2799.0, "close": 2800.0, "atr_14": 10.0})
                gap_sigs.append(1)
            elif k == 1:
                gap_rows.append({"epoch": ep, "open": 2800.0, "high": 2800.5, "low": 2780.0, "close": 2782.0, "atr_14": 10.0})
                gap_sigs.append(0)
            else:
                gap_rows.append({"epoch": ep, "open": 2790.0, "high": 2792.0, "low": 2788.0, "close": 2790.0, "atr_14": 10.0})
                gap_sigs.append(0)
    em_gap = simulate_execution_matched_backtest(
        pd.DataFrame(gap_rows),
        np.asarray(gap_sigs, dtype=int),
        ALL_INSTRUMENTS["CRASH500"],
        "Crash_Gap_Test",
        timeframe="H1",
    )
    assert em_gap.net_total_points < -(12 * 15.0)


def test_h4_multi_timeframe_adx_session_and_no_manual_lean() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        spec = ALL_INSTRUMENTS["EURUSD"]
        # Anchor H1 candles so the last closed bar falls cleanly at 02:00 UTC (outside 07-17 UTC session)
        n_bars = 300
        end_02_utc = 1795572000  # 2026-11-25 02:00:00 UTC
        epochs = [end_02_utc - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        closes = np.linspace(1.1200, 1.0900, n_bars)
        df_h1 = pd.DataFrame(
            {
                "epoch": epochs,
                "open": closes + 0.0003,
                "high": closes + 0.0008,
                "low": closes - 0.0008,
                "close": closes,
                "tick_volume": np.full(n_bars, 500),
            }
        )
        df_h1.to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        off_hours = scanner.analyze_symbol("EURUSD", force_directional=False, enable_session_filter=True)
        assert off_hours.direction == 0
        assert off_hours.strategy_id == "OUTSIDE_ACTIVE_SESSION"
        assert off_hours.h4_label == "H4_BEAR"

        # With session filter disabled on a flat stpRNG bar, force_directional=False must remain NEUTRAL (no MANUAL_LEAN)
        df_step, _ = generate_higher_timeframe_data(ALL_INSTRUMENTS["stpRNG"], timeframe="H1", n_candles=250, seed=5)
        df_step.to_csv(tmp_path / "stpRNG_H1_candles.csv", index=False)
        cand_step = scanner.analyze_symbol("stpRNG", force_directional=False)
        assert "MANUAL_LEAN" not in cand_step.strategy_id


def test_closed_trade_feedback_loop_and_auto_cooldown() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)

        adapter.feedback_engine.register_order("MERO-L1", "EURUSD", "S1_Trend_Breakout_H1", "STANDARD", 1.0900, 1.0880, 1.0940)
        adapter.feedback_engine.register_order("MERO-L2", "EURUSD", "S1_Trend_Breakout_H1", "STANDARD", 1.0920, 1.0900, 1.0960)

        now_ts = int(time.time())
        with open(tmp_path / "closed_trades.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["deal_ticket", "epoch", "order_id", "canonical_symbol", "side", "volume", "price_close", "profit", "swap", "commission", "close_reason"])
            w.writerow([9001, now_ts - 180, "MERO-L1", "EURUSD", "BUY_CLOSED", "0.10", "1.0880", "-50.00", "0.00", "0.00", "SL"])
            w.writerow([9002, now_ts - 60, "MERO-L2", "EURUSD", "BUY_CLOSED", "0.10", "1.0900", "-50.00", "0.00", "0.00", "SL"])

        sync_res = adapter.sync_account_state()
        assert sync_res["feedback_sync"]["new_deals"] == 2
        in_cd, cd_reason = adapter.feedback_engine.is_in_cooldown("EURUSD", "S1_Trend_Breakout_H1")
        assert in_cd is True

        sig = TradeSignal("EURUSD", 1, 1.0950, 1.0930, 1.0990, 0.60, "S1_Trend_Breakout_H1")
        blocked = rm.evaluate_signal(sig, state, cooldown_reason=cd_reason)
        assert blocked.approved is False
        assert "Strategy cooldown active" in blocked.reason

        cleared = adapter.feedback_engine.reset_cooldowns()
        assert cleared == 1
        assert adapter.feedback_engine.is_in_cooldown("EURUSD", "S1_Trend_Breakout_H1")[0] is False


def test_live_spread_guard_tick_sizing_correlation_heat_and_counter_spike() -> None:
    rm = RiskManager()
    state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)

    # 1. Counter-spike protection
    crash_buy = rm.evaluate_signal(TradeSignal("CRASH500", 1, 2750.0, 2730.0, 2790.0, 0.60, "S1_H1"), state)
    assert crash_buy.approved is False and "Counter-spike" in crash_buy.reason
    boom_sell = rm.evaluate_signal(TradeSignal("BOOM500", -1, 5600.0, 5630.0, 5540.0, 0.60, "S1_H1"), state)
    assert boom_sell.approved is False and "Counter-spike" in boom_sell.reason

    # 2. Spread spike guard (>12% of SL distance)
    wide_spec = LiveSymbolSpec("EURUSD", 1.0900, 1.0908, 0.0008, 0.00001, 1.0, 0.00001, 100000.0, 0.01, 0.01, 50.0)
    eu_sig = TradeSignal("EURUSD", 1, 1.0900, 1.0875, 1.0950, 0.60, "S1_H1", conviction_tier="A_PLUS")
    spread_blk = rm.evaluate_signal(eu_sig, state, live_spec=wide_spec)
    assert spread_blk.approved is False and "Spread spike guard" in spread_blk.reason

    # 3. Live broker tick-value & conviction tier sizing (0.30% A+ / 0.18% Standard)
    tight_spec = LiveSymbolSpec("EURUSD", 1.0900, 1.0901, 0.0001, 0.00001, 1.0, 0.00001, 100000.0, 0.01, 0.01, 50.0)
    ok_a = rm.evaluate_signal(eu_sig, state, live_spec=tight_spec)
    assert ok_a.approved is True and ok_a.risk_amount_currency == 30.0 and ok_a.position_size_units == 0.12

    std_sig = TradeSignal("EURUSD", 1, 1.0900, 1.0875, 1.0950, 0.55, "S1_H1", conviction_tier="STANDARD")
    ok_std = rm.evaluate_signal(std_sig, state, live_spec=tight_spec)
    assert ok_std.approved is True and ok_std.risk_amount_currency == 18.0 and ok_std.position_size_units == 0.07

    # 4. USD correlation cap (max 2 same-direction across EURUSD, XAUUSD, US100)
    state.open_positions["EURUSD"] = eu_sig
    state.open_positions["XAUUSD"] = TradeSignal("XAUUSD", 1, 2650.0, 2635.0, 2680.0, 0.60, "S1_H1")
    nas_buy = rm.evaluate_signal(TradeSignal("US100", 1, 18600.0, 18500.0, 18800.0, 0.60, "S1_H1"), state)
    assert nas_buy.approved is False and "USD correlation cap" in nas_buy.reason

    # 5. Portfolio heat cap ($395 used vs $400 max -> <$10 remaining blocks trade)
    state.open_positions.pop("XAUUSD")
    state.open_risk_by_symbol["EURUSD"] = 395.0
    heat_blk = rm.evaluate_signal(TradeSignal("stpRNG", 1, 7350.0, 7340.0, 7370.0, 0.60, "S4_H1"), state)
    assert heat_blk.approved is False and "Portfolio heat cap" in heat_blk.reason


def test_approval_time_risk_revalidation_ttl_drift_and_persisted_risk_state() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager(RiskConfig(max_open_positions=5, max_synthetic_open_positions=3))
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)

        # 1. Queue pending XAUUSD order, then fill 5 slots -> approval must reject instead of opening a 6th position
        dec_xau = rm.evaluate_signal(
            TradeSignal("XAUUSD", 1, 3500.0, 3480.0, 3540.0, 0.60, "S1_H1", atr=10.0),
            state,
            mode=ExecutionMode.SEMI_AUTO,
        )
        rec = adapter.dispatch_decision(dec_xau)
        oid = rec["order_id"]
        for sym in ("EURUSD", "stpRNG", "R_100", "CRASH500", "BOOM500"):
            state.open_positions[sym] = TradeSignal(sym, 1, 100.0, 95.0, 110.0, 0.58, "S1_H1")
        cap_res = adapter.approve_pending_order(oid)
        assert cap_res["status"] == "BLOCKED_BY_RISK"

        # 2. TTL expiry (>45m)
        state.open_positions.clear()
        dec2 = rm.evaluate_signal(
            TradeSignal("EURUSD", 1, 1.0900, 1.0880, 1.0940, 0.60, "S1_H1", atr=0.0010),
            state,
            mode=ExecutionMode.SEMI_AUTO,
        )
        oid2 = adapter.dispatch_decision(dec2)["order_id"]
        adapter._pending_created_at[oid2] = time.time() - 3000.0
        ttl_res = adapter.approve_pending_order(oid2)
        assert ttl_res["status"] == "EXPIRED_SIGNAL_TTL"

        # 3. Price drift expiry (> 0.5x ATR)
        dec3 = rm.evaluate_signal(
            TradeSignal("EURUSD", 1, 1.0900, 1.0880, 1.0940, 0.60, "S1_H1", atr=0.0010),
            state,
            mode=ExecutionMode.SEMI_AUTO,
        )
        oid3 = adapter.dispatch_decision(dec3)["order_id"]
        with open(tmp_path / "symbol_specs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["canonical_symbol", "broker_symbol", "bid", "ask", "spread_points", "point", "digits", "tick_value", "tick_size", "contract_size", "min_lot", "lot_step", "max_lot"])
            w.writerow(["EURUSD", "EURUSD", "1.09190", "1.09200", "0.00010", "0.00001", 5, "1.0", "0.00001", "100000.0", "0.01", "0.01", "50.0"])
        drift_res = adapter.approve_pending_order(oid3)
        assert drift_res["status"] == "EXPIRED_PRICE_DRIFT"

        # 4. Persisted risk_state.json retains peak_equity across adapter restarts
        with open(tmp_path / "account_state.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "balance", "equity", "margin_free", "trade_mode", "open_mero_count", "total_account_positions"])
            w.writerow([int(time.time()), "10500.00", "10500.00", "10500.00", 0, 0, 0])
        adapter.sync_account_state()
        assert state.peak_equity == 10500.0

        restarted_state = AccountState()
        restarted_adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=restarted_state, allow_live_trading=False)
        assert restarted_state.peak_equity == 10500.0
        assert restarted_adapter.account_state.peak_equity == 10500.0


def test_expanded_25_symbol_portfolio_counter_spike_and_synthetic_cap() -> None:
    assert len(ALL_INSTRUMENTS) == 29
    assert len(DEFAULT_LIVE_PORTFOLIO) == 16
    assert all(sym in ALL_INSTRUMENTS for sym in DEFAULT_LIVE_PORTFOLIO)
    for req in ("XAUUSD", "EURUSD", "US100", "USDJPY", "GBPUSD", "EURJPY", "GBPJPY", "R_10", "1HZ10V", "R_50", "1HZ75V", "R_100", "1HZ100V", "BOOM500"):
        assert req in DEFAULT_LIVE_PORTFOLIO
    for pruned in ("BOOM1000", "R_75", "R_25", "BOOM300N", "CRASH300N", "CRASH500", "CRASH1000", "stpRNG", "JD10", "JD25", "JD50", "JD75", "JD100"):
        assert pruned not in DEFAULT_LIVE_PORTFOLIO
        assert pruned in ALL_INSTRUMENTS

    for sym in ("JD75", "BOOM300N", "CRASH1000", "R_10", "1HZ50V"):
        df_c, _ = generate_higher_timeframe_data(ALL_INSTRUMENTS[sym], timeframe="H1", n_candles=80, seed=9)
        assert len(df_c) == 80

    rm = RiskManager()
    state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)

    # Counter-spike guard across all BOOM/CRASH series
    for c_sym in ("CRASH300N", "CRASH500", "CRASH1000"):
        blk = rm.evaluate_signal(TradeSignal(c_sym, 1, 2000.0, 1980.0, 2040.0, 0.60, "S1_H1"), state)
        assert blk.approved is False and "Counter-spike" in blk.reason
    for b_sym in ("BOOM300N", "BOOM500", "BOOM1000"):
        blk = rm.evaluate_signal(TradeSignal(b_sym, -1, 5000.0, 5030.0, 4940.0, 0.60, "S1_H1"), state)
        assert blk.approved is False and "Counter-spike" in blk.reason

    assert rm.evaluate_signal(TradeSignal("CRASH1000", -1, 2000.0, 2020.0, 1960.0, 0.60, "S4_H1"), state).approved is True
    assert rm.evaluate_signal(TradeSignal("BOOM300N", 1, 5000.0, 4970.0, 5060.0, 0.60, "S5_H1"), state).approved is True
    assert rm.evaluate_signal(TradeSignal("JD75", 1, 4000.0, 3950.0, 4100.0, 0.60, "S1_H1"), state).approved is True

    # Jump-index family cap (max 3/3 Jump indices blocks 4th Jump while allowing Volatility & EURUSD)
    state.open_positions["JD10"] = TradeSignal("JD10", 1, 3800.0, 3760.0, 3880.0, 0.58, "S1_H1")
    state.open_positions["JD25"] = TradeSignal("JD25", -1, 3900.0, 3940.0, 3820.0, 0.58, "S1_H1")
    state.open_positions["JD50"] = TradeSignal("JD50", -1, 4000.0, 4050.0, 3900.0, 0.58, "S1_H1")

    fourth_jump = rm.evaluate_signal(TradeSignal("JD75", 1, 2750.0, 2680.0, 2890.0, 0.60, "S1_H1"), state)
    assert fourth_jump.approved is False and "Max Jump-index positions reached" in fourth_jump.reason
    assert rm.evaluate_signal(TradeSignal("R_75", 1, 43500.0, 43000.0, 44500.0, 0.60, "S5_H1"), state).approved is True

    # Max synthetic open positions cap (13/13 blocks 14th synthetic while reserving 7 financial slots)
    extra_syns = (
        "R_10", "1HZ10V", "R_25", "1HZ25V", "R_50", "1HZ50V", "R_75", "1HZ75V",
        "R_100", "1HZ100V",
    )
    for s_sym in extra_syns:
        state.open_positions[s_sym] = TradeSignal(s_sym, 1, 100.0, 95.0, 110.0, 0.58, "S5_H1")
    assert len(state.open_positions) == 13

    fourteenth_syn = rm.evaluate_signal(TradeSignal("stpRNG", 1, 7400.0, 7380.0, 7440.0, 0.60, "S4_H1"), state)
    assert fourteenth_syn.approved is False and "Max synthetic positions reached" in fourteenth_syn.reason

    eu_ok = rm.evaluate_signal(TradeSignal("EURUSD", 1, 1.0900, 1.0875, 1.0950, 0.60, "S1_H1"), state)
    assert eu_ok.approved is True
    ej_ok = rm.evaluate_signal(TradeSignal("EURJPY", 1, 166.00, 165.40, 167.20, 0.60, "S1_H1"), state)
    assert ej_ok.approved is True


def test_economic_calendar_blackout_guard_financial_vs_synthetic() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        # Anchor H1 bar on 2026-11-25 13:00:00 UTC (epoch=1795611600, active financial session)
        bar_end = 1795611600
        n_bars = 260
        epochs = [bar_end - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        closes = np.linspace(1.0800, 1.1100, n_bars)
        df_eu = pd.DataFrame(
            {
                "epoch": epochs,
                "open": closes - 0.0002,
                "high": closes + 0.0006,
                "low": closes - 0.0006,
                "close": closes,
                "tick_volume": np.full(n_bars, 700),
            }
        )
        df_eu.to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        now_epoch = int(time.time())
        with open(tmp_path / "economic_calendar.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["event_id", "epoch", "currency", "impact", "title", "forecast", "previous", "actual"])
            w.writerow(["ev_nfp_1", now_epoch + 1200, "USD", "HIGH", "Non-Farm Payrolls", "180K", "165K", ""])

        news_eng = MacroNewsEngine(bridge_dir=tmp_path, blackout_before_min=45, blackout_after_min=30, allow_network=False)
        for fin_sym in ("EURUSD", "XAUUSD", "US100"):
            assess = news_eng.evaluate_symbol_news(fin_sym, now_epoch=now_epoch)
            assert assess.in_blackout is True
            assert "Non-Farm Payrolls" in assess.blackout_reason

        syn_assess = news_eng.evaluate_symbol_news("R_75", now_epoch=now_epoch)
        assert syn_assess.in_blackout is False
        assert syn_assess.calendar_source == "synthetic_exempt"

        imminent = news_eng.get_imminent_high_impact_events(["EURUSD", "R_75"], within_minutes=25, now_epoch=now_epoch)
        assert len(imminent) == 1 and imminent[0][1] == ["EURUSD"]

        scanner = LiveH1Scanner(bridge_dir=tmp_path, news_engine=news_eng)
        eu_cand = scanner.analyze_symbol("EURUSD", force_directional=False)
        assert eu_cand.direction == 0
        assert eu_cand.strategy_id == "NEWS_BLACKOUT_GUARD"

        # RiskManager + dispatch_candidate_to_bot defense-in-depth check
        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        rm = RiskManager()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)
        bot = TelegramSignalBot(adapter=adapter, outbox_path=tmp_path / "telegram_outbox.json")
        forced_eu = scanner.analyze_symbol("EURUSD", force_directional=True)
        blk = dispatch_candidate_to_bot(forced_eu, scanner, rm, state, adapter, bot, ExecutionMode.SEMI_AUTO, "", "")
        assert blk["adapter_status"] == "BLOCKED_BY_RISK"
        assert "Macro news guard" in blk["reason"]


def test_macro_news_headline_sentiment_veto_and_briefing() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        bar_end = 1795611600  # 13:00 UTC (within active session)
        n_bars = 260
        epochs = [bar_end - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        closes = np.linspace(1.0750, 1.1150, n_bars)
        df_eu = pd.DataFrame(
            {
                "epoch": epochs,
                "open": closes - 0.0002,
                "high": closes + 0.0006,
                "low": closes - 0.0006,
                "close": closes,
                "tick_volume": np.full(n_bars, 800),
            }
        )
        df_eu.to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        now_epoch = int(time.time())
        news_eng = MacroNewsEngine(bridge_dir=tmp_path, allow_network=False)
        news_eng.inject_headlines(
            [
                news_eng.score_headline(
                    "Hot CPI and hawkish Fed rate hike outlook trigger dollar rallies",
                    source="FXStreet",
                    published_epoch=now_epoch - 600,
                ),
                news_eng.score_headline(
                    "Inflation surges as strong payrolls lift yields surge and USD gains",
                    source="ForexLive",
                    published_epoch=now_epoch - 300,
                ),
            ]
        )

        eu_assess = news_eng.evaluate_symbol_news("EURUSD", now_epoch=now_epoch)
        xau_assess = news_eng.evaluate_symbol_news("XAUUSD", now_epoch=now_epoch)
        jd_assess = news_eng.evaluate_symbol_news("JD50", now_epoch=now_epoch)
        assert eu_assess.asset_sentiment <= -0.50 and eu_assess.sentiment_label == "BEARISH"
        assert xau_assess.asset_sentiment <= -0.45 and xau_assess.sentiment_label == "BEARISH"
        assert jd_assess.asset_sentiment == 0.0 and jd_assess.sentiment_label == "NEUTRAL"

        # With neutral headlines first, strong EU uptrend produces BUY (+1); with hawkish USD headlines it vetoes
        scanner = LiveH1Scanner(bridge_dir=tmp_path, news_engine=MacroNewsEngine(bridge_dir=tmp_path, allow_network=False))
        clear_cand = scanner.analyze_symbol("EURUSD", force_directional=False)
        assert clear_cand.direction == 1

        scanner_veto = LiveH1Scanner(bridge_dir=tmp_path, news_engine=news_eng)
        vetoed_cand = scanner_veto.analyze_symbol("EURUSD", force_directional=False)
        assert vetoed_cand.direction == 0
        assert vetoed_cand.strategy_id == "MACRO_NEWS_VETO"

        briefing = news_eng.format_news_briefing_html(now_epoch=now_epoch)
        assert "EURUSD" in briefing and "XAUUSD" in briefing and "Hot CPI" in briefing


def test_scanner_warm_cache_speed_and_chunked_telegram_scan() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        spec = ALL_INSTRUMENTS["EURUSD"]
        df_c, _ = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=300, seed=19)
        df_c[["epoch", "open", "high", "low", "close"]].to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        t0 = time.perf_counter()
        _ = scanner.analyze_symbol("EURUSD", force_directional=False)
        cold_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        _ = scanner.analyze_symbol("EURUSD", force_directional=False)
        warm_sec = time.perf_counter() - t1
        assert warm_sec < 0.10, f"Expected fast warm cache < 0.10s, got {warm_sec:.4f}s (cold={cold_sec:.2f}s)"

        _ = scanner.scan_new_closed_bars(("EURUSD",))
        assert scanner.scan_new_closed_bars(("EURUSD",)) == []

    # Verify 25-symbol grouped /scan summary and Telegram chunk splitting
    fake_cands = [
        LiveSignalCandidate(
            symbol=sym,
            timeframe="H1",
            bar_epoch=1795611600,
            direction=(1 if i % 3 == 0 else (-1 if i % 3 == 1 else 0)),
            entry_price=100.0 + i,
            stop_loss=98.0 + i,
            take_profit=104.0 + i,
            atr=1.5,
            confidence=0.60,
            ai_prob_up=0.58,
            strategy_id="S1_Trend_Breakout_AI_H1" if i % 3 != 2 else "NEUTRAL_NO_EDGE",
            regime_label="regime_0",
            h4_trend=1,
            h4_label="H4_BULL",
            adx_14=24.0,
            tp_hit_prob=0.43,
            conviction_tier="A_PLUS" if i % 3 == 0 else "STANDARD",
        )
        for i, sym in enumerate(DEFAULT_LIVE_PORTFOLIO)
    ]
    summary_html = format_scan_summary_html(fake_cands)
    assert "Macro Financial" in summary_html and "Volatility Indices" in summary_html and "Boom" in summary_html
    for sym in DEFAULT_LIVE_PORTFOLIO:
        assert f"/signal_{sym}" in summary_html

    chunks = split_html_chunks(summary_html, max_len=900)
    assert len(chunks) >= 2
    assert all(len(c) <= 900 for c in chunks)
    rejoined = "\n".join(chunks)
    for sym in DEFAULT_LIVE_PORTFOLIO:
        assert f"/signal_{sym}" in rejoined


def test_mt5_offline_heartbeat_guard_stale_inbox_and_live_data_check() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        acc_file = tmp_path / "account_state.csv"
        with open(acc_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "balance", "equity", "margin_free", "trade_mode", "open_mero_count", "total_account_positions"])
            w.writerow([int(time.time()) - 300, "10000.00", "10000.00", "9800.00", 0, 0, 0])

        # Backdate mtime 300s to simulate Deriv MT5 closed / EA stopped
        stale_ts = time.time() - 300.0
        os.utime(acc_file, (stale_ts, stale_ts))

        state = AccountState()
        rm = RiskManager()
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False, risk_manager=rm)
        bot = TelegramSignalBot(adapter=adapter, outbox_path=tmp_path / "telegram_outbox.json")
        scanner = LiveH1Scanner(bridge_dir=tmp_path)

        sync_stale = adapter.sync_account_state()
        assert sync_stale["synced"] is True
        assert sync_stale["mt5_online"] is False
        assert sync_stale["stale_seconds"] >= 290.0

        sig = TradeSignal("BOOM500", 1, 5850.0, 5815.0, 5920.0, 0.56, "S2_H1")
        dec = rm.evaluate_signal(sig, state, mode=ExecutionMode.SEMI_AUTO)
        oid = adapter.dispatch_decision(dec)["order_id"]

        blocked_offline = adapter.approve_pending_order(oid)
        assert blocked_offline["status"] == "MT5_TERMINAL_OFFLINE"
        assert list((tmp_path / "inbox").glob("*.csv")) == []

        # Refresh account_state.csv mtime -> approval succeeds and writes 9 columns (including created_epoch)
        now_ts = time.time()
        os.utime(acc_file, (now_ts, now_ts))
        approved = adapter.approve_pending_order(oid)
        assert approved["status"] == "ORDER_SENT_TO_MT5_DEMO"
        inbox_row = (tmp_path / "inbox" / f"{oid}.csv").read_text(encoding="utf-8").strip().split(",")
        assert len(inbox_row) == 9
        assert int(inbox_row[8]) >= int(now_ts) - 5

        # require_live_data=True must refuse simulated fallback signals
        sim_cand = LiveSignalCandidate(
            symbol="JD100",
            timeframe="H1",
            bar_epoch=1795611600,
            direction=1,
            entry_price=2419.68,
            stop_loss=2321.26,
            take_profit=2616.52,
            atr=65.0,
            confidence=0.55,
            ai_prob_up=0.55,
            strategy_id="S1_Trend_Breakout_H1",
            regime_label="regime_1",
            data_source="structural_reference_H1",
        )
        refused = dispatch_candidate_to_bot(
            cand=sim_cand,
            scanner=scanner,
            rm=rm,
            state=state,
            adapter=adapter,
            bot=bot,
            mode=ExecutionMode.SEMI_AUTO,
            token="",
            chat_id="",
            require_live_data=True,
        )
        assert refused["adapter_status"] == "BLOCKED_NON_LIVE_DATA"


def test_v313_r75_sizing_guard_jd100_positive_tp_and_us100_session() -> None:
    rm = RiskManager()
    state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)

    # 1. R_75 Deriv tick_value/contract_size anomaly (0.00010 / 0.01 = 0.01 vs contract_size=1.0)
    r75_spec = LiveSymbolSpec("R_75", 42409.62, 42425.40, 15.78, 0.01, 0.00010, 0.01, 1.0, 0.01, 0.001, 15.0)
    r75_sig = TradeSignal("R_75", -1, 42409.62, 43309.62, 40609.62, 0.60, "S5_H1", conviction_tier="A_PLUS")
    r75_dec = rm.evaluate_signal(r75_sig, state, live_spec=r75_spec)
    assert r75_dec.approved is True
    assert r75_dec.risk_amount_currency == 30.0
    assert r75_dec.position_size_units == 0.033

    # 2. Non-positive TP/SL rejection
    bad_tp = rm.evaluate_signal(TradeSignal("JD100", -1, 35.0, 60.0, -15.0, 0.60, "S1_H1"), state)
    assert bad_tp.approved is False and "non-positive" in bad_tp.reason

    # 3. Minimum-lot effective risk cap on small equity
    small_state = AccountState(starting_balance=500.0, current_equity=500.0, peak_equity=500.0, daily_start_equity=500.0)
    xau_spec = LiveSymbolSpec("XAUUSD", 3647.64, 3647.80, 0.16, 0.01, 1.0, 0.01, 100.0, 0.01, 0.01, 10.0)
    too_risky = rm.evaluate_signal(TradeSignal("XAUUSD", -1, 3647.64, 3677.64, 3587.64, 0.60, "S1_H1"), small_state, live_spec=xau_spec)
    assert too_risky.approved is False and "exceeds max cap" in too_risky.reason

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        # 4. JD100 live-spread positive TP guard even with low ~33.0 price
        n_bars = 260
        bar_end_19 = 1795633200  # 2026-11-25 19:00:00 UTC
        epochs = [bar_end_19 - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        jd_closes = np.linspace(38.0, 33.0, n_bars)
        pd.DataFrame(
            {
                "epoch": epochs,
                "open": jd_closes + 0.08,
                "high": jd_closes + 0.25,
                "low": jd_closes - 0.25,
                "close": jd_closes,
                "tick_volume": np.full(n_bars, 400),
            }
        ).to_csv(tmp_path / "JD100_H1_candles.csv", index=False)

        with open(tmp_path / "symbol_specs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["canonical_symbol", "broker_symbol", "bid", "ask", "spread_points", "point", "digits", "tick_value", "tick_size", "contract_size", "min_lot", "lot_step", "max_lot"])
            w.writerow(["JD100", "Jump 100 Index", "32.88", "32.94", "0.06", "0.01", "2", "0.01", "0.01", "1.0", "0.10", "0.01", "61.0"])

        # 5. US100 active in NY afternoon (19:00 UTC) while EURUSD is OUTSIDE_ACTIVE_SESSION
        nas_closes = np.linspace(26900.0, 27400.0, n_bars)
        pd.DataFrame(
            {
                "epoch": epochs,
                "open": nas_closes - 15.0,
                "high": nas_closes + 40.0,
                "low": nas_closes - 40.0,
                "close": nas_closes,
                "tick_volume": np.full(n_bars, 15000),
            }
        ).to_csv(tmp_path / "US100_H1_candles.csv", index=False)

        eu_closes = np.linspace(1.1000, 1.0900, n_bars)
        pd.DataFrame(
            {
                "epoch": epochs,
                "open": eu_closes + 0.0003,
                "high": eu_closes + 0.0008,
                "low": eu_closes - 0.0008,
                "close": eu_closes,
                "tick_volume": np.full(n_bars, 500),
            }
        ).to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        jd_cand = scanner.analyze_symbol("JD100", force_directional=True)
        assert jd_cand.stop_loss > 0.0 and jd_cand.take_profit > 0.0

        eu_cand = scanner.analyze_symbol("EURUSD", force_directional=False, enable_session_filter=True)
        us_cand = scanner.analyze_symbol("US100", force_directional=False, enable_session_filter=True)
        assert eu_cand.strategy_id == "OUTSIDE_ACTIVE_SESSION"
        assert us_cand.strategy_id != "OUTSIDE_ACTIVE_SESSION"


def test_v314_versioned_performance_report_and_digest_sync() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        # Seed legacy registry entries (without explicit app_version) spanning v3.0.0, v3.1.2, v3.1.3, v3.1.4
        registry = {
            "MERO-V300": {"order_id": "MERO-V300", "symbol": "EURUSD", "strategy_id": "S1_Trend_Breakout_H1", "registered_at": 1795770113},
            "MERO-R75B": {"order_id": "MERO-R75B", "symbol": "R_75", "strategy_id": "S5_Streak_Spike_Catcher_H1", "registered_at": 1796048355},
            "MERO-V312B": {"order_id": "MERO-V312B", "symbol": "R_25", "strategy_id": "S5_Streak_Spike_Catcher_AI_H1", "registered_at": 1796050000},
            "MERO-V313A": {"order_id": "MERO-V313A", "symbol": "R_25", "strategy_id": "S5_Streak_Spike_Catcher_AI_H1", "registered_at": 1796216563},
            "MERO-V313B": {"order_id": "MERO-V313B", "symbol": "BOOM500", "strategy_id": "S5_Streak_Spike_Catcher_H1", "registered_at": 1796313629},
            "MERO-V314H": {"order_id": "MERO-V314H", "symbol": "R_10", "strategy_id": "S5_Streak_Spike_Catcher_AI_H1", "registered_at": 1796370000},
        }
        (tmp_path / "order_registry.json").write_text(json.dumps(registry), encoding="utf-8")

        state = AccountState(starting_balance=10000.0, current_equity=10000.0, peak_equity=10000.0, daily_start_equity=10000.0)
        adapter = MT5BrokerAdapter(bridge_dir=tmp_path, account_state=state, allow_live_trading=False)
        # Register a brand-new order via register_order (auto-stamped with APP_VERSION)
        adapter.feedback_engine.register_order("MERO-CURA", "1HZ100V", "S5_Streak_Spike_Catcher_AI_H1", "A_PLUS", 2254.0, 2195.0, 2373.0)

        now_ts = int(time.time())
        with open(tmp_path / "closed_trades.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["deal_ticket", "epoch", "order_id", "canonical_symbol", "side", "volume", "price_close", "profit", "swap", "commission", "close_reason"])
            w.writerow([1001, 1795650000, "MERO-LEG1", "XAUUSD", "BUY_CLOSED", "0.01", "3680.0", "194.00", "0.00", "0.00", "TP"])
            w.writerow([1002, 1795785000, "MERO-V300", "EURUSD", "BUY_CLOSED", "0.10", "1.0950", "45.00", "0.00", "0.00", "TP"])
            w.writerow([1003, 1796050000, "MERO-R75B", "R_75", "BUY_CLOSED", "2.00", "42700.0", "1220.30", "0.00", "0.00", "MANUAL_OR_EA"])
            w.writerow([1004, 1796055000, "MERO-V312B", "R_25", "BUY_CLOSED", "1.50", "3020.0", "-29.02", "0.00", "0.00", "SL"])
            w.writerow([1005, 1796267618, "MERO-V313A", "R_25", "BUY_CLOSED", "1.80", "3085.8", "65.67", "-0.38", "0.00", "TP"])
            w.writerow([1006, 1796345588, "MERO-V313B", "BOOM500", "BUY_CLOSED", "0.47", "5892.6", "41.54", "-1.75", "0.00", "TP"])
            w.writerow([1007, 1796379858, "MERO-V314H", "R_10", "BUY_CLOSED", "2.46", "4961.6", "65.92", "0.00", "0.00", "TP"])
            w.writerow([1008, now_ts - 60, "MERO-CURA", "1HZ100V", "BUY_CLOSED", "1.00", "2373.0", "55.00", "0.00", "0.00", "TP"])

        sync_res = adapter.sync_account_state()
        assert sync_res["feedback_sync"]["new_deals"] == 8

        ver_summary = adapter.feedback_engine.get_version_performance_summary()
        versions_by_name = {v["version"]: v for v in ver_summary["versions"]}
        assert {APP_VERSION, "v3.1.4", "v3.1.3", "v3.1.2", "v3.0.0", "v2.x_legacy"}.issubset(versions_by_name.keys())
        assert versions_by_name["v3.1.3"]["wins"] == 2 and round(versions_by_name["v3.1.3"]["net_pnl"], 2) == 105.08
        assert versions_by_name["v3.1.4"]["wins"] == 1 and versions_by_name["v3.1.4"]["net_pnl"] == 65.92
        assert versions_by_name[APP_VERSION]["wins"] == 1 and versions_by_name[APP_VERSION]["net_pnl"] == 55.0

        # Optimal version per pair must pick v3.1.3 for R_25 (+65.29 beats v3.1.2 -29.02)
        opt_map = {o["symbol"]: o for o in ver_summary["optimal_version_by_symbol"]}
        assert opt_map["R_25"]["best_version"] == "v3.1.3"

        full_html = adapter.feedback_engine.format_performance_html()
        for expected_tag in (APP_VERSION, "v3.1.4", "v3.1.3", "v3.1.2", "v3.0.0", "v2.x_legacy", "Optimal Version per Pair", "Latest Closed Trades", "BOOM500"):
            assert expected_tag in full_html

        chunks = split_html_chunks(full_html, max_len=900)
        assert len(chunks) >= 1 and all(len(c) <= 900 for c in chunks)
        rejoined = "\n".join(chunks)
        assert "v3.1.3" in rejoined and "v3.1.4" in rejoined and APP_VERSION in rejoined

        only_313 = adapter.feedback_engine.format_performance_html(version_filter="3.1.3")
        assert "VERSION DEEP DIVE: v3.1.3" in only_313 and "BOOM500" in only_313 and "1HZ100V" not in only_313


def test_v320_micro50_profile_isolation_min_lot_and_drawdown_guard() -> None:
    from dataclasses import replace

    demo_prof = get_account_profile("demo")
    assert len(demo_prof.portfolio) == 16
    assert demo_prof.bridge_subfolder == "mero_trade"
    assert demo_prof.risk_config.max_open_positions == 20
    assert demo_prof.risk_config.force_min_lot is False

    micro_prof = get_account_profile("micro50")
    assert micro_prof.portfolio == ("1HZ75V", "R_50", "R_10")
    assert micro_prof.bridge_subfolder == "mero_trade_micro50"
    assert micro_prof.risk_config.max_open_positions == 2
    assert micro_prof.risk_config.force_min_lot is True
    assert micro_prof.risk_config.max_drawdown_breaker_pct == 0.50

    rm = RiskManager(config=micro_prof.risk_config)
    state = AccountState(starting_balance=50.0, current_equity=50.0, peak_equity=50.0, daily_start_equity=50.0)

    specs = {
        "1HZ75V": LiveSymbolSpec("1HZ75V", 2995.89, 2997.11, 1.22, 0.01, 0.01, 0.01, 1.0, 0.05, 0.001, 80.0),
        "R_50": LiveSymbolSpec("R_50", 76.37, 76.40, 0.0264, 0.0001, 0.0001, 0.0001, 1.0, 4.0, 0.01, 3700.0),
        "R_10": LiveSymbolSpec("R_10", 4989.06, 4989.25, 0.188, 0.001, 0.001, 0.001, 1.0, 0.50, 0.01, 400.0),
        "1HZ100V": LiveSymbolSpec("1HZ100V", 2182.77, 2183.33, 0.56, 0.01, 0.01, 0.01, 1.0, 1.0, 0.01, 330.0),
        "1HZ25V": LiveSymbolSpec("1HZ25V", 965485.48, 965555.53, 70.05, 0.01, 0.01, 0.01, 1.0, 0.005, 0.001, 2.0),
    }

    dec_1hz75 = rm.evaluate_signal(TradeSignal("1HZ75V", -1, 2995.89, 3057.69, 2872.29, 0.60, "S5_H1"), state, live_spec=specs["1HZ75V"])
    assert dec_1hz75.approved is True and dec_1hz75.position_size_units == 0.05 and dec_1hz75.risk_amount_currency == 3.09

    dec_r50 = rm.evaluate_signal(TradeSignal("R_50", 1, 76.37, 75.40, 78.31, 0.60, "S4_AI_H1"), state, live_spec=specs["R_50"])
    assert dec_r50.approved is True and dec_r50.position_size_units == 4.0 and dec_r50.risk_amount_currency == 3.88

    dec_r10 = rm.evaluate_signal(TradeSignal("R_10", 1, 4989.06, 4976.90, 5013.38, 0.62, "S5_AI_H1"), state, live_spec=specs["R_10"])
    assert dec_r10.approved is True and dec_r10.position_size_units == 0.50 and dec_r10.risk_amount_currency == 6.08

    # Heavy Volatility indices (> $9 SL at min_lot) must be rejected on $50
    blk_100v = rm.evaluate_signal(TradeSignal("1HZ100V", 1, 2182.77, 2127.14, 2294.03, 0.65, "S5_AI_H1"), state, live_spec=specs["1HZ100V"])
    assert blk_100v.approved is False and "exceeds max cap" in blk_100v.reason
    blk_25v = rm.evaluate_signal(TradeSignal("1HZ25V", 1, 965485.48, 959327.48, 977801.48, 0.65, "S5_AI_H1"), state, live_spec=specs["1HZ25V"])
    assert blk_25v.approved is False and "exceeds max cap" in blk_25v.reason

    # Max 2 open positions cap
    state.open_positions["1HZ75V"] = dec_1hz75.signal
    state.open_risk_by_symbol["1HZ75V"] = dec_1hz75.risk_amount_currency
    state.open_positions["R_50"] = dec_r50.signal
    state.open_risk_by_symbol["R_50"] = dec_r50.risk_amount_currency
    blk_third = rm.evaluate_signal(dec_r10.signal, state, live_spec=specs["R_10"])
    assert blk_third.approved is False and "Max open positions reached (2/2)" in blk_third.reason

    # Hard -50% drawdown circuit breaker at $25 equity
    dd_state = AccountState(starting_balance=50.0, current_equity=25.0, peak_equity=50.0, daily_start_equity=30.0)
    blk_dd = rm.evaluate_signal(dec_1hz75.signal, dd_state, live_spec=specs["1HZ75V"])
    assert blk_dd.approved is False and "Max drawdown circuit breaker" in blk_dd.reason

    # A+ only filter mode
    rm_aplus = RiskManager(config=replace(micro_prof.risk_config, require_a_plus_only=True))
    blk_std = rm_aplus.evaluate_signal(
        TradeSignal("1HZ75V", -1, 2995.89, 3057.69, 2872.29, 0.55, "S5_H1", conviction_tier="STANDARD"),
        state=AccountState(starting_balance=50.0, current_equity=50.0, peak_equity=50.0, daily_start_equity=50.0),
        live_spec=specs["1HZ75V"],
    )
    assert blk_std.approved is False and "A_PLUS" in blk_std.reason

    # File-bridge Real account (trade_mode=2) blocks when allow_live_trading=False and executes when True
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        with open(tmp_path / "account_state.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "balance", "equity", "margin_free", "trade_mode", "open_mero_count", "total_account_positions"])
            w.writerow([int(time.time()), "50.00", "50.00", "45.00", 2, 0, 0])

        guarded = MT5BrokerAdapter(bridge_dir=tmp_path, allow_live_trading=False, risk_manager=rm)
        res_blk = guarded.dispatch_decision(rm.evaluate_signal(dec_1hz75.signal, AccountState(50.0, 50.0, 50.0, 50.0), mode=ExecutionMode.FULL_AUTO, live_spec=specs["1HZ75V"]))
        assert res_blk["status"] == "BLOCKED_BY_DEMO_GUARDRAIL"

        unlocked = MT5BrokerAdapter(bridge_dir=tmp_path, allow_live_trading=True, risk_manager=rm)
        res_ok = unlocked.dispatch_decision(rm.evaluate_signal(dec_1hz75.signal, AccountState(50.0, 50.0, 50.0, 50.0), mode=ExecutionMode.FULL_AUTO, live_spec=specs["1HZ75V"]))
        assert res_ok["status"] == "ORDER_SENT_TO_MT5_DEMO" and (tmp_path / "inbox" / f"{res_ok['order_id']}.csv").exists()


def test_v330_seven_financial_net_usd_jpy_caps_news_and_s2_disabled() -> None:
    rm = RiskManager()
    assert rm.config.require_a_plus_only is False
    assert rm.config.enable_s2_pullback is False

    # 1. Net-USD correlation cap (USDJPY inverted vs EURUSD/GBPUSD/XAUUSD/US100)
    usd_state = AccountState(10000.0, 10000.0, 10000.0, 10000.0)
    usd_state.open_positions["EURUSD"] = TradeSignal("EURUSD", 1, 1.0850, 1.0825, 1.0900, 0.60, "S1_H1")
    usd_state.open_positions["GBPUSD"] = TradeSignal("GBPUSD", 1, 1.2650, 1.2620, 1.2710, 0.60, "S1_H1")
    # SELL USDJPY is Short USD (3rd same-dir USD) -> MUST REJECT
    uj_short_blk = rm.evaluate_signal(TradeSignal("USDJPY", -1, 154.0, 154.5, 153.0, 0.60, "S1_H1"), usd_state)
    assert uj_short_blk.approved is False and "USD correlation cap" in uj_short_blk.reason
    # BUY USDJPY is Long USD (opposite USD dir) -> MUST APPROVE
    uj_long_ok = rm.evaluate_signal(TradeSignal("USDJPY", 1, 154.0, 153.5, 155.0, 0.60, "S1_H1"), usd_state)
    assert uj_long_ok.approved is True

    # 2. Net-JPY correlation cap across USDJPY, EURJPY, GBPJPY
    jpy_state = AccountState(10000.0, 10000.0, 10000.0, 10000.0)
    jpy_state.open_positions["USDJPY"] = TradeSignal("USDJPY", 1, 154.0, 153.5, 155.0, 0.60, "S1_H1")
    jpy_state.open_positions["EURJPY"] = TradeSignal("EURJPY", 1, 166.0, 165.4, 167.2, 0.60, "S1_H1")
    gj_long_blk = rm.evaluate_signal(TradeSignal("GBPJPY", 1, 194.5, 193.8, 195.9, 0.60, "S1_H1"), jpy_state)
    assert gj_long_blk.approved is False and "JPY correlation cap" in gj_long_blk.reason
    gj_short_ok = rm.evaluate_signal(TradeSignal("GBPJPY", -1, 194.5, 195.2, 193.1, 0.60, "S1_H1"), jpy_state)
    assert gj_short_ok.approved is True

    # 3. JPY live tick_value/tick_size sizing must NOT be overwritten by contract_size=100000
    jpy_spec = LiveSymbolSpec("USDJPY", 154.000, 154.015, 0.015, 0.001, 0.65, 0.001, 100000.0, 0.01, 0.01, 50.0)
    jpy_dec = rm.evaluate_signal(
        TradeSignal("USDJPY", 1, 154.000, 153.500, 155.000, 0.60, "S1_H1", conviction_tier="A_PLUS"),
        AccountState(10000.0, 10000.0, 10000.0, 10000.0),
        live_spec=jpy_spec,
    )
    assert jpy_dec.approved is True and jpy_dec.position_size_units == 0.09

    # 4. Synthetics still allow STANDARD tier (A_PLUS-only NOT enabled on demo)
    syn_std = rm.evaluate_signal(
        TradeSignal("R_10", 1, 4980.0, 4968.0, 5004.0, 0.55, "S5_H1", conviction_tier="STANDARD"),
        AccountState(10000.0, 10000.0, 10000.0, 10000.0),
    )
    assert syn_std.approved is True

    # 5. USD/EUR/GBP/JPY economic calendar blackouts & RSS sentiment scoring
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        now_ep = 1796500000
        with open(tmp_path / "economic_calendar.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["event_id", "epoch", "currency", "impact", "title", "forecast", "previous", "actual"])
            w.writerow([501, now_ep + 900, "JPY", "HIGH", "BoJ Policy Rate Decision", "0.50", "0.25", ""])
            w.writerow([502, now_ep + 1200, "GBP", "HIGH", "BoE Official Bank Rate", "4.50", "4.75", ""])

        news = MacroNewsEngine(bridge_dir=tmp_path, allow_network=False)
        assert news.evaluate_symbol_news("USDJPY", now_epoch=now_ep).in_blackout is True
        assert news.evaluate_symbol_news("EURJPY", now_epoch=now_ep).in_blackout is True
        assert news.evaluate_symbol_news("GBPJPY", now_epoch=now_ep).in_blackout is True
        assert news.evaluate_symbol_news("GBPUSD", now_epoch=now_ep).in_blackout is True
        assert news.evaluate_symbol_news("EURUSD", now_epoch=now_ep).in_blackout is False

        news.inject_headlines([MacroNewsEngine.score_headline("BoJ hikes rates as yen rallies sharply", source="FXStreet", published_epoch=now_ep - 600)])
        assert news.evaluate_symbol_news("USDJPY", now_epoch=now_ep).asset_sentiment < -0.25
        assert news.evaluate_symbol_news("EURJPY", now_epoch=now_ep).asset_sentiment < -0.25
        assert news.evaluate_symbol_news("GBPJPY", now_epoch=now_ep).asset_sentiment < -0.25
        briefing = news.format_news_briefing_html(now_epoch=now_ep)
        for fin_sym in ("XAUUSD", "EURUSD", "US100", "USDJPY", "GBPUSD", "EURJPY", "GBPJPY"):
            assert fin_sym in briefing

        # 6. JPY Asian-session hours (03:00 UTC active for USDJPY, inactive for EURUSD) & S2 disabled
        n_bars = 260
        bar_end_03 = 1795575600  # 2026-11-25 03:00:00 UTC
        epochs = [bar_end_03 - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        uj_closes = np.linspace(150.0, 155.0, n_bars)
        pd.DataFrame(
            {"epoch": epochs, "open": uj_closes - 0.1, "high": uj_closes + 0.3, "low": uj_closes - 0.3, "close": uj_closes, "tick_volume": np.full(n_bars, 900)}
        ).to_csv(tmp_path / "USDJPY_H1_candles.csv", index=False)
        eu_closes = np.linspace(1.08, 1.10, n_bars)
        pd.DataFrame(
            {"epoch": epochs, "open": eu_closes - 0.0002, "high": eu_closes + 0.0006, "low": eu_closes - 0.0006, "close": eu_closes, "tick_volume": np.full(n_bars, 900)}
        ).to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        uj_cand = scanner.analyze_symbol("USDJPY", force_directional=False, enable_session_filter=True)
        eu_cand = scanner.analyze_symbol("EURUSD", force_directional=False, enable_session_filter=True)
        assert uj_cand.strategy_id != "OUTSIDE_ACTIVE_SESSION"
        assert eu_cand.strategy_id == "OUTSIDE_ACTIVE_SESSION"
        assert uj_cand.rule_votes.get("S2_Trend_Pullback", 0) == 0


def test_v331_xauusd_ai_only_enforcement() -> None:
    assert APP_VERSION == "v3.3.1"
    rm = RiskManager()
    assert rm.config.ai_only_symbols == ("XAUUSD",)

    state = AccountState(10000.0, 10000.0, 10000.0, 10000.0)
    # Raw rule breakout on XAUUSD must be rejected
    xau_raw = rm.evaluate_signal(
        TradeSignal("XAUUSD", 1, 3650.0, 3630.0, 3690.0, 0.55, "S1_Trend_Breakout_H1", conviction_tier="STANDARD"),
        state,
    )
    assert xau_raw.approved is False and "requires AI-confirmed setup" in xau_raw.reason

    # AI-confirmed A_PLUS and AI_TripleBarrier_H1 setups on XAUUSD must still be approved
    xau_aplus = rm.evaluate_signal(
        TradeSignal("XAUUSD", 1, 3650.0, 3630.0, 3690.0, 0.62, "S1_Trend_Breakout_AI_H1", conviction_tier="A_PLUS"),
        state,
    )
    assert xau_aplus.approved is True

    xau_tb = rm.evaluate_signal(
        TradeSignal("XAUUSD", 1, 3650.0, 3630.0, 3690.0, 0.58, "AI_TripleBarrier_H1", conviction_tier="STANDARD"),
        state,
    )
    assert xau_tb.approved is True

    # Other financial and synthetic symbols keep allowing STANDARD raw strategies
    assert rm.evaluate_signal(
        TradeSignal("EURUSD", 1, 1.0850, 1.0825, 1.0900, 0.55, "S1_Trend_Breakout_H1", conviction_tier="STANDARD"),
        state,
    ).approved is True
    assert rm.evaluate_signal(
        TradeSignal("USDJPY", 1, 154.00, 153.50, 155.00, 0.55, "S1_Trend_Breakout_H1", conviction_tier="STANDARD"),
        state,
    ).approved is True
    assert rm.evaluate_signal(
        TradeSignal("1HZ75V", -1, 2900.0, 2950.0, 2800.0, 0.55, "S5_Streak_Spike_Catcher_H1", conviction_tier="STANDARD"),
        state,
    ).approved is True
    assert rm.evaluate_signal(
        TradeSignal("R_10", 1, 4980.0, 4968.0, 5004.0, 0.55, "S5_Streak_Spike_Catcher_H1", conviction_tier="STANDARD"),
        state,
    ).approved is True

    # LiveH1Scanner must intercept raw S1 breakout on XAUUSD when AI gate is closed, while EURUSD still emits S1_Trend_Breakout_H1
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        n_bars = 260
        bar_end_10 = 1795600800  # 2026-11-25 10:00:00 UTC
        epochs = [bar_end_10 - (n_bars - 1 - i) * 3600 for i in range(n_bars)]
        # Mild upward drift followed by strong final rally -> ADX >= 0.20, z_ma_20 > 1.0, z_ma_50 > 0.0, H4_BULL
        base = np.linspace(3500.0, 3550.0, n_bars)
        accel = np.zeros(n_bars)
        accel[-30:] = np.linspace(0.0, 65.0, 30)
        xau_closes = base + accel
        pd.DataFrame(
            {
                "epoch": epochs,
                "open": xau_closes - 2.0,
                "high": xau_closes + 5.0,
                "low": xau_closes - 5.0,
                "close": xau_closes,
                "tick_volume": np.full(n_bars, 1200),
            }
        ).to_csv(tmp_path / "XAUUSD_H1_candles.csv", index=False)

        eu_base = np.linspace(1.0700, 1.0800, n_bars)
        eu_accel = np.zeros(n_bars)
        eu_accel[-30:] = np.linspace(0.0, 0.0150, 30)
        eu_closes = eu_base + eu_accel
        pd.DataFrame(
            {
                "epoch": epochs,
                "open": eu_closes - 0.0003,
                "high": eu_closes + 0.0008,
                "low": eu_closes - 0.0008,
                "close": eu_closes,
                "tick_volume": np.full(n_bars, 1200),
            }
        ).to_csv(tmp_path / "EURUSD_H1_candles.csv", index=False)

        scanner = LiveH1Scanner(bridge_dir=tmp_path)
        _ = scanner.analyze_symbol("XAUUSD", force_directional=False, enable_session_filter=False)
        _ = scanner.analyze_symbol("EURUSD", force_directional=False, enable_session_filter=False)
        scanner._model_cache["XAUUSD"]["ai_gate_passed"] = False
        scanner._model_cache["EURUSD"]["ai_gate_passed"] = False
        scanner._analysis_cache.clear()

        xau_cand = scanner.analyze_symbol("XAUUSD", force_directional=False, enable_session_filter=False)
        assert xau_cand.rule_votes.get("S1_Trend_Breakout", 0) == 1
        assert xau_cand.direction == 0
        assert xau_cand.strategy_id == "AI_CONFIRMATION_REQUIRED"

        eu_cand = scanner.analyze_symbol("EURUSD", force_directional=False, enable_session_filter=False)
        assert eu_cand.rule_votes.get("S1_Trend_Breakout", 0) == 1
        assert eu_cand.direction == 1
        assert eu_cand.strategy_id == "S1_Trend_Breakout_H1"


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
    test_triple_barrier_labels_purged_split_and_platt_calibration()
    test_execution_matched_backtest_sl_tp_breakeven_trailing()
    test_h4_multi_timeframe_adx_session_and_no_manual_lean()
    test_closed_trade_feedback_loop_and_auto_cooldown()
    test_live_spread_guard_tick_sizing_correlation_heat_and_counter_spike()
    test_approval_time_risk_revalidation_ttl_drift_and_persisted_risk_state()
    test_expanded_25_symbol_portfolio_counter_spike_and_synthetic_cap()
    test_economic_calendar_blackout_guard_financial_vs_synthetic()
    test_macro_news_headline_sentiment_veto_and_briefing()
    test_scanner_warm_cache_speed_and_chunked_telegram_scan()
    test_mt5_offline_heartbeat_guard_stale_inbox_and_live_data_check()
    test_v313_r75_sizing_guard_jd100_positive_tp_and_us100_session()
    test_v314_versioned_performance_report_and_digest_sync()
    test_v320_micro50_profile_isolation_min_lot_and_drawdown_guard()
    test_v330_seven_financial_net_usd_jpy_caps_news_and_s2_disabled()
    test_v331_xauusd_ai_only_enforcement()
    print("ALL 27 UNIT TEST SUITES PASSED.")

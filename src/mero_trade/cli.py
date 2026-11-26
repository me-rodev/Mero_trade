"""End-to-end Higher-Timeframe (H1/H4) Multi-Asset Research, Walk-Forward AI, and MT5 + Telegram Demo Runner."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from mero_trade.analytics.randomness import run_randomness_audit
from mero_trade.backtest.engine import run_strategy_tournament
from mero_trade.config import ALL_INSTRUMENTS, RAW_DATA_DIR, REPORTS_DIR
from mero_trade.data.mt5_client import load_or_fetch_instrument_data
from mero_trade.execution.mt5_adapter import MT5BrokerAdapter
from mero_trade.execution.risk import AccountState, ExecutionMode, RiskManager, TradeSignal
from mero_trade.ml.pipeline import run_walk_forward_ml_suite
from mero_trade.notifications.telegram_bot import TelegramSignalBot

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mero_trade.cli")


def generate_multi_asset_svg(
    all_results: Dict[str, Any],
    output_dir: Path,
    timeframe: str = "H1",
) -> Path:
    """Generate a high-resolution SVG chart comparing Synthetic Indices vs Gold, EURUSD, and Nasdaq on H1/H4."""
    output_dir.mkdir(parents=True, exist_ok=True)
    symbols: List[str] = list(all_results["symbols"].keys())

    width = 1160
    height = 460
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif;">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.0f}" y="30" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">Mero Trade Higher-Timeframe ({timeframe}) Audit: Synthetics vs Gold (XAUUSD), EURUSD &amp; Nasdaq (US100)</text>',
    ]

    # Panel 1 (Left): Out-of-Sample ROC-AUC [y range: 0.42 to 0.64]
    p1_x0, p1_y0, p1_w, p1_h = 65, 65, 480, 310
    svg_lines.append(f'<rect x="{p1_x0}" y="{p1_y0}" width="{p1_w}" height="{p1_h}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg_lines.append(f'<text x="{p1_x0 + p1_w/2}" y="{p1_y0 - 10}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1f2937">Out-of-Sample Test ROC-AUC (with 95% CI)</text>')

    def y_auc(val: float) -> float:
        clamped = min(0.64, max(0.42, val))
        return p1_y0 + p1_h - ((clamped - 0.42) / 0.22) * p1_h

    for tick_v in (0.45, 0.50, 0.55, 0.60):
        yy = y_auc(tick_v)
        color = "#dc2626" if abs(tick_v - 0.50) < 1e-6 else "#e5e7eb"
        dash = 'stroke-dasharray="5,4" stroke-width="1.5"' if abs(tick_v - 0.50) < 1e-6 else 'stroke-width="1"'
        svg_lines.append(f'<line x1="{p1_x0}" y1="{yy:.1f}" x2="{p1_x0 + p1_w}" y2="{yy:.1f}" stroke="{color}" {dash}/>')
        svg_lines.append(f'<text x="{p1_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick_v:.2f}</text>')

    step_x1 = p1_w / len(symbols)
    for idx, sym in enumerate(symbols):
        cx = p1_x0 + (idx + 0.5) * step_x1
        sym_res = all_results["symbols"][sym]
        is_fin = not sym_res["spec"]["category"].startswith("synthetic_")
        best_m = sym_res["ml"]["best_val_selected_model"]
        m_metrics = sym_res["ml"]["models"][best_m]
        auc = m_metrics["test_roc_auc"]
        lo = m_metrics["test_auc_ci95_low"]
        hi = m_metrics["test_auc_ci95_high"]

        y_mid = y_auc(auc)
        y_lo = y_auc(lo)
        y_hi = y_auc(hi)
        dot_color = "#059669" if is_fin else "#2563eb"

        svg_lines.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#374151" stroke-width="2"/>')
        svg_lines.append(f'<line x1="{cx - 5:.1f}" y1="{y_hi:.1f}" x2="{cx + 5:.1f}" y2="{y_hi:.1f}" stroke="#374151" stroke-width="2"/>')
        svg_lines.append(f'<line x1="{cx - 5:.1f}" y1="{y_lo:.1f}" x2="{cx + 5:.1f}" y2="{y_lo:.1f}" stroke="#374151" stroke-width="2"/>')
        svg_lines.append(f'<circle cx="{cx:.1f}" cy="{y_mid:.1f}" r="5.5" fill="{dot_color}"/>')
        svg_lines.append(f'<text x="{cx:.1f}" y="{p1_y0 + p1_h + 18}" text-anchor="middle" font-size="10" font-weight="600" fill="{dot_color}">{sym}</text>')
        svg_lines.append(f'<text x="{cx:.1f}" y="{y_mid - 10:.1f}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="{dot_color}">{auc:.3f}</text>')

    # Panel 2 (Right): Gross vs Net Profit Factor [y range: 0.0 to 2.2]
    p2_x0, p2_y0, p2_w, p2_h = 615, 65, 505, 310
    svg_lines.append(f'<rect x="{p2_x0}" y="{p2_y0}" width="{p2_w}" height="{p2_h}" fill="#f9fafb" stroke="#d1d5db"/>')
    svg_lines.append(f'<text x="{p2_x0 + p2_w/2}" y="{p2_y0 - 10}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1f2937">AI Strategy Profit Factor ({timeframe}): Gross vs Net of Spread</text>')

    def y_pf(val: float) -> float:
        clamped = min(2.20, max(0.0, val))
        return p2_y0 + p2_h - (clamped / 2.20) * p2_h

    for tick_pf in (0.50, 1.00, 1.30, 1.80):
        yy = y_pf(tick_pf)
        if abs(tick_pf - 1.30) < 1e-6:
            color, dash = "#dc2626", 'stroke-dasharray="5,4" stroke-width="1.5"'
        elif abs(tick_pf - 1.00) < 1e-6:
            color, dash = "#4b5563", 'stroke-width="1.2"'
        else:
            color, dash = "#e5e7eb", 'stroke-width="1"'
        svg_lines.append(f'<line x1="{p2_x0}" y1="{yy:.1f}" x2="{p2_x0 + p2_w}" y2="{yy:.1f}" stroke="{color}" {dash}/>')
        svg_lines.append(f'<text x="{p2_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick_pf:.2f}</text>')

    step_x2 = p2_w / len(symbols)
    bar_w = 15
    for idx, sym in enumerate(symbols):
        cx = p2_x0 + (idx + 0.5) * step_x2
        sym_res = all_results["symbols"][sym]
        is_fin = not sym_res["spec"]["category"].startswith("synthetic_")
        tourn = sym_res["backtest_tournament"]
        ai_row = next(r for r in tourn if r["strategy_name"].startswith("AI_WalkForward"))
        pfg = ai_row["profit_factor_gross"]
        pfn = ai_row["profit_factor_net"]

        yg = y_pf(pfg)
        yn = y_pf(pfn)
        y_base = p2_y0 + p2_h
        lbl_color = "#059669" if is_fin else "#1f2937"

        svg_lines.append(f'<rect x="{cx - bar_w - 1.5:.1f}" y="{yg:.1f}" width="{bar_w}" height="{max(1.0, y_base - yg):.1f}" fill="#16a34a" opacity="0.85"/>')
        svg_lines.append(f'<rect x="{cx + 1.5:.1f}" y="{yn:.1f}" width="{bar_w}" height="{max(1.0, y_base - yn):.1f}" fill="#ea580c" opacity="0.90"/>')
        svg_lines.append(f'<text x="{cx:.1f}" y="{p2_y0 + p2_h + 18}" text-anchor="middle" font-size="10" font-weight="600" fill="{lbl_color}">{sym}</text>')
        svg_lines.append(f'<text x="{cx + 1.5 + bar_w/2:.1f}" y="{yn - 5:.1f}" text-anchor="middle" font-size="8.5" font-weight="bold" fill="#9a3412">{pfn:.2f}</text>')

    # Legend
    svg_lines.append('<circle cx="80" cy="420" r="5" fill="#2563eb"/>')
    svg_lines.append('<text x="92" y="424" font-size="11" fill="#374151">Synthetic Indices (R_75, 1HZ75V, R_100, CRASH500, BOOM500, stpRNG)</text>')
    svg_lines.append('<circle cx="490" cy="420" r="5" fill="#059669"/>')
    svg_lines.append('<text x="502" y="424" font-size="11" font-weight="600" fill="#059669">Macro / Financial (XAUUSD Gold, EURUSD, US100 Nasdaq)</text>')
    svg_lines.append('<rect x="830" y="413" width="12" height="12" fill="#16a34a" opacity="0.85"/>')
    svg_lines.append('<text x="846" y="424" font-size="11" fill="#374151">Gross PF</text>')
    svg_lines.append('<rect x="910" y="413" width="12" height="12" fill="#ea580c" opacity="0.90"/>')
    svg_lines.append('<text x="926" y="424" font-size="11" fill="#374151">Net PF (After Spread)</text>')
    svg_lines.append('<line x1="1045" y1="419" x2="1065" y2="419" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/>')
    svg_lines.append('<text x="1070" y="424" font-size="11" fill="#374151">Gate (1.30)</text>')

    svg_lines.append("</svg>")
    chart_path = output_dir / f"{timeframe.lower()}_multi_asset_audit_summary.svg"
    chart_path.write_text("\n".join(svg_lines), encoding="utf-8")
    return chart_path


def run_mt5_telegram_demo_workflow(timeframe: str = "H1") -> Dict[str, Any]:
    """Run an end-to-end verification of the MT5 Demo Adapter and Telegram Interactive Signal Bot."""
    state = AccountState(starting_balance=10_000.0, current_equity=10_000.0, peak_equity=10_000.0, daily_start_equity=10_000.0)
    rm = RiskManager()
    adapter = MT5BrokerAdapter(account_state=state, allow_live_trading=False)
    bot = TelegramSignalBot(adapter=adapter)

    # 1. XAUUSD (Gold) H1 Semi-Auto Signal -> User clicks [Approve Demo Order]
    sig_gold = TradeSignal(
        symbol="XAUUSD",
        direction=1,
        entry_price=2365.50,
        stop_loss=2355.50,
        take_profit=2385.50,
        confidence=0.585,
        strategy_id="AI_WalkForward_LogisticRegression_L2",
        regime_label="regime_1 (Active Session Bull Trend)",
    )
    dec_gold = rm.evaluate_signal(sig_gold, state, mode=ExecutionMode.SEMI_AUTO)
    msg_gold = bot.publish_decision(dec_gold, timeframe=timeframe)
    approve_res = bot.handle_callback(f"approve:{msg_gold['order_id']}")

    # 2. US100 (Nasdaq) H1 Semi-Auto Signal -> User clicks [Reject Signal]
    sig_nas = TradeSignal(
        symbol="US100",
        direction=1,
        entry_price=18620.0,
        stop_loss=18540.0,
        take_profit=18780.0,
        confidence=0.562,
        strategy_id="S1_Trend_Breakout",
        regime_label="regime_1 (NY Open Momentum)",
    )
    dec_nas = rm.evaluate_signal(sig_nas, state, mode=ExecutionMode.SEMI_AUTO)
    msg_nas = bot.publish_decision(dec_nas, timeframe=timeframe)
    reject_res = bot.handle_callback(f"reject:{msg_nas['order_id']}")

    # 3. EURUSD H1 Signal-Only Notification
    sig_eur = TradeSignal(
        symbol="EURUSD",
        direction=-1,
        entry_price=1.08450,
        stop_loss=1.08700,
        take_profit=1.07950,
        confidence=0.558,
        strategy_id="AI_WalkForward_HistGradientBoosting",
        regime_label="regime_0 (London Session Pullback)",
    )
    dec_eur = rm.evaluate_signal(sig_eur, state, mode=ExecutionMode.SIGNAL_ONLY)
    msg_eur = bot.publish_decision(dec_eur, timeframe=timeframe)

    return {
        "gold_semi_auto_approved": approve_res,
        "nasdaq_semi_auto_rejected": reject_res,
        "eurusd_signal_only": msg_eur["adapter_status"],
        "active_mt5_demo_positions": list(adapter.active_orders.keys()),
        "telegram_outbox_path": str(bot.outbox_path),
    }


def run_full_research_pipeline(
    timeframe: str = "H1",
    horizon_bars: int = 4,
    n_candles: int = 4_000,
) -> Dict[str, Any]:
    """Execute the Higher-Timeframe (H1/H4) statistical & walk-forward AI audit across all 9 instruments."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tf = timeframe.upper()

    full_report: Dict[str, Any] = {
        "pipeline_version": "0.2.0",
        "timeframe": tf,
        "horizon_bars": horizon_bars,
        "symbols": {},
    }

    for idx, (symbol, spec) in enumerate(ALL_INSTRUMENTS.items()):
        logger.info("Auditing %s (%s) on %s timeframe...", symbol, spec.display_name, tf)
        df_candles, df_ticks, dl_meta = load_or_fetch_instrument_data(
            spec=spec,
            timeframe=tf,
            n_candles=n_candles,
            output_dir=RAW_DATA_DIR,
            seed=200 + idx,
        )

        # Stage 2: Statistical Randomness & Memorylessness Audit
        rand_audit = run_randomness_audit(df_candles, df_ticks, symbol=symbol)

        # Stage 3: Walk-Forward AI Modeling Suite
        ml_res = run_walk_forward_ml_suite(df_candles, horizon_bars=horizon_bars)
        test_df = ml_res.pop("test_df")

        # Stage 4: Cost-Aware Strategy & AI Backtest Tournament
        tournament = run_strategy_tournament(
            df_test=test_df,
            spec=spec,
            best_ml_model_name=ml_res["best_val_selected_model"],
            horizon_bars=horizon_bars,
            timeframe=tf,
        )

        full_report["symbols"][symbol] = {
            "spec": {
                "display_name": spec.display_name,
                "category": spec.category,
                "timeframe": tf,
                "typical_spread_points": spec.typical_spread_points,
                "data_source": dl_meta["source"],
            },
            "randomness_audit": rand_audit.to_dict(),
            "ml": ml_res,
            "backtest_tournament": tournament,
        }

    chart_path = generate_multi_asset_svg(full_report, REPORTS_DIR, timeframe=tf)
    full_report["summary_chart_path"] = str(chart_path)
    full_report["mt5_telegram_demo_verification"] = run_mt5_telegram_demo_workflow(timeframe=tf)

    report_json_path = REPORTS_DIR / f"{tf.lower()}_multi_asset_audit_results.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    logger.info("Higher-timeframe (%s) multi-asset audit complete. Saved to %s", tf, report_json_path)
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Mero Trade Multi-Asset Higher-Timeframe AI & Execution Suite")
    parser.add_argument("--timeframe", type=str, default="H1", choices=["M1", "M15", "H1", "H4"], help="Candle timeframe")
    parser.add_argument("--horizon", type=int, default=4, help="Prediction horizon in bars (e.g., 4 H1 bars = 4 hours)")
    parser.add_argument("--bars", type=int, default=4000, help="Number of historical candles per symbol")
    args = parser.parse_args()
    run_full_research_pipeline(timeframe=args.timeframe, horizon_bars=args.horizon, n_candles=args.bars)


if __name__ == "__main__":
    main()

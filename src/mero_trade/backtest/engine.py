"""Cost-aware strategy backtesting engine with spread deduction and statistical gate validation."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from mero_trade.config import InstrumentSpec
from mero_trade.ml.compat import t_cdf


@dataclass
class BacktestMetrics:
    """Performance and risk metrics before and after transaction costs."""

    strategy_name: str
    symbol: str
    total_trades: int
    win_rate_gross: float
    win_rate_net: float
    gross_total_points: float
    spread_cost_points: float
    net_total_points: float
    profit_factor_gross: float
    profit_factor_net: float
    sharpe_gross: float
    sharpe_net: float
    max_drawdown_net_points: float
    net_expectancy_tstat: float
    net_expectancy_pvalue: float
    passes_validation_gate: bool
    gate_verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_metrics_from_pnl(
    strategy_name: str,
    symbol: str,
    gross_pnl: np.ndarray,
    net_pnl: np.ndarray,
    spread: float,
    trades_per_year: float,
) -> BacktestMetrics:
    """Compute spread-adjusted performance, Sharpe, drawdown, and t-test metrics from trade PnL arrays."""
    n_trades = int(len(net_pnl))
    if n_trades < 10:
        return BacktestMetrics(
            strategy_name=strategy_name,
            symbol=symbol,
            total_trades=n_trades,
            win_rate_gross=0.0,
            win_rate_net=0.0,
            gross_total_points=0.0,
            spread_cost_points=0.0,
            net_total_points=0.0,
            profit_factor_gross=0.0,
            profit_factor_net=0.0,
            sharpe_gross=0.0,
            sharpe_net=0.0,
            max_drawdown_net_points=0.0,
            net_expectancy_tstat=0.0,
            net_expectancy_pvalue=1.0,
            passes_validation_gate=False,
            gate_verdict="FAIL (Insufficient trades < 10)",
        )

    win_gross = float(np.mean(gross_pnl > 0))
    win_net = float(np.mean(net_pnl > 0))

    gross_gains = float(np.sum(gross_pnl[gross_pnl > 0]))
    gross_losses = float(np.abs(np.sum(gross_pnl[gross_pnl < 0])))
    pf_gross = gross_gains / max(gross_losses, 1e-9)

    net_gains = float(np.sum(net_pnl[net_pnl > 0]))
    net_losses = float(np.abs(np.sum(net_pnl[net_pnl < 0])))
    pf_net = net_gains / max(net_losses, 1e-9)

    std_gross = float(np.std(gross_pnl, ddof=1))
    std_net = float(np.std(net_pnl, ddof=1))

    sharpe_gross = float((np.mean(gross_pnl) / std_gross) * np.sqrt(trades_per_year)) if std_gross > 0 else 0.0
    sharpe_net = float((np.mean(net_pnl) / std_net) * np.sqrt(trades_per_year)) if std_net > 0 else 0.0

    cum_net = np.cumsum(net_pnl)
    running_peak = np.maximum.accumulate(np.insert(cum_net, 0, 0.0))[1:]
    drawdowns = running_peak - cum_net
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    t_stat = float(np.mean(net_pnl) / (std_net / np.sqrt(n_trades))) if std_net > 0 else 0.0
    p_val = float(1.0 - t_cdf(t_stat, df=max(1, n_trades - 1)))

    passes = bool(n_trades >= 30 and pf_net >= 1.30 and sharpe_net >= 1.0 and p_val < 0.01)
    if passes:
        verdict = "PASS: Positive net expectancy after spread with p < 0.01"
    else:
        reasons = []
        if n_trades < 30:
            reasons.append(f"Trades {n_trades} < 30")
        if pf_net < 1.30:
            reasons.append(f"Net PF {pf_net:.2f} < 1.30")
        if p_val >= 0.01:
            reasons.append(f"p={p_val:.3f} not significant")
        verdict = f"FAIL ({', '.join(reasons)})"

    return BacktestMetrics(
        strategy_name=strategy_name,
        symbol=symbol,
        total_trades=n_trades,
        win_rate_gross=round(win_gross, 4),
        win_rate_net=round(win_net, 4),
        gross_total_points=round(float(np.sum(gross_pnl)), 2),
        spread_cost_points=round(float(n_trades * spread), 2),
        net_total_points=round(float(np.sum(net_pnl)), 2),
        profit_factor_gross=round(pf_gross, 3),
        profit_factor_net=round(pf_net, 3),
        sharpe_gross=round(sharpe_gross, 2),
        sharpe_net=round(sharpe_net, 2),
        max_drawdown_net_points=round(max_dd, 2),
        net_expectancy_tstat=round(t_stat, 3),
        net_expectancy_pvalue=round(p_val, 4),
        passes_validation_gate=passes,
        gate_verdict=verdict,
    )


def evaluate_signal_series(
    df_test: pd.DataFrame,
    signals: np.ndarray,
    spec: InstrumentSpec,
    strategy_name: str,
    horizon_bars: int = 5,
    timeframe: str = "H1",
) -> BacktestMetrics:
    """Evaluate directional trading signals (+1 long, -1 short, 0 flat) over non-overlapping hold periods."""
    step_idx = np.arange(0, len(df_test), horizon_bars)
    sig_sub = signals[step_idx]
    fwd_changes = df_test["fwd_price_change"].to_numpy(dtype=float)[step_idx]

    active_mask = sig_sub != 0
    active_sigs = sig_sub[active_mask]
    active_moves = fwd_changes[active_mask]

    n_trades = int(len(active_sigs))
    spread = spec.typical_spread_points
    gross_pnl = active_sigs * active_moves
    net_pnl = gross_pnl - spread
    trades_per_year = max(1.0, (spec.bars_per_year(timeframe) / horizon_bars) * (max(n_trades, 1) / max(len(step_idx), 1)))
    return _compute_metrics_from_pnl(strategy_name, spec.symbol, gross_pnl, net_pnl, spread, trades_per_year)


def simulate_execution_matched_backtest(
    df_test: pd.DataFrame,
    signals: np.ndarray,
    spec: InstrumentSpec,
    strategy_name: str,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
    breakeven_r: float = 1.0,
    trail_start_r: float = 1.3,
    trail_dist_r: float = 0.8,
    max_hold_bars: int = 24,
    timeframe: str = "H1",
    slippage_points: float = 0.0,
) -> BacktestMetrics:
    """Bar-by-bar simulator matching live MT5 execution: SL/TP barriers, BE move, ATR trailing, and slippage."""
    n = len(df_test)
    spread = spec.typical_spread_points
    if n < 15:
        return _compute_metrics_from_pnl(strategy_name, spec.symbol, np.empty(0), np.empty(0), spread, 1.0)

    highs = df_test["high"].to_numpy(dtype=float)
    lows = df_test["low"].to_numpy(dtype=float)
    closes = df_test["close"].to_numpy(dtype=float)
    if "atr_14" in df_test.columns:
        atrs = df_test["atr_14"].to_numpy(dtype=float)
    else:
        atrs = pd.Series(highs - lows).rolling(14, min_periods=1).mean().to_numpy(dtype=float)

    gross_list: List[float] = []
    net_list: List[float] = []
    rr_ratio = tp_atr_mult / max(sl_atr_mult, 1e-6)
    next_free_idx = 0
    total_bars_used = 0

    for i in range(n - 1):
        if i < next_free_idx:
            continue
        side = int(signals[i])
        if side == 0:
            continue

        entry = closes[i]
        raw_atr = atrs[i]
        if not np.isfinite(raw_atr) or raw_atr <= 0.0:
            raw_atr = max(abs(entry) * 0.002, spread * 5.0, 1e-6)

        sl_dist = max(sl_atr_mult * raw_atr, spread * 5.0, 1e-6)
        tp_dist = sl_dist * rr_ratio
        cur_sl = entry - side * sl_dist
        tp = entry + side * tp_dist
        be_active = False

        is_counter_spike = (spec.symbol == "CRASH500" and side == 1) or (spec.symbol == "BOOM500" and side == -1)
        gap_slip = (0.25 * sl_dist) if is_counter_spike else 0.0

        end_idx = min(n - 1, i + max_hold_bars)
        exit_px = closes[end_idx] - side * slippage_points
        exit_j = end_idx

        for j in range(i + 1, end_idx + 1):
            hi = highs[j]
            lo = lows[j]

            # Conservative SL check first
            if (side == 1 and lo <= cur_sl) or (side == -1 and hi >= cur_sl):
                sl_slip = slippage_points + (gap_slip if not be_active else 0.0)
                exit_px = cur_sl - side * sl_slip
                exit_j = j
                break

            # TP check
            if (side == 1 and hi >= tp) or (side == -1 and lo <= tp):
                exit_px = tp
                exit_j = j
                break

            # Intra-trade management: Breakeven & ATR trailing stop
            fav = (hi - entry) if side == 1 else (entry - lo)
            if fav >= breakeven_r * sl_dist and not be_active:
                be_buffer = min(spread, 0.1 * sl_dist)
                be_level = entry + side * be_buffer
                cur_sl = max(cur_sl, be_level) if side == 1 else min(cur_sl, be_level)
                be_active = True

            if fav >= trail_start_r * sl_dist:
                trail_cand = (hi - trail_dist_r * sl_dist) if side == 1 else (lo + trail_dist_r * sl_dist)
                cur_sl = max(cur_sl, trail_cand) if side == 1 else min(cur_sl, trail_cand)
                be_active = True

        gross = side * (exit_px - entry)
        gross_list.append(float(gross))
        net_list.append(float(gross - spread))
        next_free_idx = exit_j + 1
        total_bars_used += max(1, exit_j - i)

    gross_arr = np.asarray(gross_list, dtype=float)
    net_arr = np.asarray(net_list, dtype=float)
    avg_hold = max(1.0, total_bars_used / max(len(net_arr), 1))
    occupancy = min(1.0, total_bars_used / max(n, 1))
    trades_per_year = max(1.0, (spec.bars_per_year(timeframe) / avg_hold) * max(occupancy, 0.05))
    return _compute_metrics_from_pnl(strategy_name, spec.symbol, gross_arr, net_arr, spread, trades_per_year)


def run_strategy_tournament(
    df_test: pd.DataFrame,
    spec: InstrumentSpec,
    best_ml_model_name: str,
    horizon_bars: int = 5,
    timeframe: str = "H1",
) -> List[Dict[str, Any]]:
    """Run rule-based strategies (S1, S2, S4, SpikeCatcher) and the selected AI model on the out-of-sample test set."""
    results: List[Dict[str, Any]] = []

    z20 = df_test["z_ma_20"].to_numpy(dtype=float)
    z50 = df_test["z_ma_50"].to_numpy(dtype=float)
    rsi = df_test["rsi_14"].to_numpy(dtype=float)
    bb_b = df_test["bb_pct_b_20"].to_numpy(dtype=float)
    streak = df_test["streak_signed"].to_numpy(dtype=float)
    probs = df_test[f"prob_{best_ml_model_name}"].to_numpy(dtype=float)

    ai_sig = np.where(probs >= 0.53, 1, np.where(probs <= 0.47, -1, 0))
    if np.sum(ai_sig != 0) < 15:
        q75 = float(np.percentile(probs, 75))
        q25 = float(np.percentile(probs, 25))
        if q75 > q25:
            ai_sig = np.where(probs >= q75, 1, np.where(probs <= q25, -1, 0))

    strategies = [
        ("S1_Trend_Breakout", np.where((z20 > 1.0) & (z50 > 0), 1, np.where((z20 < -1.0) & (z50 < 0), -1, 0))),
        ("S2_Trend_Pullback", np.where((z50 > 0.4) & (rsi < 0.0), 1, np.where((z50 < -0.4) & (rsi > 0.0), -1, 0))),
        ("S4_Mean_Reversion_BB_RSI", np.where((bb_b < 0.05) & (rsi < -0.35), 1, np.where((bb_b > 0.95) & (rsi > 0.35), -1, 0))),
        ("S5_Streak_Spike_Catcher", np.where(streak <= -4, 1, np.where(streak >= 4, -1, 0))),
        (f"AI_WalkForward_{best_ml_model_name}", ai_sig),
    ]

    for strat_name, sig_arr in strategies:
        raw_bt = evaluate_signal_series(df_test, sig_arr, spec, strat_name, horizon_bars, timeframe)
        em_bt = simulate_execution_matched_backtest(df_test, sig_arr, spec, strat_name, timeframe=timeframe)
        rec = raw_bt.to_dict()
        rec["execution_matched"] = {
            "trades": em_bt.total_trades,
            "win_rate_net": em_bt.win_rate_net,
            "profit_factor_net": em_bt.profit_factor_net,
            "sharpe_net": em_bt.sharpe_net,
            "net_total_points": em_bt.net_total_points,
            "passes_gate": em_bt.passes_validation_gate,
        }
        results.append(rec)

    return results

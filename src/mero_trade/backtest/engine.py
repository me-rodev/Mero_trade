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


def evaluate_signal_series(
    df_test: pd.DataFrame,
    signals: np.ndarray,
    spec: InstrumentSpec,
    strategy_name: str,
    horizon_bars: int = 5,
    timeframe: str = "H1",
) -> BacktestMetrics:
    """Evaluate directional trading signals (+1 long, -1 short, 0 flat) over non-overlapping hold periods."""
    # Subsample non-overlapping decision bars every horizon_bars to prevent overlapping trade distortion
    step_idx = np.arange(0, len(df_test), horizon_bars)
    sig_sub = signals[step_idx]
    fwd_changes = df_test["fwd_price_change"].to_numpy(dtype=float)[step_idx]

    active_mask = sig_sub != 0
    active_sigs = sig_sub[active_mask]
    active_moves = fwd_changes[active_mask]

    n_trades = int(len(active_sigs))
    if n_trades < 10:
        return BacktestMetrics(
            strategy_name=strategy_name,
            symbol=spec.symbol,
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

    gross_pnl = active_sigs * active_moves
    spread = spec.typical_spread_points
    net_pnl = gross_pnl - spread

    win_gross = float(np.mean(gross_pnl > 0))
    win_net = float(np.mean(net_pnl > 0))

    gross_gains = float(np.sum(gross_pnl[gross_pnl > 0]))
    gross_losses = float(np.abs(np.sum(gross_pnl[gross_pnl < 0])))
    pf_gross = gross_gains / max(gross_losses, 1e-9)

    net_gains = float(np.sum(net_pnl[net_pnl > 0]))
    net_losses = float(np.abs(np.sum(net_pnl[net_pnl < 0])))
    pf_net = net_gains / max(net_losses, 1e-9)

    trades_per_year = max(1.0, (spec.bars_per_year(timeframe) / horizon_bars) * (n_trades / len(step_idx)))
    std_gross = float(np.std(gross_pnl, ddof=1))
    std_net = float(np.std(net_pnl, ddof=1))

    sharpe_gross = float((np.mean(gross_pnl) / std_gross) * np.sqrt(trades_per_year)) if std_gross > 0 else 0.0
    sharpe_net = float((np.mean(net_pnl) / std_net) * np.sqrt(trades_per_year)) if std_net > 0 else 0.0

    cum_net = np.cumsum(net_pnl)
    running_peak = np.maximum.accumulate(np.insert(cum_net, 0, 0.0))[1:]
    drawdowns = running_peak - cum_net
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    t_stat = float(np.mean(net_pnl) / (std_net / np.sqrt(n_trades))) if std_net > 0 else 0.0
    # One-sided p-value testing H1: mean net expectancy > 0
    p_val = float(1.0 - t_cdf(t_stat, df=max(1, n_trades - 1)))

    passes = bool(n_trades >= 30 and pf_net >= 1.30 and sharpe_net >= 1.0 and p_val < 0.01)
    if passes:
        verdict = "PASS: Positive net expectancy after spread with p < 0.01"
    else:
        reasons = []
        if pf_net < 1.30:
            reasons.append(f"Net PF {pf_net:.2f} < 1.30")
        if p_val >= 0.01:
            reasons.append(f"p={p_val:.3f} not significant")
        verdict = f"FAIL ({', '.join(reasons)})"

    return BacktestMetrics(
        strategy_name=strategy_name,
        symbol=spec.symbol,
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


def run_strategy_tournament(
    df_test: pd.DataFrame,
    spec: InstrumentSpec,
    best_ml_model_name: str,
    horizon_bars: int = 5,
    timeframe: str = "H1",
) -> List[Dict[str, Any]]:
    """Run rule-based strategies (S1, S2, S4, SpikeCatcher) and the selected AI model on the out-of-sample test set."""
    results: List[BacktestMetrics] = []

    # 1. S1: Trend Breakout / Momentum (z_ma_20 > 1.0 in direction of z_ma_50)
    z20 = df_test["z_ma_20"].to_numpy(dtype=float)
    z50 = df_test["z_ma_50"].to_numpy(dtype=float)
    s1_sig = np.where((z20 > 1.0) & (z50 > 0), 1, np.where((z20 < -1.0) & (z50 < 0), -1, 0))
    results.append(evaluate_signal_series(df_test, s1_sig, spec, "S1_Trend_Breakout", horizon_bars, timeframe))

    # 2. S2: Trend Pullback (z_ma_50 trend + RSI pullback)
    rsi = df_test["rsi_14"].to_numpy(dtype=float)
    s2_sig = np.where((z50 > 0.4) & (rsi < 0.0), 1, np.where((z50 < -0.4) & (rsi > 0.0), -1, 0))
    results.append(evaluate_signal_series(df_test, s2_sig, spec, "S2_Trend_Pullback", horizon_bars, timeframe))

    # 3. S4: Bollinger / RSI Mean Reversion (fade extremes in low-vol regime)
    bb_b = df_test["bb_pct_b_20"].to_numpy(dtype=float)
    s4_sig = np.where((bb_b < 0.05) & (rsi < -0.35), 1, np.where((bb_b > 0.95) & (rsi > 0.35), -1, 0))
    results.append(evaluate_signal_series(df_test, s4_sig, spec, "S4_Mean_Reversion_BB_RSI", horizon_bars, timeframe))

    # 4. S5: Streak / Spike Catcher (fade extended consecutive bar streaks)
    streak = df_test["streak_signed"].to_numpy(dtype=float)
    s5_sig = np.where(streak <= -4, 1, np.where(streak >= 4, -1, 0))
    results.append(evaluate_signal_series(df_test, s5_sig, spec, "S5_Streak_Spike_Catcher", horizon_bars, timeframe))

    # 5. Walk-Forward AI Model (Selected on Validation Set, High-Confidence Threshold >= 0.53 or <= 0.47)
    prob_col = f"prob_{best_ml_model_name}"
    probs = df_test[prob_col].to_numpy(dtype=float)
    ai_sig = np.where(probs >= 0.53, 1, np.where(probs <= 0.47, -1, 0))
    if np.sum(ai_sig != 0) < 15:
        q75 = float(np.percentile(probs, 75))
        q25 = float(np.percentile(probs, 25))
        if q75 > q25:
            ai_sig = np.where(probs >= q75, 1, np.where(probs <= q25, -1, 0))

    results.append(
        evaluate_signal_series(
            df_test,
            ai_sig,
            spec,
            f"AI_WalkForward_{best_ml_model_name}",
            horizon_bars,
            timeframe,
        )
    )

    return [r.to_dict() for r in results]

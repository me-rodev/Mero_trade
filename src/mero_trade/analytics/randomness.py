"""Statistical randomness, martingale hypothesis, and Crash/Boom spike memorylessness tests."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mero_trade.ml.compat import (
    chi2_cdf,
    compute_kurtosis_excess,
    compute_skew,
    kstest_exponential,
    norm_cdf,
)


@dataclass
class RandomnessAuditResult:
    """Comprehensive statistical randomness report for a symbol."""

    symbol: str
    sample_size_bars: int
    sample_size_ticks: int
    # Return distribution moments
    mean_log_return: float
    std_log_return: float
    skewness: float
    kurtosis_excess: float
    # Serial correlation (Ljung-Box)
    autocorr_lag1: float
    autocorr_lag5: float
    ljung_box_q10: float
    ljung_box_p10: float
    abs_return_ljung_box_p10: float  # Volatility clustering
    # Variance Ratio (Lo-MacKinlay)
    vr_q2: float
    vr_q4: float
    vr_q8: float
    vr_q16: float
    vr_max_abs_z: float
    vr_min_pvalue: float
    # Runs test (Wald-Wolfowitz)
    runs_z_stat: float
    runs_pvalue: float
    # Hurst exponent
    hurst_exponent: float
    # Crash/Boom spike hazard analysis (if applicable)
    spike_audit: Optional[Dict[str, Any]]
    # Overall statistical verdict
    rejects_random_walk_at_1pct: bool
    verdict_summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def ljung_box_test(series: np.ndarray, max_lag: int = 10) -> Tuple[float, float]:
    """Compute the Ljung-Box Q-statistic and p-value up to max_lag."""
    x = series - np.mean(series)
    n = len(x)
    if n <= max_lag + 2:
        return 0.0, 1.0
    var = np.sum(x**2)
    if var <= 0:
        return 0.0, 1.0

    q_stat = 0.0
    for k in range(1, max_lag + 1):
        rk = np.sum(x[k:] * x[:-k]) / var
        q_stat += (rk**2) / (n - k)
    q_stat *= n * (n + 2)
    p_val = float(1.0 - chi2_cdf(q_stat, df=max_lag))
    return float(q_stat), p_val


from typing import Tuple


def lo_mackinlay_variance_ratio(log_prices: np.ndarray, q: int) -> Tuple[float, float, float]:
    """Compute Lo & MacKinlay (1988) heteroskedasticity-robust Variance Ratio VR(q), z*(q), and p-value."""
    n = len(log_prices) - 1
    if n <= 2 * q:
        return 1.0, 0.0, 1.0

    rets = np.diff(log_prices)
    mu = np.mean(rets)
    # 1-period variance estimator
    var_1 = np.sum((rets - mu) ** 2) / (n - 1)
    if var_1 <= 0:
        return 1.0, 0.0, 1.0

    # q-period overlapping variance estimator
    m = q * (n - q + 1) * (1.0 - q / n)
    q_diffs = log_prices[q:] - log_prices[:-q] - q * mu
    var_q = np.sum(q_diffs**2) / m
    vr = float(var_q / var_1)

    # Heteroskedasticity-consistent asymptotic variance theta(q)
    dev_sq = (rets - mu) ** 2
    denom = np.sum(dev_sq) ** 2
    theta = 0.0
    for j in range(1, q):
        delta_j = n * np.sum(dev_sq[j:] * dev_sq[:-j]) / denom
        weight = (2.0 * (q - j) / q) ** 2
        theta += weight * delta_j

    z_star = float((vr - 1.0) / np.sqrt(max(theta, 1e-12) / n))
    p_val = float(2.0 * (1.0 - float(norm_cdf(abs(z_star)))))
    return vr, z_star, p_val


def wald_wolfowitz_runs_test(returns: np.ndarray) -> Tuple[float, float]:
    """Perform the Wald-Wolfowitz runs test on the signs of non-zero returns."""
    non_zero = returns[returns != 0]
    if len(non_zero) < 30:
        return 0.0, 1.0

    signs = non_zero > 0
    n_pos = int(np.sum(signs))
    n_neg = int(len(signs) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0, 1.0

    n = n_pos + n_neg
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    expected_runs = 1.0 + (2.0 * n_pos * n_neg) / n
    var_runs = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / (n**2 * (n - 1.0))
    if var_runs <= 0:
        return 0.0, 1.0

    z = float((runs - expected_runs) / np.sqrt(var_runs))
    p_val = float(2.0 * (1.0 - float(norm_cdf(abs(z)))))
    return z, p_val


def estimate_hurst_exponent(log_prices: np.ndarray, max_lag: int = 100) -> float:
    """Estimate Hurst exponent H via scaling of lagged price differences (H=0.5 is Brownian random walk)."""
    lags = np.unique(np.logspace(0.3, np.log10(min(max_lag, len(log_prices) // 4)), num=20).astype(int))
    lags = lags[lags >= 2]
    tau = [np.std(log_prices[lag:] - log_prices[:-lag]) for lag in lags]
    valid = [(l, t) for l, t in zip(lags, tau) if t > 0]
    if len(valid) < 4:
        return 0.5
    x = np.log([v[0] for v in valid])
    y = np.log([v[1] for v in valid])
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def audit_crash_boom_spikes(tick_prices: np.ndarray, symbol: str) -> Dict[str, Any]:
    """Test whether Crash/Boom spikes exhibit memory or 'overdue' predictability vs a memoryless Poisson process."""
    diffs = np.diff(tick_prices)
    is_crash = "CRASH" in symbol.upper()

    # In Crash indices, normal ticks drift upward (>0) and spikes jump downward (< -3 * median_abs_diff)
    # In Boom indices, normal ticks drift downward (<0) and spikes jump upward (> +3 * median_abs_diff)
    med_abs = float(np.median(np.abs(diffs)))
    threshold = max(5.0 * med_abs, 0.25)
    if is_crash:
        spike_mask = diffs < -threshold
    else:
        spike_mask = diffs > threshold

    spike_indices = np.where(spike_mask)[0]
    n_ticks = len(diffs)
    n_spikes = len(spike_indices)
    if n_spikes < 5:
        return {
            "total_ticks": n_ticks,
            "detected_spikes": n_spikes,
            "empirical_mean_interval": None,
            "ks_exponential_pvalue": 1.0,
            "hazard_early_prob": None,
            "hazard_overdue_prob": None,
            "overdue_z_pvalue": 1.0,
            "is_memoryless": True,
        }

    intervals = np.diff(spike_indices)
    mean_interval = float(np.mean(intervals)) if len(intervals) > 0 else float(n_ticks / n_spikes)

    # 1. KS test of inter-spike intervals against Exponential(scale=mean_interval)
    if len(intervals) >= 8:
        _, ks_pval = kstest_exponential(intervals, mean_interval)
    else:
        ks_pval = 1.0

    # 2. Hazard rate comparison: track ticks-since-last-spike at every tick
    ticks_since_spike = np.zeros(n_ticks, dtype=int)
    counter = 0
    for i in range(n_ticks):
        ticks_since_spike[i] = counter
        if spike_mask[i]:
            counter = 0
        else:
            counter += 1

    early_mask = (ticks_since_spike >= 10) & (ticks_since_spike <= 250)
    overdue_mask = ticks_since_spike > 500

    n_early = int(np.sum(early_mask))
    n_overdue = int(np.sum(overdue_mask))
    spikes_early = int(np.sum(spike_mask[early_mask])) if n_early > 0 else 0
    spikes_overdue = int(np.sum(spike_mask[overdue_mask])) if n_overdue > 0 else 0

    p_early = float(spikes_early / n_early) if n_early > 0 else 0.0
    p_overdue = float(spikes_overdue / n_overdue) if n_overdue > 0 else 0.0

    # Two-proportion Z-test: H0 is p_early == p_overdue (memoryless process)
    if n_early > 50 and n_overdue > 50 and (spikes_early + spikes_overdue) > 0:
        p_pool = (spikes_early + spikes_overdue) / (n_early + n_overdue)
        se = np.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n_early + 1.0 / n_overdue), 1e-15))
        z_hazard = (p_overdue - p_early) / se
        p_hazard = float(2.0 * (1.0 - float(norm_cdf(abs(z_hazard)))))
    else:
        p_hazard = 1.0

    # Check net drift + jump balance: average return per tick across entire sample
    mean_tick_diff = float(np.mean(diffs))
    se_tick_diff = float(np.std(diffs, ddof=1) / np.sqrt(n_ticks))
    drift_balance_t = float(mean_tick_diff / max(se_tick_diff, 1e-12))
    drift_balance_p = float(2.0 * (1.0 - float(norm_cdf(abs(drift_balance_t)))))

    return {
        "total_ticks": n_ticks,
        "detected_spikes": n_spikes,
        "empirical_mean_interval_ticks": round(mean_interval, 1),
        "ks_exponential_pvalue": round(float(ks_pval), 4),
        "hazard_early_10_250_prob": round(p_early, 5),
        "hazard_overdue_gt500_prob": round(p_overdue, 5),
        "overdue_vs_early_pvalue": round(p_hazard, 4),
        "net_drift_plus_jump_tstat": round(drift_balance_t, 3),
        "net_drift_plus_jump_pvalue": round(drift_balance_p, 4),
        "is_memoryless": bool(ks_pval > 0.01 and p_hazard > 0.01),
    }


def run_randomness_audit(
    df_candles: pd.DataFrame,
    df_ticks: pd.DataFrame,
    symbol: str,
) -> RandomnessAuditResult:
    """Execute the full statistical randomness audit on a symbol's candles and ticks."""
    closes = df_candles["close"].to_numpy(dtype=float)
    log_prices = np.log(closes)
    log_rets = np.diff(log_prices)

    # Lag-1 and Lag-5 autocorrelation
    ac1 = float(np.corrcoef(log_rets[:-1], log_rets[1:])[0, 1]) if len(log_rets) > 2 else 0.0
    ac5 = float(np.corrcoef(log_rets[:-5], log_rets[5:])[0, 1]) if len(log_rets) > 6 else 0.0

    q10, p10 = ljung_box_test(log_rets, max_lag=10)
    _, abs_p10 = ljung_box_test(np.abs(log_rets), max_lag=10)

    vrs = {}
    z_stats = []
    p_vals = []
    for q in (2, 4, 8, 16):
        vr, z_s, p_v = lo_mackinlay_variance_ratio(log_prices, q=q)
        vrs[q] = vr
        z_stats.append(abs(z_s))
        p_vals.append(p_v)

    runs_z, runs_p = wald_wolfowitz_runs_test(log_rets)
    hurst = estimate_hurst_exponent(log_prices)

    spike_audit = None
    if "CRASH" in symbol.upper() or "BOOM" in symbol.upper():
        spike_audit = audit_crash_boom_spikes(df_ticks["quote"].to_numpy(dtype=float), symbol=symbol)

    # Multiple-testing adjusted significance (Bonferroni across 3 primary tests at alpha=0.01 -> 0.0033)
    # Note: for Crash/Boom, M1 candle returns exhibit skew because downward spikes vs upward drift are asymmetric,
    # so the fair-game test is zero net drift + memoryless spike hazard.
    if spike_audit is not None:
        rejects = not spike_audit["is_memoryless"]
    else:
        rejects = bool(p10 < 0.0033 or min(p_vals) < 0.0033 or runs_p < 0.0033)

    if not rejects:
        verdict = (
            "Consistent with a memoryless Martingale / random walk process. "
            "No statistically significant linear or directional predictability detected."
        )
    else:
        verdict = (
            "Statistically significant departure from pure IID random walk detected in raw series; "
            "proceed to out-of-sample AI walk-forward test after spread deduction."
        )

    return RandomnessAuditResult(
        symbol=symbol,
        sample_size_bars=len(df_candles),
        sample_size_ticks=len(df_ticks),
        mean_log_return=float(np.mean(log_rets)),
        std_log_return=float(np.std(log_rets, ddof=1)),
        skewness=float(compute_skew(log_rets)),
        kurtosis_excess=float(compute_kurtosis_excess(log_rets)),
        autocorr_lag1=round(ac1, 5),
        autocorr_lag5=round(ac5, 5),
        ljung_box_q10=round(q10, 3),
        ljung_box_p10=round(p10, 4),
        abs_return_ljung_box_p10=round(abs_p10, 4),
        vr_q2=round(vrs[2], 4),
        vr_q4=round(vrs[4], 4),
        vr_q8=round(vrs[8], 4),
        vr_q16=round(vrs[16], 4),
        vr_max_abs_z=round(float(max(z_stats)), 3),
        vr_min_pvalue=round(float(min(p_vals)), 4),
        runs_z_stat=round(runs_z, 3),
        runs_pvalue=round(runs_p, 4),
        hurst_exponent=round(hurst, 4),
        spike_audit=spike_audit,
        rejects_random_walk_at_1pct=rejects,
        verdict_summary=verdict,
    )

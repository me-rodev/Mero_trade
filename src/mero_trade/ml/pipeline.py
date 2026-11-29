"""Leak-free walk-forward ML pipeline adhering strictly to chronological splitting and featurization ordering."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mero_trade.ml.compat import (
    DummyClassifier,
    HistGradientBoostingClassifier,
    KMeans,
    LogisticRegression,
    MLPClassifier,
    SimpleImputer,
    StandardScaler,
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    silhouette_score,
)


FEATURE_COLUMNS: List[str] = [
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "vol_5",
    "vol_20",
    "vol_ratio_5_20",
    "rsi_14",
    "bb_pct_b_20",
    "bb_width_20",
    "atr_norm_14",
    "z_ma_20",
    "z_ma_50",
    "bar_body_ratio",
    "streak_signed",
    "adx_14",
    "vol_tick_z",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "dist_swing_high_20",
    "dist_swing_low_20",
    "hour_sin",
    "hour_cos",
    "ema_slope_50",
]


@dataclass
class ModelEvaluationMetrics:
    """Comprehensive classification metrics on Train, Validation, and Test splits."""

    model_name: str
    train_accuracy: float
    train_roc_auc: float
    val_accuracy: float
    val_roc_auc: float
    val_f1: float
    test_accuracy: float
    test_balanced_accuracy: float
    test_roc_auc: float
    test_f1: float
    test_brier_loss: float
    test_auc_ci95_low: float
    test_auc_ci95_high: float
    test_acc_ci95_low: float
    test_acc_ci95_high: float
    confusion_matrix_test: List[List[int]]
    regime_slice_accuracy: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder/EMA Relative Strength Index without lookahead."""
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Compute causal Wilder Average Directional Index scaled to [0.0, 1.0]."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean() / atr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    return (adx.fillna(20.0) / 100.0).clip(0.0, 1.0)


def compute_feature_frame(df_candles: pd.DataFrame) -> pd.DataFrame:
    """Compute all 26 causal technical & microstructure features plus atr_14/EMAs without dropping tail rows."""
    df = df_candles.copy().sort_values("epoch").drop_duplicates(subset=["epoch"]).reset_index(drop=True)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_p = df["open"].astype(float)

    log_ret = np.log(close / close.shift(1))
    df["ret_1"] = log_ret
    df["ret_2"] = np.log(close / close.shift(2))
    df["ret_3"] = np.log(close / close.shift(3))
    df["ret_5"] = np.log(close / close.shift(5))
    df["ret_10"] = np.log(close / close.shift(10))
    df["ret_20"] = np.log(close / close.shift(20))

    df["vol_5"] = log_ret.rolling(5).std()
    df["vol_20"] = log_ret.rolling(20).std()
    df["vol_ratio_5_20"] = df["vol_5"] / df["vol_20"].replace(0.0, np.nan)

    df["rsi_14"] = (compute_rsi(close, 14) - 50.0) / 50.0

    ma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std().replace(0.0, np.nan)
    df["bb_pct_b_20"] = (close - (ma_20 - 2.0 * std_20)) / (4.0 * std_20)
    df["bb_width_20"] = (4.0 * std_20) / ma_20

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14).mean()
    df["atr_14"] = atr_14
    df["atr_norm_14"] = atr_14 / close

    ma_50 = close.rolling(50).mean()
    std_50 = close.rolling(50).std().replace(0.0, np.nan)
    df["z_ma_20"] = (close - ma_20) / std_20
    df["z_ma_50"] = (close - ma_50) / std_50

    bar_range = (high - low).replace(0.0, np.nan)
    df["bar_body_ratio"] = ((close - open_p) / bar_range).fillna(0.0)

    signs = np.sign(log_ret.fillna(0.0).to_numpy())
    streaks = np.zeros(len(signs), dtype=float)
    cur = 0.0
    for i, s in enumerate(signs):
        if s == 0:
            cur = 0.0
        elif (cur >= 0 and s > 0) or (cur <= 0 and s < 0):
            cur += s
        else:
            cur = s
        streaks[i] = cur
    df["streak_signed"] = streaks

    # v3.0 features: ADX trend strength, tick volume surge, wick ratios, structure distance, session cycles, EMA slope
    df["adx_14"] = compute_adx(high, low, close, window=14)
    if "tick_volume" in df.columns:
        tv = np.log1p(df["tick_volume"].astype(float).clip(lower=0.0))
        tv_std = tv.rolling(20).std().replace(0.0, np.nan)
        df["vol_tick_z"] = ((tv - tv.rolling(20).mean()) / tv_std).clip(-5.0, 5.0).fillna(0.0)
    else:
        df["vol_tick_z"] = 0.0

    upper_wick = (high - np.maximum(open_p, close)).clip(lower=0.0)
    lower_wick = (np.minimum(open_p, close) - low).clip(lower=0.0)
    df["upper_wick_ratio"] = (upper_wick / bar_range).clip(0.0, 1.0).fillna(0.0)
    df["lower_wick_ratio"] = (lower_wick / bar_range).clip(0.0, 1.0).fillna(0.0)

    atr_safe = atr_14.where(atr_14 > 0.0, np.nan)
    df["dist_swing_high_20"] = ((close - high.rolling(20).max()) / atr_safe).clip(-10.0, 10.0).fillna(0.0)
    df["dist_swing_low_20"] = ((close - low.rolling(20).min()) / atr_safe).clip(-10.0, 10.0).fillna(0.0)

    if "epoch" in df.columns:
        hours = (df["epoch"].astype(float) // 3600.0) % 24.0
        angles = 2.0 * np.pi * (hours / 24.0)
        df["hour_sin"] = np.sin(angles)
        df["hour_cos"] = np.cos(angles)
    else:
        df["hour_sin"] = 0.0
        df["hour_cos"] = 0.0

    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    df["ema_20"] = ema_20
    df["ema_50"] = ema_50
    df["ema_slope_50"] = ((ema_50 - ema_50.shift(5)) / atr_safe).clip(-10.0, 10.0).fillna(0.0)
    return df


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
    max_hold_bars: int = 12,
    spread_points: float = 0.0,
) -> pd.DataFrame:
    """Compute spread-aware Triple-Barrier win/R labels for Long (+1) and Short (-1) setups."""
    out = df.copy()
    n = len(out)
    high_arr = out["high"].to_numpy(dtype=float)
    low_arr = out["low"].to_numpy(dtype=float)
    close_arr = out["close"].to_numpy(dtype=float)
    if "atr_14" in out.columns:
        atr_arr = out["atr_14"].to_numpy(dtype=float)
    else:
        atr_arr = np.maximum(high_arr - low_arr, np.abs(close_arr) * 1e-4)

    tb_long_win = np.zeros(n, dtype=int)
    tb_short_win = np.zeros(n, dtype=int)
    tb_long_r = np.zeros(n, dtype=float)
    tb_short_r = np.zeros(n, dtype=float)
    rr_target = tp_atr_mult / max(sl_atr_mult, 1e-6)

    for i in range(n - 1):
        entry = close_arr[i]
        raw_atr = atr_arr[i]
        if not np.isfinite(raw_atr) or raw_atr <= 0.0:
            raw_atr = max(abs(entry) * 0.002, spread_points * 4.0, 1e-6)
        sl_dist = max(sl_atr_mult * raw_atr, spread_points * 5.0, 1e-6)
        tp_dist = sl_dist * rr_target
        end_idx = min(n - 1, i + max_hold_bars)

        # Long barrier path
        l_sl = entry - sl_dist
        l_tp = entry + tp_dist + spread_points
        l_res = None
        for j in range(i + 1, end_idx + 1):
            if low_arr[j] <= l_sl:
                l_res = -1.0
                break
            if high_arr[j] >= l_tp:
                l_res = rr_target
                break
        if l_res is None:
            l_res = (close_arr[end_idx] - entry - spread_points) / sl_dist
        tb_long_r[i] = round(float(l_res), 4)
        tb_long_win[i] = 1 if l_res > 0.0 else 0

        # Short barrier path
        s_sl = entry + sl_dist
        s_tp = entry - tp_dist - spread_points
        s_res = None
        for j in range(i + 1, end_idx + 1):
            if high_arr[j] >= s_sl:
                s_res = -1.0
                break
            if low_arr[j] <= s_tp:
                s_res = rr_target
                break
        if s_res is None:
            s_res = (entry - close_arr[end_idx] - spread_points) / sl_dist
        tb_short_r[i] = round(float(s_res), 4)
        tb_short_win[i] = 1 if s_res > 0.0 else 0

    out["tb_long_win"] = tb_long_win
    out["tb_short_win"] = tb_short_win
    out["tb_long_r"] = tb_long_r
    out["tb_short_r"] = tb_short_r
    return out


def build_feature_table(
    df_candles: pd.DataFrame,
    horizon_bars: int = 5,
    spread_points: float = 0.0,
    max_barrier_bars: int = 12,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Construct causal technical & microstructure features, forward return targets, and triple-barrier labels."""
    df = compute_feature_frame(df_candles)
    df = compute_triple_barrier_labels(
        df,
        sl_atr_mult=1.5,
        tp_atr_mult=3.0,
        max_hold_bars=max_barrier_bars,
        spread_points=spread_points,
    )
    close = df["close"].astype(float)

    # Forward target: price change over next horizon_bars
    df["fwd_price_change"] = close.shift(-horizon_bars) - close
    df["fwd_log_return"] = np.log(close.shift(-horizon_bars) / close)
    df["target_up"] = (df["fwd_price_change"] > 0).astype(int)

    warmup_nulls = int(df[FEATURE_COLUMNS].isna().any(axis=1).sum())
    valid_df = df.iloc[50 : len(df) - horizon_bars].copy().reset_index(drop=True)

    prep_report = {
        "total_input_bars": len(df_candles),
        "rolling_warmup_rows_dropped": 50,
        "missing_target_tail_rows_dropped": horizon_bars,
        "feature_rows_with_any_nan_pre_trim": warmup_nulls,
        "remaining_feature_nans_post_trim": int(valid_df[FEATURE_COLUMNS].isna().sum().sum()),
        "usable_modeling_rows": len(valid_df),
        "target_class_balance_up_pct": round(float(valid_df["target_up"].mean() * 100.0), 2),
        "triple_barrier_long_win_pct": round(float(valid_df["tb_long_win"].mean() * 100.0), 2),
        "triple_barrier_short_win_pct": round(float(valid_df["tb_short_win"].mean() * 100.0), 2),
    }
    return valid_df, prep_report


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    embargo_bars: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform strict chronological split into Train, Validation, and Test sets with optional label embargo."""
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * (train_frac + val_frac))
    train_df = df.iloc[:n_train].copy()
    if embargo_bars > 0 and n > (3 * embargo_bars + 40):
        va_start = n_train + embargo_bars
        te_start = n_val + embargo_bars
        if (n_val - va_start) >= 15 and (n - te_start >= 10 or te_start >= n):
            val_df = df.iloc[va_start:n_val].copy()
            test_df = df.iloc[te_start:].copy()
            return train_df, val_df, test_df
    val_df = df.iloc[n_train:n_val].copy()
    test_df = df.iloc[n_val:].copy()
    return train_df, val_df, test_df


def fit_regime_clustering_on_train(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    vol_feature_indices: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Select optimal volatility regime clusters via silhouette score on Training data only."""
    X_tr_vol = X_train_scaled[:, vol_feature_indices]
    X_va_vol = X_val_scaled[:, vol_feature_indices]
    X_te_vol = X_test_scaled[:, vol_feature_indices]

    # Subsample train for fast silhouette evaluation
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_tr_vol), size=min(1500, len(X_tr_vol)), replace=False)

    best_k = 2
    best_score = -1.0
    best_km = None
    scores_by_k: Dict[int, float] = {}

    for k in (2, 3, 4):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_tr_vol)
        score = float(silhouette_score(X_tr_vol[sample_idx], labels[sample_idx]))
        scores_by_k[k] = round(score, 4)
        if score > best_score:
            best_score = score
            best_k = k
            best_km = km

    assert best_km is not None
    # Order clusters by mean volatility (0 = Low Vol, 1 = Med Vol, ...)
    cluster_vol_means = [X_tr_vol[best_km.labels_ == c, 0].mean() for c in range(best_k)]
    rank_map = {old_c: new_c for new_c, old_c in enumerate(np.argsort(cluster_vol_means))}

    tr_regimes = np.vectorize(rank_map.get)(best_km.predict(X_tr_vol))
    va_regimes = np.vectorize(rank_map.get)(best_km.predict(X_va_vol))
    te_regimes = np.vectorize(rank_map.get)(best_km.predict(X_te_vol))

    cluster_info = {
        "optimal_k": best_k,
        "silhouette_scores": scores_by_k,
        "best_silhouette": round(best_score, 4),
    }
    return tr_regimes, va_regimes, te_regimes, cluster_info


def bootstrap_classification_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Compute 95% bootstrap confidence intervals for ROC-AUC and Accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: List[float] = []
    accs: List[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        yd = y_pred[idx]
        accs.append(float(accuracy_score(yt, yd)))
        if len(np.unique(yt)) == 2:
            aucs.append(float(roc_auc_score(yt, yp)))

    auc_ci = (
        float(np.percentile(aucs, 2.5)) if aucs else 0.5,
        float(np.percentile(aucs, 97.5)) if aucs else 0.5,
    )
    acc_ci = (
        float(np.percentile(accs, 2.5)),
        float(np.percentile(accs, 97.5)),
    )
    return auc_ci, acc_ci


def run_walk_forward_ml_suite(
    df_candles: pd.DataFrame,
    horizon_bars: int = 5,
) -> Dict[str, Any]:
    """Train and evaluate baseline, linear, gradient-boosted, and neural models with zero leakage."""
    feat_df, prep_report = build_feature_table(df_candles, horizon_bars=horizon_bars)
    train_df, val_df, test_df = chronological_split(feat_df, train_frac=0.60, val_frac=0.20)

    # STRICT FEATURIZATION ORDERING: Fit imputer & scaler ONLY on train_df
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_val_raw = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    X_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)

    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)
    X_test_imp = imputer.transform(X_test_raw)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Fit unsupervised regime clustering strictly on X_train_scaled
    vol_indices = [
        FEATURE_COLUMNS.index("vol_5"),
        FEATURE_COLUMNS.index("vol_20"),
        FEATURE_COLUMNS.index("atr_norm_14"),
    ]
    tr_reg, va_reg, te_reg, cluster_info = fit_regime_clustering_on_train(
        X_train_scaled, X_val_scaled, X_test_scaled, vol_indices
    )

    # Append regime cluster as a feature (scaled)
    X_train = np.column_stack([X_train_scaled, tr_reg])
    X_val = np.column_stack([X_val_scaled, va_reg])
    X_test = np.column_stack([X_test_scaled, te_reg])

    y_train = train_df["target_up"].to_numpy(dtype=int)
    y_val = val_df["target_up"].to_numpy(dtype=int)
    y_test = test_df["target_up"].to_numpy(dtype=int)

    # Select best L2 regularization C for LogisticRegression on Validation set
    best_lr_c = 0.1
    best_lr_val_auc = -1.0
    for c_cand in (0.01, 0.1, 1.0):
        lr_tmp = LogisticRegression(C=c_cand, max_iter=500, random_state=42)
        lr_tmp.fit(X_train, y_train)
        val_auc = float(roc_auc_score(y_val, lr_tmp.predict_proba(X_val)[:, 1]))
        if val_auc > best_lr_val_auc:
            best_lr_val_auc = val_auc
            best_lr_c = c_cand

    models: Dict[str, Any] = {
        "NaiveBaseline": DummyClassifier(strategy="prior", random_state=42),
        "LogisticRegression_L2": LogisticRegression(C=best_lr_c, max_iter=500, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=60,
            l2_regularization=2.0,
            learning_rate=0.03,
            max_iter=150,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
        "MLPSequenceNet": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.5,  # Strong L2 regularization against noise overfitting
            learning_rate_init=0.002,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
    }

    evaluations: Dict[str, ModelEvaluationMetrics] = {}
    test_probabilities: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        tr_prob = model.predict_proba(X_train)[:, 1]
        va_prob = model.predict_proba(X_val)[:, 1]
        te_prob = model.predict_proba(X_test)[:, 1]

        tr_pred = (tr_prob >= 0.5).astype(int)
        va_pred = (va_prob >= 0.5).astype(int)
        te_pred = (te_prob >= 0.5).astype(int)

        auc_ci, acc_ci = bootstrap_classification_ci(y_test, te_prob, te_pred)
        cm = confusion_matrix(y_test, te_pred, labels=[0, 1]).tolist()

        # Slice-based accuracy across volatility regimes on test set
        regime_acc: Dict[str, float] = {}
        for r_id in np.unique(te_reg):
            mask = te_reg == r_id
            if np.sum(mask) > 10:
                regime_acc[f"regime_{int(r_id)}"] = round(float(accuracy_score(y_test[mask], te_pred[mask])), 4)

        evaluations[name] = ModelEvaluationMetrics(
            model_name=name,
            train_accuracy=round(float(accuracy_score(y_train, tr_pred)), 4),
            train_roc_auc=round(float(roc_auc_score(y_train, tr_prob)), 4),
            val_accuracy=round(float(accuracy_score(y_val, va_pred)), 4),
            val_roc_auc=round(float(roc_auc_score(y_val, va_prob)), 4),
            val_f1=round(float(f1_score(y_val, va_pred, zero_division=0)), 4),
            test_accuracy=round(float(accuracy_score(y_test, te_pred)), 4),
            test_balanced_accuracy=round(float(balanced_accuracy_score(y_test, te_pred)), 4),
            test_roc_auc=round(float(roc_auc_score(y_test, te_prob)), 4),
            test_f1=round(float(f1_score(y_test, te_pred, zero_division=0)), 4),
            test_brier_loss=round(float(brier_score_loss(y_test, te_prob)), 4),
            test_auc_ci95_low=round(auc_ci[0], 4),
            test_auc_ci95_high=round(auc_ci[1], 4),
            test_acc_ci95_low=round(acc_ci[0], 4),
            test_acc_ci95_high=round(acc_ci[1], 4),
            confusion_matrix_test=cm,
            regime_slice_accuracy=regime_acc,
        )
        test_probabilities[name] = te_prob

    # Select best ML model based ONLY on Validation ROC-AUC (excluding NaiveBaseline)
    best_model_name = max(
        (m for m in evaluations.values() if m.model_name != "NaiveBaseline"),
        key=lambda x: x.val_roc_auc,
    ).model_name

    test_df_with_preds = test_df.copy()
    test_df_with_preds["regime_cluster"] = te_reg
    for name, probs in test_probabilities.items():
        test_df_with_preds[f"prob_{name}"] = probs

    return {
        "prep_report": prep_report,
        "split_sizes": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "regime_clustering": cluster_info,
        "best_val_selected_model": best_model_name,
        "models": {k: v.to_dict() for k, v in evaluations.items()},
        "test_df": test_df_with_preds,
    }

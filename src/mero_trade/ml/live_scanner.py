"""Automated Multi-Timeframe (H4+H1) Walk-Forward Triple-Barrier AI, Fast Cache & Macro News Scanner."""

import csv
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mero_trade.config import (
    ALL_INSTRUMENTS,
    DEFAULT_LIVE_PORTFOLIO,
    FINANCIAL_SESSION_HOURS_UTC,
    InstrumentSpec,
    JPY_SESSION_HOURS_UTC,
    MT5_BRIDGE_DIR,
    RAW_DATA_DIR,
    RiskConfig,
    US100_SESSION_HOURS_UTC,
)
from mero_trade.data.deriv_client import validate_and_clean_candles
from mero_trade.data.mt5_client import generate_higher_timeframe_data, get_mt5_common_files_dir
from mero_trade.data.news_client import MacroNewsEngine, _format_minutes_eta
from mero_trade.execution.risk import TradeSignal
from mero_trade.ml.compat import (
    DummyClassifier,
    HistGradientBoostingClassifier,
    KMeans,
    LogisticRegression,
    MLPClassifier,
    PlattCalibrator,
    SimpleImputer,
    StandardScaler,
    roc_auc_score,
    silhouette_score,
)
from mero_trade.ml.pipeline import (
    FEATURE_COLUMNS,
    build_feature_table,
    chronological_split,
    compute_feature_frame,
)

# Backwards compatibility alias for direct imports
compute_causal_features_live = compute_feature_frame

PREFERRED_STRATEGY_BY_SYMBOL: Dict[str, Tuple[str, str]] = {
    # Macro financial markets (S2_Trend_Pullback disabled after 0W/5L live audit)
    "EURUSD": ("S1_Trend_Breakout", ""),
    "XAUUSD": ("S1_Trend_Breakout", ""),
    "US100": ("S1_Trend_Breakout", ""),
    "USDJPY": ("S1_Trend_Breakout", ""),
    "GBPUSD": ("S1_Trend_Breakout", ""),
    "EURJPY": ("S1_Trend_Breakout", ""),
    "GBPJPY": ("S1_Trend_Breakout", ""),
    # Volatility indices (2s and 1s ticks)
    "R_10": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "1HZ10V": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "R_25": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "1HZ25V": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "R_50": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "1HZ50V": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "R_75": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "1HZ75V": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "R_100": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "1HZ100V": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    # Boom & Crash series
    "BOOM300N": ("S5_Streak_Spike_Catcher", ""),
    "BOOM500": ("S5_Streak_Spike_Catcher", ""),
    "BOOM1000": ("S5_Streak_Spike_Catcher", ""),
    "CRASH300N": ("S4_Mean_Reversion_BB_RSI", "S1_Trend_Breakout"),
    "CRASH500": ("S4_Mean_Reversion_BB_RSI", "S1_Trend_Breakout"),
    "CRASH1000": ("S4_Mean_Reversion_BB_RSI", "S1_Trend_Breakout"),
    # Step index
    "stpRNG": ("S4_Mean_Reversion_BB_RSI", "S5_Streak_Spike_Catcher"),
    # Jump indices
    "JD10": ("S1_Trend_Breakout", ""),
    "JD25": ("S1_Trend_Breakout", ""),
    "JD50": ("S1_Trend_Breakout", ""),
    "JD75": ("S1_Trend_Breakout", ""),
    "JD100": ("S1_Trend_Breakout", ""),
}


def symbol_price_decimals(symbol: str) -> int:
    """Return appropriate display/rounding decimal places per Deriv instrument."""
    if symbol in ("EURUSD", "GBPUSD"):
        return 5
    if symbol == "R_50":
        return 4
    if symbol in ("USDJPY", "EURJPY", "GBPJPY", "R_10", "R_25") or symbol.startswith("BOOM") or symbol.startswith("CRASH"):
        return 3
    if symbol == "stpRNG":
        return 1
    return 2


@dataclass
class LiveSignalCandidate:
    """Output of scanning a single symbol across H4 context, closed H1 bar, and macro news."""

    symbol: str
    timeframe: str
    bar_epoch: int
    direction: int  # +1 BUY, -1 SELL, 0 NEUTRAL
    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    confidence: float
    ai_prob_up: float
    strategy_id: str
    regime_label: str
    rule_votes: Dict[str, int] = field(default_factory=dict)
    data_source: str = "deriv_mt5_ea_bridge_live"
    notes: str = ""
    h4_trend: int = 0
    h4_label: str = "H4_RANGE"
    adx_14: float = 0.0
    tp_hit_prob: float = 0.0
    expected_r: float = 0.0
    ai_gate_passed: bool = False
    conviction_tier: str = "NONE"
    news_context: str = ""
    macro_sentiment: float = 0.0


def _evaluate_rule_votes(row: pd.Series) -> Dict[str, int]:
    """Evaluate S1, S2, S4, and S5 strategy rules with ADX trend/chop filtering."""
    z20 = float(row.get("z_ma_20", 0.0) or 0.0)
    z50 = float(row.get("z_ma_50", 0.0) or 0.0)
    rsi = float(row.get("rsi_14", 0.0) or 0.0)
    bb_b = float(row.get("bb_pct_b_20", 0.5) or 0.5)
    streak = float(row.get("streak_signed", 0.0) or 0.0)
    adx = float(row.get("adx_14", 0.22) or 0.22)

    s1 = (1 if (z20 > 1.0 and z50 > 0.0) else (-1 if (z20 < -1.0 and z50 < 0.0) else 0)) if adx >= 0.20 else 0
    s2 = (1 if (z50 > 0.4 and rsi < 0.0) else (-1 if (z50 < -0.4 and rsi > 0.0) else 0)) if adx >= 0.20 else 0
    s4 = (1 if (bb_b < 0.05 and rsi < -0.35) else (-1 if (bb_b > 0.95 and rsi > 0.35) else 0)) if adx <= 0.32 else 0
    s5 = 1 if (streak <= -4.0) else (-1 if (streak >= 4.0) else 0)
    return {
        "S1_Trend_Breakout": s1,
        "S2_Trend_Pullback": s2,
        "S4_Mean_Reversion_BB_RSI": s4,
        "S5_Streak_Spike_Catcher": s5,
    }


def _fit_calibrated_direction_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, Any]:
    """Train a 3-model regularized ensemble on triple-barrier labels and Platt-calibrate on validation."""
    if len(np.unique(y_train)) < 2:
        dummy = DummyClassifier(strategy="prior", random_state=42).fit(X_train, y_train)
        return {
            "models": [dummy],
            "calibrator": PlattCalibrator().fit(np.full(len(y_val), float(np.mean(y_train))), y_val),
            "val_auc": 0.50,
        }

    candidates = [
        LogisticRegression(C=0.1, max_iter=300, random_state=42),
        HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=max(10, min(60, len(X_train) // 12)),
            l2_regularization=2.5,
            learning_rate=0.04,
            max_iter=80,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.6,
            learning_rate_init=0.002,
            max_iter=100,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=42,
        ),
    ]

    trained_models: List[Any] = []
    val_preds: List[np.ndarray] = []
    for mdl in candidates:
        mdl.fit(X_train, y_train)
        trained_models.append(mdl)
        val_preds.append(mdl.predict_proba(X_val)[:, 1])

    val_ens_prob = np.mean(np.column_stack(val_preds), axis=1)
    calibrator = PlattCalibrator(reg_lambda=1.5).fit(val_ens_prob, y_val)
    val_cal_prob = calibrator.transform(val_ens_prob)
    val_auc = float(roc_auc_score(y_val, val_cal_prob)) if len(np.unique(y_val)) == 2 else 0.50
    return {
        "models": trained_models,
        "calibrator": calibrator,
        "val_auc": round(val_auc, 4),
    }


def _predict_calibrated_ensemble(head: Dict[str, Any], X: np.ndarray) -> float:
    probs = [float(m.predict_proba(X)[0, 1]) for m in head["models"]]
    raw_mean = np.array([float(np.mean(probs))], dtype=float)
    cal = float(head["calibrator"].transform(raw_mean)[0])
    return float(np.clip(cal, 0.01, 0.99))


class LiveH1Scanner:
    """Multi-timeframe (H4+H1) walk-forward Triple-Barrier AI, rule, and macro-news scanner."""

    def __init__(
        self,
        bridge_dir: Optional[Path] = None,
        horizon_bars: int = 4,
        retrain_every_bars: int = 24,
        risk_config: Optional[RiskConfig] = None,
        news_engine: Optional[MacroNewsEngine] = None,
    ) -> None:
        self.bridge_dir = bridge_dir
        self.horizon_bars = horizon_bars
        self.retrain_every_bars = retrain_every_bars
        self.risk_config = risk_config or RiskConfig()
        self.news_engine = news_engine or MacroNewsEngine(
            bridge_dir=self.bridge_dir,
            blackout_before_min=self.risk_config.news_blackout_minutes_before,
            blackout_after_min=self.risk_config.news_blackout_minutes_after,
            allow_network=False,
        )
        self._model_cache: Dict[str, Dict[str, Any]] = {}
        self._analysis_cache: Dict[Tuple[str, bool, bool], Dict[str, Any]] = {}
        self._live_spreads_cache: Dict[str, Tuple[int, Dict[str, float]]] = {}
        self.last_emitted_bar_epoch: Dict[str, int] = {}

    def _get_live_spread(self, symbol: str, source_dir: Optional[Path]) -> Optional[float]:
        """Read cached live MT5 spread_points from symbol_specs.csv if present in source_dir."""
        if source_dir is None:
            return None
        specs_file = source_dir / "symbol_specs.csv"
        try:
            if not specs_file.exists():
                return None
            mtime_ns = int(specs_file.stat().st_mtime_ns)
            cache_key = str(specs_file)
            cached = self._live_spreads_cache.get(cache_key)
            if cached is not None and cached[0] == mtime_ns:
                return cached[1].get(symbol)
            spreads: Dict[str, float] = {}
            with open(specs_file, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    canon = str(row.get("canonical_symbol", "")).strip()
                    if not canon:
                        continue
                    try:
                        val = float(row.get("spread_points", 0.0) or 0.0)
                    except ValueError:
                        continue
                    if val > 0.0:
                        spreads[canon] = val
            self._live_spreads_cache[cache_key] = (mtime_ns, spreads)
            return spreads.get(symbol)
        except OSError:
            return None

    def _candidate_dirs(self) -> List[Tuple[Path, str]]:
        dirs: List[Tuple[Path, str]] = []
        if self.bridge_dir is not None:
            dirs.append((self.bridge_dir, "deriv_mt5_ea_bridge_live"))
        common = get_mt5_common_files_dir()
        if common is not None:
            dirs.append((common / "mero_trade", "deriv_mt5_ea_bridge_live"))
        dirs.append((MT5_BRIDGE_DIR, "deriv_mt5_ea_bridge_live"))
        dirs.append((RAW_DATA_DIR, "cached_h1_candles"))
        return dirs

    def _find_live_csv_with_sig(self, symbol: str, timeframe: str = "H1") -> Tuple[Optional[Path], Optional[Tuple[str, int, int]]]:
        """Locate the first readable candle CSV and return its stat signature for warm caching."""
        for d, _ in self._candidate_dirs():
            p = d / f"{symbol}_{timeframe}_candles.csv"
            try:
                if p.exists():
                    st = p.stat()
                    if st.st_size >= 256:
                        return p, (str(p), int(st.st_mtime_ns), int(st.st_size))
            except OSError:
                continue
        return None, None

    def _peek_latest_closed_epoch(self, symbol: str) -> Optional[int]:
        """Fast tail-byte peek at the latest closed H1 bar epoch without parsing thousands of CSV rows."""
        p, _ = self._find_live_csv_with_sig(symbol, "H1")
        if p is None:
            return None
        try:
            size = p.stat().st_size
            read_len = min(size, 512)
            with open(p, "rb") as f:
                if size > read_len:
                    f.seek(-read_len, os.SEEK_END)
                tail = f.read().decode("utf-8", errors="ignore")
            data_lines = [
                ln.strip()
                for ln in tail.splitlines()
                if ln.strip() and not ln.lower().startswith("epoch") and "," in ln
            ]
            if not data_lines:
                return None
            last_ep = int(float(data_lines[-1].split(",", 1)[0]))
            if (time.time() - last_ep) < 3600.0 and len(data_lines) >= 2:
                return int(float(data_lines[-2].split(",", 1)[0]))
            return last_ep
        except (OSError, ValueError):
            return None

    def _load_symbol_candles(self, symbol: str) -> Tuple[pd.DataFrame, str, Optional[Tuple[str, int, int]], Optional[Path]]:
        spec = ALL_INSTRUMENTS[symbol]
        for d, default_src in self._candidate_dirs():
            try:
                p = d / f"{symbol}_H1_candles.csv"
                if p.exists():
                    st = p.stat()
                    df = pd.read_csv(p)
                    if {"epoch", "open", "high", "low", "close"}.issubset(df.columns) and len(df) >= 80:
                        src = str(df["source"].iloc[0]) if "source" in df.columns else default_src
                        df["symbol"] = symbol
                        df["source"] = src
                        df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
                        cleaned, _ = validate_and_clean_candles(df)
                        if len(cleaned) >= 80:
                            sig = (str(p), int(st.st_mtime_ns), int(st.st_size))
                            return cleaned, src, sig, d
            except (PermissionError, OSError, ValueError):
                continue

        df_gen, _ = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=800, seed=42)
        cleaned, _ = validate_and_clean_candles(df_gen)
        return cleaned, str(cleaned["source"].iloc[0]), None, None

    def _load_h4_candles(self, symbol: str, df_h1: pd.DataFrame, source_dir: Optional[Path] = None) -> pd.DataFrame:
        """Load MT5-exported H4 candles from the same H1 source dir if aligned, else resample from H1."""
        if source_dir is not None:
            try:
                p = source_dir / f"{symbol}_H4_candles.csv"
                if p.exists():
                    df = pd.read_csv(p)
                    if {"epoch", "open", "high", "low", "close"}.issubset(df.columns) and len(df) >= 60:
                        df["symbol"] = symbol
                        df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
                        cleaned, _ = validate_and_clean_candles(df)
                        if len(cleaned) >= 60 and abs(int(cleaned["epoch"].iloc[-1]) - int(df_h1["epoch"].iloc[-1])) <= 86400:
                            return cleaned
            except (PermissionError, OSError, ValueError):
                pass

        df_tmp = df_h1.copy().sort_values("epoch")
        df_tmp["h4_epoch"] = (df_tmp["epoch"].astype(int) // 14400) * 14400
        agg: Dict[str, Any] = {"open": "first", "high": "max", "low": "min", "close": "last"}
        if "tick_volume" in df_tmp.columns:
            agg["tick_volume"] = "sum"
        res = df_tmp.groupby("h4_epoch", as_index=False).agg(agg).rename(columns={"h4_epoch": "epoch"})
        return res.sort_values("epoch").reset_index(drop=True)

    @staticmethod
    def _compute_h4_context(df_h4: pd.DataFrame) -> Tuple[int, str]:
        """Compute non-repainting higher-timeframe (H4) directional bias on the latest closed H4 bar."""
        if len(df_h4) < 55:
            return 0, "H4_RANGE"
        df_tail = df_h4.iloc[-240:].copy() if len(df_h4) > 240 else df_h4
        feat_h4 = compute_feature_frame(df_tail)
        last_epoch = int(feat_h4["epoch"].iloc[-1])
        is_forming = (time.time() - last_epoch) < 14400.0
        idx = len(feat_h4) - 2 if (is_forming and len(feat_h4) >= 56) else (len(feat_h4) - 1)
        row = feat_h4.iloc[idx]

        ema20 = float(row.get("ema_20", 0.0) or 0.0)
        ema50 = float(row.get("ema_50", 0.0) or 0.0)
        z50 = float(row.get("z_ma_50", 0.0) or 0.0)
        slope50 = float(row.get("ema_slope_50", 0.0) or 0.0)

        if (ema20 > ema50 and z50 > 0.15) or (slope50 > 0.15 and z50 > 0.0):
            return 1, "H4_BULL"
        if (ema20 < ema50 and z50 < -0.15) or (slope50 < -0.15 and z50 < 0.0):
            return -1, "H4_BEAR"
        return 0, "H4_RANGE"

    def _get_or_train_bundle(self, symbol: str, hist_df: pd.DataFrame, spec: InstrumentSpec) -> Dict[str, Any]:
        """Train and cache leak-free triple-barrier Long & Short ensembles with staggered retrain intervals."""
        work_df = hist_df.iloc[-1800:].copy() if len(hist_df) > 1800 else hist_df
        latest_hist_epoch = int(work_df["epoch"].iloc[-1])
        raw_rows = len(work_df)
        staggered_interval = self.retrain_every_bars + (sum(ord(c) for c in symbol) % 8)

        cached = self._model_cache.get(symbol)
        if cached is not None:
            bars_elapsed_time = abs(latest_hist_epoch - int(cached.get("trained_epoch", 0))) // 3600
            rows_delta = abs(raw_rows - int(cached.get("raw_rows", 0)))
            if bars_elapsed_time < staggered_interval and rows_delta < staggered_interval:
                return cached

        feat_df, _ = build_feature_table(
            work_df,
            horizon_bars=self.horizon_bars,
            spread_points=spec.typical_spread_points,
            max_barrier_bars=12,
        )
        n_rows = len(feat_df)

        train_df, val_df, _ = chronological_split(feat_df, train_frac=0.75, val_frac=0.25, embargo_bars=12)
        if len(val_df) < 15 or len(train_df) < 40:
            cut = max(30, int(len(feat_df) * 0.75))
            train_df = feat_df.iloc[:cut].copy()
            val_df = feat_df.iloc[cut:].copy()

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_tr_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_va_raw = val_df[FEATURE_COLUMNS].to_numpy(dtype=float)
        X_tr_s = scaler.fit_transform(imputer.fit_transform(X_tr_raw))
        X_va_s = scaler.transform(imputer.transform(X_va_raw))

        vol_indices = [
            FEATURE_COLUMNS.index("vol_5"),
            FEATURE_COLUMNS.index("vol_20"),
            FEATURE_COLUMNS.index("atr_norm_14"),
        ]
        X_tr_vol = X_tr_s[:, vol_indices]
        X_va_vol = X_va_s[:, vol_indices]

        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(X_tr_vol), size=min(800, len(X_tr_vol)), replace=False)

        best_k = 2
        best_sil = -1.0
        best_km = None
        max_k = min(4, max(2, len(X_tr_vol) // 20))
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, n_init=5, random_state=42)
            labels = km.fit_predict(X_tr_vol)
            if len(np.unique(labels[sample_idx])) < 2:
                continue
            score = float(silhouette_score(X_tr_vol[sample_idx], labels[sample_idx]))
            if score > best_sil:
                best_sil = score
                best_k = k
                best_km = km

        if best_km is None:
            best_km = KMeans(n_clusters=2, n_init=5, random_state=42).fit(X_tr_vol)
            best_k = 2

        cluster_vol_means = [
            float(X_tr_vol[best_km.labels_ == c, 0].mean()) if np.any(best_km.labels_ == c) else 0.0
            for c in range(best_k)
        ]
        rank_map = {int(old_c): int(new_c) for new_c, old_c in enumerate(np.argsort(cluster_vol_means))}

        tr_reg = np.vectorize(rank_map.get)(best_km.predict(X_tr_vol))
        va_reg = np.vectorize(rank_map.get)(best_km.predict(X_va_vol))

        X_train = np.column_stack([X_tr_s, tr_reg])
        X_val = np.column_stack([X_va_s, va_reg])

        long_head = _fit_calibrated_direction_ensemble(
            X_train,
            train_df["tb_long_win"].to_numpy(dtype=int),
            X_val,
            val_df["tb_long_win"].to_numpy(dtype=int),
        )
        short_head = _fit_calibrated_direction_ensemble(
            X_train,
            train_df["tb_short_win"].to_numpy(dtype=int),
            X_val,
            val_df["tb_short_win"].to_numpy(dtype=int),
        )

        best_auc = max(float(long_head["val_auc"]), float(short_head["val_auc"]))
        bundle = {
            "imputer": imputer,
            "scaler": scaler,
            "km": best_km,
            "rank_map": rank_map,
            "vol_indices": vol_indices,
            "long_head": long_head,
            "short_head": short_head,
            "val_auc": round(best_auc, 4),
            "val_auc_long": long_head["val_auc"],
            "val_auc_short": short_head["val_auc"],
            "ai_gate_passed": bool(best_auc >= 0.54),
            "n_rows": n_rows,
            "raw_rows": raw_rows,
            "trained_epoch": latest_hist_epoch,
        }
        self._model_cache[symbol] = bundle
        return bundle

    def _apply_news_overlay(self, base_cand: LiveSignalCandidate, force_directional: bool) -> LiveSignalCandidate:
        """Apply live economic calendar blackout and RSS headline sentiment veto dynamically on financial markets."""
        cand = replace(base_cand, rule_votes=dict(base_cand.rule_votes))
        spec = ALL_INSTRUMENTS[cand.symbol]
        if spec.category.startswith("synthetic_"):
            cand.news_context = ""
            cand.macro_sentiment = 0.0
            return cand

        assessment = self.news_engine.evaluate_symbol_news(cand.symbol)
        parts = [f"Sent: {assessment.sentiment_label} ({assessment.asset_sentiment:+.2f})"]
        if assessment.next_event is not None and assessment.minutes_to_next_event is not None:
            parts.append(
                f"Next: {assessment.next_event.currency} {assessment.next_event.impact} in "
                f"{_format_minutes_eta(assessment.minutes_to_next_event)}"
            )
        else:
            parts.append("No imminent HIGH release")

        cand.macro_sentiment = assessment.asset_sentiment
        cand.news_context = " | ".join(parts)

        if self.risk_config.enable_news_filter and assessment.in_blackout and not force_directional:
            cand.direction = 0
            cand.strategy_id = "NEWS_BLACKOUT_GUARD"
            cand.conviction_tier = "NONE"
            cand.notes = f"{cand.notes} | {assessment.blackout_reason}"
        elif cand.direction != 0 and self.risk_config.enable_news_sentiment_veto and not force_directional:
            if (assessment.asset_sentiment * cand.direction) <= -self.risk_config.news_sentiment_veto_threshold:
                cand.direction = 0
                cand.strategy_id = "MACRO_NEWS_VETO"
                cand.conviction_tier = "NONE"
                top_hl = f" ({assessment.top_headlines[0]})" if assessment.top_headlines else ""
                cand.notes = (
                    f"{cand.notes} | Macro veto: {assessment.sentiment_label} ({assessment.asset_sentiment:+.2f}){top_hl}"
                )
        return cand

    def analyze_symbol(
        self,
        symbol: str,
        force_directional: bool = False,
        enable_session_filter: Optional[bool] = None,
    ) -> LiveSignalCandidate:
        """Analyze closed H4+H1 bars for symbol using calibrated triple-barrier ensembles, rules, and news."""
        use_session = self.risk_config.enable_session_filter if enable_session_filter is None else enable_session_filter
        cache_key = (symbol, bool(force_directional), bool(use_session))

        _, live_sig = self._find_live_csv_with_sig(symbol, "H1")
        cached_entry = self._analysis_cache.get(cache_key)
        if live_sig is not None and cached_entry is not None and cached_entry.get("sig") == live_sig:
            return self._apply_news_overlay(cached_entry["candidate"], force_directional=force_directional)

        spec = ALL_INSTRUMENTS[symbol]
        df_raw, data_source, disk_sig, source_dir = self._load_symbol_candles(symbol)
        df_h4 = self._load_h4_candles(symbol, df_raw, source_dir=source_dir)
        h4_trend, h4_label = self._compute_h4_context(df_h4)

        tail_for_feat = df_raw.iloc[-300:].copy() if len(df_raw) > 300 else df_raw
        df_feat = compute_feature_frame(tail_for_feat)
        last_epoch = int(df_feat["epoch"].iloc[-1])
        is_forming = (time.time() - last_epoch) < 3600.0
        offset_from_end = 2 if (is_forming and len(df_feat) >= 60) else 1
        closed_feat_pos = len(df_feat) - offset_from_end
        closed_raw_pos = len(df_raw) - offset_from_end
        bar_epoch = int(df_feat["epoch"].iloc[closed_feat_pos])
        live_entry = float(df_feat["close"].iloc[-1])

        hist_df = df_raw.iloc[:closed_raw_pos].copy()
        bundle = self._get_or_train_bundle(symbol, hist_df, spec)

        row_closed = df_feat.iloc[closed_feat_pos]
        x_raw = df_feat.iloc[[closed_feat_pos]][FEATURE_COLUMNS].to_numpy(dtype=float)
        x_s = bundle["scaler"].transform(bundle["imputer"].transform(x_raw))
        reg_raw = int(bundle["km"].predict(x_s[:, bundle["vol_indices"]])[0])
        reg_id = int(bundle["rank_map"].get(reg_raw, reg_raw))
        x_in = np.column_stack([x_s, [reg_id]])

        p_long_tp = _predict_calibrated_ensemble(bundle["long_head"], x_in)
        p_short_tp = _predict_calibrated_ensemble(bundle["short_head"], x_in)
        ai_prob_up = float(np.clip(p_long_tp / max(p_long_tp + p_short_tp, 1e-6), 0.01, 0.99))
        ev_long = p_long_tp * 2.0 - (1.0 - p_long_tp)
        ev_short = p_short_tp * 2.0 - (1.0 - p_short_tp)

        adx_val = float(row_closed.get("adx_14", 0.22) or 0.22)
        ai_gate_passed = bool(bundle["ai_gate_passed"])
        regime_label = f"regime_{reg_id} ({'Active Vol' if reg_id > 0 else 'Quiet Vol'})"

        rule_votes = _evaluate_rule_votes(row_closed)
        if not self.risk_config.enable_s2_pullback:
            rule_votes["S2_Trend_Pullback"] = 0
        primary_name, secondary_name = PREFERRED_STRATEGY_BY_SYMBOL.get(
            symbol, ("S1_Trend_Breakout", "S4_Mean_Reversion_BB_RSI")
        )
        primary_vote = rule_votes.get(primary_name, 0) if primary_name else 0
        secondary_vote = rule_votes.get(secondary_name, 0) if secondary_name else 0

        ai_vote = 0
        if ai_gate_passed:
            if p_long_tp >= 0.38 and p_long_tp > (p_short_tp + 0.03):
                ai_vote = 1
            elif p_short_tp >= 0.38 and p_short_tp > (p_long_tp + 0.03):
                ai_vote = -1

        direction = 0
        strategy_id = "NEUTRAL_NO_EDGE"
        conviction_tier = "NONE"
        tp_hit_prob = max(p_long_tp, p_short_tp)
        expected_r = max(ev_long, ev_short)
        confidence = round(max(ai_prob_up, 1.0 - ai_prob_up), 4)
        notes = (
            f"H4={h4_label} | ADX={adx_val * 100.0:.1f} | "
            f"TB_AUC={bundle['val_auc']:.3f} ({'PASS' if ai_gate_passed else 'GATED'})"
        )

        bar_hour_utc = (bar_epoch // 3600) % 24
        if symbol == "US100":
            lo_hr, hi_hr = US100_SESSION_HOURS_UTC
        elif symbol in ("USDJPY", "EURJPY", "GBPJPY"):
            lo_hr, hi_hr = JPY_SESSION_HOURS_UTC
        else:
            lo_hr, hi_hr = FINANCIAL_SESSION_HOURS_UTC
        in_session = spec.category.startswith("synthetic_") or (lo_hr <= bar_hour_utc <= hi_hr)

        if use_session and not in_session and not force_directional:
            strategy_id = "OUTSIDE_ACTIVE_SESSION"
            notes = f"{notes} | Hour {bar_hour_utc:02d}:00 UTC outside active {lo_hr:02d}-{hi_hr:02d} session."
        else:
            cand_dir = 0
            cand_rule = ""
            if primary_vote != 0 and h4_trend != -primary_vote:
                cand_dir = primary_vote
                cand_rule = primary_name
            elif secondary_vote != 0 and h4_trend != -secondary_vote:
                cand_dir = secondary_vote
                cand_rule = secondary_name

            if cand_dir != 0:
                own_tp_prob = p_long_tp if cand_dir == 1 else p_short_tp
                opp_tp_prob = p_short_tp if cand_dir == 1 else p_long_tp
                own_ev = ev_long if cand_dir == 1 else ev_short
                tp_hit_prob = own_tp_prob
                expected_r = own_ev

                if ai_gate_passed and opp_tp_prob >= 0.44 and ai_vote == -cand_dir:
                    direction = 0
                    strategy_id = "AI_CONFLUENCE_VETO"
                    conviction_tier = "NONE"
                elif ai_gate_passed and (ai_vote == cand_dir or own_tp_prob >= 0.38):
                    direction = cand_dir
                    strategy_id = f"{cand_rule}_AI_H1"
                    conviction_tier = "A_PLUS"
                    confidence = round(min(0.75, max(0.58, 0.52 + max(own_ev, 0.0) * 0.25)), 4)
                elif symbol in self.risk_config.ai_only_symbols:
                    direction = 0
                    strategy_id = "AI_CONFIRMATION_REQUIRED"
                    conviction_tier = "NONE"
                    notes = f"{notes} | Blocked raw {cand_rule}_H1 ({symbol} requires AI confirmation)."
                else:
                    direction = cand_dir
                    strategy_id = f"{cand_rule}_H1"
                    conviction_tier = "STANDARD"
                    confidence = 0.55
            elif (
                not spec.category.startswith("synthetic_")
                and ai_gate_passed
                and ai_vote != 0
                and h4_trend == ai_vote
                and adx_val >= 0.20
            ):
                own_tp_prob = p_long_tp if ai_vote == 1 else p_short_tp
                own_ev = ev_long if ai_vote == 1 else ev_short
                if own_tp_prob >= 0.42:
                    direction = ai_vote
                    strategy_id = "AI_TripleBarrier_H1"
                    conviction_tier = "STANDARD"
                    tp_hit_prob = own_tp_prob
                    expected_r = own_ev
                    confidence = round(min(0.70, max(0.55, 0.50 + max(own_ev, 0.0) * 0.20)), 4)

        if direction == 0 and force_directional:
            if primary_vote != 0:
                direction = primary_vote
            elif secondary_vote != 0:
                direction = secondary_vote
            elif h4_trend != 0:
                direction = h4_trend
            else:
                direction = 1 if p_long_tp >= p_short_tp else -1
            strategy_id = "MANUAL_LEAN_TripleBarrier_H1"
            conviction_tier = "STANDARD"
            own_tp_prob = p_long_tp if direction == 1 else p_short_tp
            tp_hit_prob = own_tp_prob
            expected_r = ev_long if direction == 1 else ev_short
            confidence = round(max(0.53, own_tp_prob + 0.15), 4)
            notes = f"{notes} | Explicit forced directional mode."

        live_spread = self._get_live_spread(symbol, source_dir)
        effective_spread = live_spread if (live_spread is not None and live_spread > 0.0) else spec.typical_spread_points
        atr_val = float(row_closed.get("atr_14", 0.0) or 0.0)
        if np.isnan(atr_val) or atr_val <= 0.0:
            atr_val = max(live_entry * 0.002, effective_spread * 4.0)

        sl_dist = max(atr_val * 1.5, effective_spread * 5.0)
        # Cap SL distance to 30% of entry so 2R Take Profit on SELLs is always strictly positive
        if live_entry > 0.0:
            sl_dist = min(sl_dist, live_entry * 0.30)
        tp_dist = sl_dist * 2.0
        decimals = symbol_price_decimals(symbol)

        if direction >= 0:
            sl_price = round(live_entry - sl_dist, decimals)
            tp_price = round(live_entry + tp_dist, decimals)
        else:
            sl_price = round(live_entry + sl_dist, decimals)
            tp_price = round(live_entry - tp_dist, decimals)

        base_cand = LiveSignalCandidate(
            symbol=symbol,
            timeframe="H1",
            bar_epoch=bar_epoch,
            direction=direction,
            entry_price=round(live_entry, decimals),
            stop_loss=sl_price,
            take_profit=tp_price,
            atr=round(atr_val, decimals),
            confidence=confidence,
            ai_prob_up=round(ai_prob_up, 4),
            strategy_id=strategy_id,
            regime_label=regime_label,
            rule_votes=rule_votes,
            data_source=data_source,
            notes=notes,
            h4_trend=h4_trend,
            h4_label=h4_label,
            adx_14=round(adx_val * 100.0, 2),
            tp_hit_prob=round(tp_hit_prob, 4),
            expected_r=round(expected_r, 3),
            ai_gate_passed=ai_gate_passed,
            conviction_tier=conviction_tier,
        )
        if disk_sig is not None:
            self._analysis_cache[cache_key] = {"sig": disk_sig, "candidate": base_cand}
        return self._apply_news_overlay(base_cand, force_directional=force_directional)

    def scan_new_closed_bars(
        self,
        symbols: Sequence[str] = DEFAULT_LIVE_PORTFOLIO,
        require_live_data: bool = True,
        max_cold_trains_per_cycle: Optional[int] = None,
    ) -> List[LiveSignalCandidate]:
        """Scan portfolio symbols for newly closed directional candidates with fast tail-peek skipping."""
        emitted: List[LiveSignalCandidate] = []
        cold_trained = 0
        for sym in symbols:
            prev_epoch = self.last_emitted_bar_epoch.get(sym, 0)
            if prev_epoch > 0:
                peek_ep = self._peek_latest_closed_epoch(sym)
                if peek_ep is not None and peek_ep <= prev_epoch:
                    continue

            is_cold = sym not in self._model_cache
            if max_cold_trains_per_cycle is not None and is_cold and cold_trained >= max_cold_trains_per_cycle:
                continue

            cand = self.analyze_symbol(sym, force_directional=False)
            if is_cold and sym in self._model_cache:
                cold_trained += 1
            if require_live_data and cand.data_source != "deriv_mt5_ea_bridge_live":
                continue

            prev_epoch = self.last_emitted_bar_epoch.get(sym, 0)
            if cand.bar_epoch > prev_epoch:
                self.last_emitted_bar_epoch[sym] = cand.bar_epoch
                if cand.direction != 0:
                    emitted.append(cand)
        return emitted

    def to_trade_signal(self, candidate: LiveSignalCandidate) -> TradeSignal:
        """Convert a directional LiveSignalCandidate into a RiskManager TradeSignal."""
        direction = candidate.direction if candidate.direction != 0 else 1
        tier = candidate.conviction_tier if candidate.conviction_tier in ("A_PLUS", "STANDARD") else "STANDARD"
        return TradeSignal(
            symbol=candidate.symbol,
            direction=direction,
            entry_price=candidate.entry_price,
            stop_loss=candidate.stop_loss,
            take_profit=candidate.take_profit,
            confidence=candidate.confidence,
            strategy_id=candidate.strategy_id,
            regime_label=candidate.regime_label,
            notes=candidate.notes,
            conviction_tier=tier,
            atr=candidate.atr,
            h4_trend=candidate.h4_trend,
            tp_hit_prob=candidate.tp_hit_prob,
            expected_r=candidate.expected_r,
            news_context=candidate.news_context,
            macro_sentiment=candidate.macro_sentiment,
        )

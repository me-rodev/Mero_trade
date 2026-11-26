"""Automated Higher-Timeframe (H1) AI & Rule-Based Live Scanner with non-repainting closed-bar inference."""

from dataclasses import dataclass, field
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from mero_trade.config import ALL_INSTRUMENTS, DEFAULT_LIVE_PORTFOLIO, MT5_BRIDGE_DIR, RAW_DATA_DIR
from mero_trade.data.deriv_client import validate_and_clean_candles
from mero_trade.data.mt5_client import generate_higher_timeframe_data, get_mt5_common_files_dir
from mero_trade.execution.risk import TradeSignal
from mero_trade.ml.compat import (
    HistGradientBoostingClassifier,
    KMeans,
    LogisticRegression,
    MLPClassifier,
    SimpleImputer,
    StandardScaler,
    roc_auc_score,
    silhouette_score,
)
from mero_trade.ml.pipeline import FEATURE_COLUMNS, build_feature_table, chronological_split, compute_rsi


PREFERRED_STRATEGY_BY_SYMBOL: Dict[str, Tuple[str, str]] = {
    "EURUSD": ("S1_Trend_Breakout", "S2_Trend_Pullback"),
    "XAUUSD": ("S1_Trend_Breakout", "S2_Trend_Pullback"),
    "US100": ("S1_Trend_Breakout", "S2_Trend_Pullback"),
    "BOOM500": ("S5_Streak_Spike_Catcher", "S2_Trend_Pullback"),
    "R_100": ("S5_Streak_Spike_Catcher", "S4_Mean_Reversion_BB_RSI"),
    "CRASH500": ("S4_Mean_Reversion_BB_RSI", "S1_Trend_Breakout"),
    "stpRNG": ("AI_WalkForward", "S4_Mean_Reversion_BB_RSI"),
}


@dataclass
class LiveSignalCandidate:
    """Output of scanning a single symbol on its latest closed H1 bar."""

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


def compute_causal_features_live(df_candles: pd.DataFrame) -> pd.DataFrame:
    """Compute the exact 17 causal features from mero_trade.ml.pipeline plus atr_14 without dropping tail rows."""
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
    return df


def _evaluate_rule_votes(row: pd.Series) -> Dict[str, int]:
    """Evaluate S1, S2, S4, and S5 strategy rules on a single feature row using exact backtest thresholds."""
    z20 = float(row.get("z_ma_20", 0.0) or 0.0)
    z50 = float(row.get("z_ma_50", 0.0) or 0.0)
    rsi = float(row.get("rsi_14", 0.0) or 0.0)
    bb_b = float(row.get("bb_pct_b_20", 0.5) or 0.5)
    streak = float(row.get("streak_signed", 0.0) or 0.0)

    s1 = 1 if (z20 > 1.0 and z50 > 0.0) else (-1 if (z20 < -1.0 and z50 < 0.0) else 0)
    s2 = 1 if (z50 > 0.4 and rsi < 0.0) else (-1 if (z50 < -0.4 and rsi > 0.0) else 0)
    s4 = 1 if (bb_b < 0.05 and rsi < -0.35) else (-1 if (bb_b > 0.95 and rsi > 0.35) else 0)
    s5 = 1 if (streak <= -4.0) else (-1 if (streak >= 4.0) else 0)
    return {
        "S1_Trend_Breakout": s1,
        "S2_Trend_Pullback": s2,
        "S4_Mean_Reversion_BB_RSI": s4,
        "S5_Streak_Spike_Catcher": s5,
    }


class LiveH1Scanner:
    """Walk-forward ML and multi-strategy H1 scanner with closed-bar anti-repainting and caching."""

    def __init__(
        self,
        bridge_dir: Optional[Path] = None,
        horizon_bars: int = 4,
        retrain_every_bars: int = 24,
    ) -> None:
        self.bridge_dir = bridge_dir
        self.horizon_bars = horizon_bars
        self.retrain_every_bars = retrain_every_bars
        self._model_cache: Dict[str, Dict[str, Any]] = {}
        self.last_emitted_bar_epoch: Dict[str, int] = {}

    def _load_symbol_candles(self, symbol: str) -> Tuple[pd.DataFrame, str]:
        spec = ALL_INSTRUMENTS[symbol]
        candidate_dirs: List[Tuple[Path, str]] = []
        if self.bridge_dir is not None:
            candidate_dirs.append((self.bridge_dir, "deriv_mt5_ea_bridge_live"))
        common = get_mt5_common_files_dir()
        if common is not None:
            candidate_dirs.append((common / "mero_trade", "deriv_mt5_ea_bridge_live"))
        candidate_dirs.append((MT5_BRIDGE_DIR, "deriv_mt5_ea_bridge_live"))
        candidate_dirs.append((RAW_DATA_DIR, "cached_h1_candles"))

        for d, default_src in candidate_dirs:
            try:
                p = d / f"{symbol}_H1_candles.csv"
                if p.exists():
                    df = pd.read_csv(p)
                    if {"epoch", "open", "high", "low", "close"}.issubset(df.columns) and len(df) >= 80:
                        src = str(df["source"].iloc[0]) if "source" in df.columns else default_src
                        df["symbol"] = symbol
                        df["source"] = src
                        df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True)
                        cleaned, _ = validate_and_clean_candles(df)
                        if len(cleaned) >= 80:
                            return cleaned, src
            except (PermissionError, OSError, ValueError):
                continue

        df_gen, _ = generate_higher_timeframe_data(spec, timeframe="H1", n_candles=800, seed=42)
        cleaned, _ = validate_and_clean_candles(df_gen)
        return cleaned, str(cleaned["source"].iloc[0])

    def _get_or_train_bundle(self, symbol: str, hist_df: pd.DataFrame) -> Dict[str, Any]:
        """Train and cache a leak-free walk-forward ML bundle strictly on completed historical bars."""
        feat_df, _ = build_feature_table(hist_df, horizon_bars=self.horizon_bars)
        n_rows = len(feat_df)

        cached = self._model_cache.get(symbol)
        if cached is not None and (n_rows - cached["n_rows"]) < self.retrain_every_bars:
            return cached

        train_df, val_df, _ = chronological_split(feat_df, train_frac=0.80, val_frac=0.20)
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
        y_train = train_df["target_up"].to_numpy(dtype=int)
        y_val = val_df["target_up"].to_numpy(dtype=int)

        candidates = {
            "LogisticRegression_L2": LogisticRegression(C=0.1, max_iter=300, random_state=42),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=max(10, min(60, len(X_train) // 12)),
                l2_regularization=2.0,
                learning_rate=0.04,
                max_iter=80,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42,
            ),
            "MLPSequenceNet": MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=0.5,
                learning_rate_init=0.002,
                max_iter=120,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42,
            ),
        }

        best_name = "LogisticRegression_L2"
        best_model = None
        best_auc = -1.0
        for name, mdl in candidates.items():
            mdl.fit(X_train, y_train)
            if len(np.unique(y_val)) == 2:
                va_prob = mdl.predict_proba(X_val)[:, 1]
                auc = float(roc_auc_score(y_val, va_prob))
            else:
                auc = 0.5
            if auc > best_auc:
                best_auc = auc
                best_name = name
                best_model = mdl

        bundle = {
            "imputer": imputer,
            "scaler": scaler,
            "km": best_km,
            "rank_map": rank_map,
            "vol_indices": vol_indices,
            "model": best_model,
            "model_name": best_name,
            "val_auc": round(best_auc, 4),
            "n_rows": n_rows,
        }
        self._model_cache[symbol] = bundle
        return bundle

    def analyze_symbol(self, symbol: str, force_directional: bool = False) -> LiveSignalCandidate:
        """Analyze the latest closed H1 bar for symbol and produce a LiveSignalCandidate."""
        spec = ALL_INSTRUMENTS[symbol]
        df_raw, data_source = self._load_symbol_candles(symbol)
        df_feat = compute_causal_features_live(df_raw)

        last_epoch = int(df_feat["epoch"].iloc[-1])
        is_forming = (time.time() - last_epoch) < 3600.0
        closed_pos = len(df_feat) - 2 if (is_forming and len(df_feat) >= 60) else (len(df_feat) - 1)
        bar_epoch = int(df_feat["epoch"].iloc[closed_pos])
        live_entry = float(df_feat["close"].iloc[-1])

        # Strictly exclude closed_pos from training target window to prevent lookahead
        hist_df = df_raw.iloc[:closed_pos].copy()
        bundle = self._get_or_train_bundle(symbol, hist_df)

        row_closed = df_feat.iloc[closed_pos]
        x_raw = df_feat.iloc[[closed_pos]][FEATURE_COLUMNS].to_numpy(dtype=float)
        x_s = bundle["scaler"].transform(bundle["imputer"].transform(x_raw))
        reg_raw = int(bundle["km"].predict(x_s[:, bundle["vol_indices"]])[0])
        reg_id = int(bundle["rank_map"].get(reg_raw, reg_raw))
        x_in = np.column_stack([x_s, [reg_id]])

        ai_prob_up = float(bundle["model"].predict_proba(x_in)[0, 1])
        ai_prob_up = float(np.clip(ai_prob_up, 0.01, 0.99))
        model_name = bundle["model_name"]
        regime_label = f"regime_{reg_id} ({'Active Vol' if reg_id > 0 else 'Quiet Vol'})"

        rule_votes = _evaluate_rule_votes(row_closed)
        primary_name, secondary_name = PREFERRED_STRATEGY_BY_SYMBOL.get(
            symbol, ("S1_Trend_Breakout", "S4_Mean_Reversion_BB_RSI")
        )
        primary_vote = rule_votes.get(primary_name, 0)
        secondary_vote = rule_votes.get(secondary_name, 0)
        ai_vote = 1 if ai_prob_up >= 0.54 else (-1 if ai_prob_up <= 0.46 else 0)

        direction = 0
        strategy_id = "NEUTRAL_NO_EDGE"
        confidence = round(max(ai_prob_up, 1.0 - ai_prob_up), 4)
        notes = f"Val ROC-AUC={bundle['val_auc']:.3f}"

        if primary_name == "AI_WalkForward":
            if ai_vote != 0:
                direction = ai_vote
                strategy_id = f"AI_WalkForward_{model_name}_H1"
            elif secondary_vote != 0:
                direction = secondary_vote
                strategy_id = f"{secondary_name}_H1"
                confidence = max(confidence, 0.54)
        else:
            if primary_vote != 0 and (ai_vote == 0 or ai_vote == primary_vote):
                direction = primary_vote
                strategy_id = f"{primary_name}_H1"
                dir_prob = ai_prob_up if direction == 1 else (1.0 - ai_prob_up)
                confidence = round(max(0.55, dir_prob), 4)
            elif ai_vote != 0 and (primary_vote == 0 or secondary_vote == ai_vote):
                direction = ai_vote
                strategy_id = f"AI_{model_name}_H1"
                confidence = round(ai_prob_up if direction == 1 else (1.0 - ai_prob_up), 4)
            elif secondary_vote != 0 and ai_vote == 0:
                direction = secondary_vote
                strategy_id = f"{secondary_name}_H1"
                confidence = round(max(0.54, confidence), 4)

        if direction == 0 and force_directional:
            if primary_vote != 0:
                direction = primary_vote
            elif secondary_vote != 0:
                direction = secondary_vote
            else:
                direction = 1 if ai_prob_up >= 0.5 else -1
            strategy_id = f"MANUAL_LEAN_{model_name}_H1"
            raw_conf = ai_prob_up if direction == 1 else (1.0 - ai_prob_up)
            confidence = round(max(0.53, raw_conf), 4)
            notes = f"{notes} | Manual /signal override (neutral bar lean floored at 0.53 threshold)."

        atr_val = float(row_closed.get("atr_14", 0.0) or 0.0)
        if np.isnan(atr_val) or atr_val <= 0.0:
            atr_val = max(live_entry * 0.002, spec.typical_spread_points * 4.0)

        sl_dist = max(atr_val * 1.5, spec.typical_spread_points * 5.0)
        tp_dist = sl_dist * 2.0
        decimals = 5 if symbol == "EURUSD" else (1 if symbol == "stpRNG" else 2)

        if direction >= 0:
            sl_price = round(live_entry - sl_dist, decimals)
            tp_price = round(live_entry + tp_dist, decimals)
        else:
            sl_price = round(live_entry + sl_dist, decimals)
            tp_price = round(live_entry - tp_dist, decimals)

        return LiveSignalCandidate(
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
        )

    def scan_new_closed_bars(
        self,
        symbols: Sequence[str] = DEFAULT_LIVE_PORTFOLIO,
    ) -> List[LiveSignalCandidate]:
        """Scan all portfolio symbols and return newly closed H1 directional candidates (deduplicated per bar)."""
        emitted: List[LiveSignalCandidate] = []
        for sym in symbols:
            cand = self.analyze_symbol(sym, force_directional=False)
            prev_epoch = self.last_emitted_bar_epoch.get(sym, 0)
            if cand.bar_epoch > prev_epoch:
                self.last_emitted_bar_epoch[sym] = cand.bar_epoch
                if cand.direction != 0:
                    emitted.append(cand)
        return emitted

    def to_trade_signal(self, candidate: LiveSignalCandidate) -> TradeSignal:
        """Convert a directional LiveSignalCandidate into a RiskManager TradeSignal."""
        direction = candidate.direction if candidate.direction != 0 else 1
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
        )

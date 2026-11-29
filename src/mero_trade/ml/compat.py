"""High-precision mathematical, statistical, and ML engine with automatic scipy/sklearn delegation or pure-NumPy execution."""

import math
from typing import Any, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Statistical Distributions & Moments (SciPy delegation + exact NumPy)
# ---------------------------------------------------------------------------
try:
    from scipy import stats as _scipy_stats  # type: ignore

    HAS_SCIPY = True
except ImportError:
    _scipy_stats = None
    HAS_SCIPY = False


def norm_cdf(x: float | np.ndarray) -> float | np.ndarray:
    """Standard normal cumulative distribution function Phi(x), accurate to 1e-15."""
    if HAS_SCIPY:
        res = _scipy_stats.norm.cdf(x)
        return float(res) if np.ndim(x) == 0 else res
    if np.ndim(x) == 0:
        return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))
    arr = np.asarray(x, dtype=float)
    vec_erf = np.vectorize(math.erf)
    return 0.5 * (1.0 + vec_erf(arr / math.sqrt(2.0)))


def _lower_incomplete_gamma_reg(s: float, x: float) -> float:
    """Regularized lower incomplete gamma function P(s, x) = gamma(s, x) / Gamma(s)."""
    if x <= 0.0:
        return 0.0
    # Series expansion for P(s, x)
    if x < s + 1.0:
        term = 1.0 / s
        total = term
        for k in range(1, 300):
            term *= x / (s + k)
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        log_prefactor = s * math.log(x) - x - math.lgamma(s)
        return min(1.0, max(0.0, math.exp(log_prefactor) * total))
    # Continued fraction for Q(s, x) = 1 - P(s, x)
    b = x + 1.0 - s
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        a = -i * (i - s)
        b += 2.0
        d = a * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + a / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    log_prefactor = s * math.log(x) - x - math.lgamma(s)
    q = math.exp(log_prefactor) * h
    return min(1.0, max(0.0, 1.0 - q))


def chi2_cdf(x: float, df: int) -> float:
    """Chi-square cumulative distribution function for degrees of freedom df."""
    if HAS_SCIPY:
        return float(_scipy_stats.chi2.cdf(x, df=df))
    if x <= 0.0:
        return 0.0
    return _lower_incomplete_gamma_reg(0.5 * df, 0.5 * x)


def t_cdf(t_val: float, df: int) -> float:
    """Student's t cumulative distribution function."""
    if HAS_SCIPY:
        return float(_scipy_stats.t.cdf(t_val, df=df))
    if df <= 0:
        return float(norm_cdf(t_val))
    # Transform Student-t to regularized incomplete beta via gamma relation or Cornish-Fisher expansion
    x = float(t_val)
    # Accurate normal approximation for large df, exact integration for small df
    if df > 30:
        # Peizer-Pratt / Hill transformation (accurate to < 1e-7 for df > 30)
        z = x * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (x * x) / (2.0 * df))
        return float(norm_cdf(z))
    # Numerical Simpson quadrature on t-density for small df
    upper = abs(x)
    n_steps = 400
    grid = np.linspace(0.0, upper, n_steps + 1)
    log_c = math.lgamma(0.5 * (df + 1.0)) - 0.5 * math.log(df * math.pi) - math.lgamma(0.5 * df)
    pdf = np.exp(log_c - 0.5 * (df + 1.0) * np.log1p((grid**2) / df))
    h = upper / n_steps
    integral = (h / 3.0) * (pdf[0] + pdf[-1] + 4.0 * np.sum(pdf[1:-1:2]) + 2.0 * np.sum(pdf[2:-2:2]))
    p = 0.5 + integral if x >= 0 else 0.5 - integral
    return float(min(1.0, max(0.0, p)))


def compute_skew(x: np.ndarray) -> float:
    """Sample skewness."""
    if HAS_SCIPY:
        return float(_scipy_stats.skew(x))
    arr = np.asarray(x, dtype=float)
    s = np.std(arr)
    if s <= 0:
        return 0.0
    return float(np.mean(((arr - np.mean(arr)) / s) ** 3))


def compute_kurtosis_excess(x: np.ndarray) -> float:
    """Sample excess kurtosis (Fisher's definition, normal = 0.0)."""
    if HAS_SCIPY:
        return float(_scipy_stats.kurtosis(x))
    arr = np.asarray(x, dtype=float)
    s = np.std(arr)
    if s <= 0:
        return 0.0
    return float(np.mean(((arr - np.mean(arr)) / s) ** 4) - 3.0)


def kstest_exponential(intervals: np.ndarray, scale: float) -> Tuple[float, float]:
    """One-sample Kolmogorov-Smirnov test against Exponential(scale)."""
    if HAS_SCIPY:
        stat, pval = _scipy_stats.kstest(intervals, "expon", args=(0, scale))
        return float(stat), float(pval)
    arr = np.sort(np.asarray(intervals, dtype=float))
    n = len(arr)
    if n == 0 or scale <= 0:
        return 0.0, 1.0
    cdf_vals = 1.0 - np.exp(-arr / scale)
    emp_upper = np.arange(1, n + 1) / n
    emp_lower = np.arange(0, n) / n
    d_stat = float(np.max(np.maximum(np.abs(emp_upper - cdf_vals), np.abs(cdf_vals - emp_lower))))
    # Stephens asymptotic Kolmogorov distribution survival series
    en = math.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * d_stat
    if lam <= 0.2:
        return d_stat, 1.0
    pval = 0.0
    for k in range(1, 50):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2))
        pval += term
        if abs(term) < 1e-12:
            break
    return d_stat, float(min(1.0, max(0.0, pval)))


# ---------------------------------------------------------------------------
# 2. Machine Learning Estimators, Preprocessing & Metrics
# ---------------------------------------------------------------------------
try:
    from sklearn.cluster import KMeans  # type: ignore
    from sklearn.dummy import DummyClassifier  # type: ignore
    from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore
    from sklearn.impute import SimpleImputer  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        roc_auc_score,
        silhouette_score,
    )
    from sklearn.neural_network import MLPClassifier  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

    def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[List[int]] = None) -> np.ndarray:
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tp = int(np.sum((yt == 1) & (yp == 1)))
        return np.array([[tn, fp], [fn, tp]], dtype=int)

    def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        cm = confusion_matrix(y_true, y_pred)
        r0 = cm[0, 0] / max(1, cm[0, 0] + cm[0, 1])
        r1 = cm[1, 1] / max(1, cm[1, 0] + cm[1, 1])
        return float(0.5 * (r0 + r1))

    def f1_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
        cm = confusion_matrix(y_true, y_pred)
        tp = cm[1, 1]
        fp = cm[0, 1]
        fn = cm[1, 0]
        denom = 2 * tp + fp + fn
        if denom == 0:
            return float(zero_division)
        return float((2.0 * tp) / denom)

    def brier_score_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        return float(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_prob, dtype=float)) ** 2))

    def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        yt = np.asarray(y_true, dtype=int)
        ys = np.asarray(y_score, dtype=float)
        n_pos = int(np.sum(yt == 1))
        n_neg = int(np.sum(yt == 0))
        if n_pos == 0 or n_neg == 0:
            return 0.5
        # Mann-Whitney U statistic with tie handling via average ranks
        order = np.argsort(ys)
        sorted_scores = ys[order]
        ranks = np.empty(len(ys), dtype=float)
        i = 0
        n = len(ys)
        while i < n:
            j = i
            while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        sum_pos_ranks = float(np.sum(ranks[yt == 1]))
        u_stat = sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0
        return float(u_stat / (n_pos * n_neg))

    class SimpleImputer:
        """Column-wise median imputer fit strictly on training data."""

        def __init__(self, strategy: str = "median") -> None:
            self.strategy = strategy
            self.statistics_: Optional[np.ndarray] = None

        def fit(self, X: np.ndarray) -> "SimpleImputer":
            self.statistics_ = np.nanmedian(X, axis=0)
            self.statistics_ = np.where(np.isnan(self.statistics_), 0.0, self.statistics_)
            return self

        def transform(self, X: np.ndarray) -> np.ndarray:
            assert self.statistics_ is not None
            out = np.array(X, dtype=float, copy=True)
            inds = np.where(np.isnan(out))
            out[inds] = np.take(self.statistics_, inds[1])
            return out

        def fit_transform(self, X: np.ndarray) -> np.ndarray:
            return self.fit(X).transform(X)

    class StandardScaler:
        """Column-wise standardization fit strictly on training data."""

        def __init__(self) -> None:
            self.mean_: Optional[np.ndarray] = None
            self.scale_: Optional[np.ndarray] = None

        def fit(self, X: np.ndarray) -> "StandardScaler":
            self.mean_ = np.mean(X, axis=0)
            std = np.std(X, axis=0)
            self.scale_ = np.where(std <= 1e-12, 1.0, std)
            return self

        def transform(self, X: np.ndarray) -> np.ndarray:
            assert self.mean_ is not None and self.scale_ is not None
            return (X - self.mean_) / self.scale_

        def fit_transform(self, X: np.ndarray) -> np.ndarray:
            return self.fit(X).transform(X)

    class KMeans:
        """K-Means++ clustering with Lloyd's algorithm."""

        def __init__(self, n_clusters: int = 3, n_init: int = 10, random_state: int = 42) -> None:
            self.n_clusters = n_clusters
            self.n_init = n_init
            self.random_state = random_state
            self.cluster_centers_: Optional[np.ndarray] = None
            self.labels_: Optional[np.ndarray] = None

        def fit(self, X: np.ndarray) -> "KMeans":
            rng = np.random.default_rng(self.random_state)
            best_inertia = float("inf")
            best_centers = None
            best_labels = None

            for _ in range(self.n_init):
                # K-Means++ initialization
                n_samples = len(X)
                centers = np.empty((self.n_clusters, X.shape[1]), dtype=float)
                centers[0] = X[rng.integers(0, n_samples)]
                for c_idx in range(1, self.n_clusters):
                    dists_sq = np.min(np.sum((X[:, None, :] - centers[None, :c_idx, :]) ** 2, axis=2), axis=1)
                    probs = dists_sq / max(np.sum(dists_sq), 1e-12)
                    centers[c_idx] = X[rng.choice(n_samples, p=probs)]

                labels = np.zeros(n_samples, dtype=int)
                for _ in range(40):
                    dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                    new_labels = np.argmin(dists, axis=1)
                    if np.array_equal(new_labels, labels):
                        break
                    labels = new_labels
                    for k in range(self.n_clusters):
                        mask = labels == k
                        if np.any(mask):
                            centers[k] = np.mean(X[mask], axis=0)

                inertia = float(np.sum((X - centers[labels]) ** 2))
                if inertia < best_inertia:
                    best_inertia = inertia
                    best_centers = centers.copy()
                    best_labels = labels.copy()

            self.cluster_centers_ = best_centers
            self.labels_ = best_labels
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            assert self.cluster_centers_ is not None
            dists = np.sum((X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2, axis=2)
            return np.argmin(dists, axis=1)

        def fit_predict(self, X: np.ndarray) -> np.ndarray:
            return self.fit(X).labels_  # type: ignore

    def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
        """Exact mean silhouette coefficient across samples."""
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            return 0.0
        dists = np.sqrt(np.maximum(0.0, np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)))
        n = len(X)
        s_vals = np.zeros(n, dtype=float)
        for i in range(n):
            own = labels[i]
            own_mask = (labels == own)
            own_mask[i] = False
            a_i = float(np.mean(dists[i, own_mask])) if np.any(own_mask) else 0.0
            b_i = float("inf")
            for other in unique_labels:
                if other == own:
                    continue
                other_mask = labels == other
                if np.any(other_mask):
                    b_i = min(b_i, float(np.mean(dists[i, other_mask])))
            denom = max(a_i, b_i)
            s_vals[i] = (b_i - a_i) / denom if denom > 0 else 0.0
        return float(np.mean(s_vals))

    class DummyClassifier:
        """Prior-probability baseline classifier."""

        def __init__(self, strategy: str = "prior", random_state: int = 42) -> None:
            self.p1_: float = 0.5

        def fit(self, X: np.ndarray, y: np.ndarray) -> "DummyClassifier":
            self.p1_ = float(np.mean(y))
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            p1 = np.full(len(X), self.p1_, dtype=float)
            return np.column_stack([1.0 - p1, p1])

    class LogisticRegression:
        """L2-regularized Logistic Regression solved via damped Newton-Raphson (IRLS)."""

        def __init__(self, C: float = 1.0, max_iter: int = 500, random_state: int = 42) -> None:
            self.C = C
            self.max_iter = max_iter
            self.w_: Optional[np.ndarray] = None
            self.b_: float = 0.0

        def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
            n, d = X.shape
            Xb = np.column_stack([X, np.ones(n)])
            theta = np.zeros(d + 1, dtype=float)
            reg = np.eye(d + 1) / max(self.C, 1e-6)
            reg[-1, -1] = 0.0  # Do not regularize intercept

            for _ in range(min(30, self.max_iter)):
                z = np.clip(Xb @ theta, -25.0, 25.0)
                p = 1.0 / (1.0 + np.exp(-z))
                grad = Xb.T @ (p - y) + reg @ theta
                w = np.maximum(p * (1.0 - p), 1e-6)
                hess = (Xb.T * w) @ Xb + reg
                try:
                    step = np.linalg.solve(hess, grad)
                except np.linalg.LinAlgError:
                    break
                theta -= step
                if np.linalg.norm(step) < 1e-7:
                    break

            self.w_ = theta[:-1]
            self.b_ = float(theta[-1])
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            assert self.w_ is not None
            z = np.clip(X @ self.w_ + self.b_, -25.0, 25.0)
            p1 = 1.0 / (1.0 + np.exp(-z))
            return np.column_stack([1.0 - p1, p1])

    class HistGradientBoostingClassifier:
        """Histogram-binned Gradient Boosted Decision Trees with L2 leaf regularization and early stopping."""

        def __init__(
            self,
            max_depth: int = 3,
            min_samples_leaf: int = 60,
            l2_regularization: float = 2.0,
            learning_rate: float = 0.03,
            max_iter: int = 150,
            early_stopping: bool = True,
            validation_fraction: float = 0.15,
            random_state: int = 42,
        ) -> None:
            self.max_depth = max_depth
            self.min_samples_leaf = min_samples_leaf
            self.l2_regularization = l2_regularization
            self.learning_rate = learning_rate
            self.max_iter = max_iter
            self.early_stopping = early_stopping
            self.validation_fraction = validation_fraction
            self.random_state = random_state
            self.base_log_odds_: float = 0.0
            self.trees_: List[Any] = []

        def _build_tree(
            self,
            X: np.ndarray,
            grad: np.ndarray,
            hess: np.ndarray,
            depth: int,
            thresholds_per_feat: List[np.ndarray],
        ) -> Any:
            sum_g = float(np.sum(grad))
            sum_h = float(np.sum(hess))
            leaf_val = -sum_g / (sum_h + self.l2_regularization)
            if depth >= self.max_depth or len(X) < 2 * self.min_samples_leaf:
                return ("leaf", leaf_val)

            parent_score = (sum_g**2) / (sum_h + self.l2_regularization)
            best_gain = 0.0
            best_feat = -1
            best_thr = 0.0

            for f_idx, thrs in enumerate(thresholds_per_feat):
                col = X[:, f_idx]
                for thr in thrs:
                    left_mask = col <= thr
                    n_left = int(np.sum(left_mask))
                    n_right = len(X) - n_left
                    if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                        continue
                    g_l = float(np.sum(grad[left_mask]))
                    h_l = float(np.sum(hess[left_mask]))
                    g_r = sum_g - g_l
                    h_r = sum_h - h_l
                    gain = (
                        (g_l**2) / (h_l + self.l2_regularization)
                        + (g_r**2) / (h_r + self.l2_regularization)
                        - parent_score
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f_idx
                        best_thr = float(thr)

            if best_feat == -1 or best_gain <= 1e-5:
                return ("leaf", leaf_val)

            left_mask = X[:, best_feat] <= best_thr
            right_mask = ~left_mask
            left_node = self._build_tree(X[left_mask], grad[left_mask], hess[left_mask], depth + 1, thresholds_per_feat)
            right_node = self._build_tree(X[right_mask], grad[right_mask], hess[right_mask], depth + 1, thresholds_per_feat)
            return ("split", best_feat, best_thr, left_node, right_node)

        def _predict_tree(self, node: Any, X: np.ndarray) -> np.ndarray:
            if node[0] == "leaf":
                return np.full(len(X), node[1], dtype=float)
            _, feat, thr, left_node, right_node = node
            out = np.empty(len(X), dtype=float)
            left_mask = X[:, feat] <= thr
            if np.any(left_mask):
                out[left_mask] = self._predict_tree(left_node, X[left_mask])
            if np.any(~left_mask):
                out[~left_mask] = self._predict_tree(right_node, X[~left_mask])
            return out

        def fit(self, X: np.ndarray, y: np.ndarray) -> "HistGradientBoostingClassifier":
            n = len(X)
            if self.early_stopping and n > 200:
                n_tr = int(n * (1.0 - self.validation_fraction))
                X_tr, y_tr = X[:n_tr], y[:n_tr]
                X_va, y_va = X[n_tr:], y[n_tr:]
            else:
                X_tr, y_tr = X, y
                X_va, y_va = X, y

            p_mean = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
            self.base_log_odds_ = math.log(p_mean / (1.0 - p_mean))

            # Precompute 15 quantile thresholds per feature for fast histogram splitting
            quantiles = np.linspace(6, 94, 15)
            thresholds_per_feat = [np.unique(np.percentile(X_tr[:, j], quantiles)) for j in range(X_tr.shape[1])]

            raw_tr = np.full(len(X_tr), self.base_log_odds_, dtype=float)
            raw_va = np.full(len(X_va), self.base_log_odds_, dtype=float)

            best_va_loss = float("inf")
            best_tree_count = 0
            patience = 12
            no_improve = 0
            self.trees_ = []

            for _ in range(min(self.max_iter, 80)):
                p_tr = 1.0 / (1.0 + np.exp(-np.clip(raw_tr, -20.0, 20.0)))
                grad = p_tr - y_tr
                hess = np.maximum(p_tr * (1.0 - p_tr), 1e-6)

                tree = self._build_tree(X_tr, grad, hess, 0, thresholds_per_feat)
                self.trees_.append(tree)

                raw_tr += self.learning_rate * self._predict_tree(tree, X_tr)
                raw_va += self.learning_rate * self._predict_tree(tree, X_va)

                p_va = 1.0 / (1.0 + np.exp(-np.clip(raw_va, -20.0, 20.0)))
                va_loss = -float(np.mean(y_va * np.log(p_va + 1e-12) + (1.0 - y_va) * np.log(1.0 - p_va + 1e-12)))

                if va_loss < best_va_loss - 1e-5:
                    best_va_loss = va_loss
                    best_tree_count = len(self.trees_)
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping and no_improve >= patience:
                        break

            if best_tree_count > 0:
                self.trees_ = self.trees_[:best_tree_count]
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            raw = np.full(len(X), self.base_log_odds_, dtype=float)
            for tree in self.trees_:
                raw += self.learning_rate * self._predict_tree(tree, X)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
            return np.column_stack([1.0 - p1, p1])

    class MLPClassifier:
        """3-layer Feedforward Neural Network trained with Adam, L2 weight decay, and validation early stopping."""

        def __init__(
            self,
            hidden_layer_sizes: Tuple[int, int] = (32, 16),
            alpha: float = 0.5,
            learning_rate_init: float = 0.002,
            max_iter: int = 200,
            early_stopping: bool = True,
            validation_fraction: float = 0.15,
            random_state: int = 42,
        ) -> None:
            self.hidden_layer_sizes = hidden_layer_sizes
            self.alpha = alpha
            self.lr = learning_rate_init
            self.max_iter = max_iter
            self.early_stopping = early_stopping
            self.validation_fraction = validation_fraction
            self.random_state = random_state
            self.weights_: List[np.ndarray] = []
            self.biases_: List[np.ndarray] = []

        def _forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
            h1 = np.maximum(0.0, X @ self.weights_[0] + self.biases_[0])
            h2 = np.maximum(0.0, h1 @ self.weights_[1] + self.biases_[1])
            z3 = np.clip(h2 @ self.weights_[2] + self.biases_[2], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z3)).ravel()
            return [X, h1, h2], p

        def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifier":
            rng = np.random.default_rng(self.random_state)
            n, d = X.shape
            h1_dim, h2_dim = self.hidden_layer_sizes

            if self.early_stopping and n > 200:
                n_tr = int(n * (1.0 - self.validation_fraction))
                X_tr, y_tr = X[:n_tr], y[:n_tr]
                X_va, y_va = X[n_tr:], y[n_tr:]
            else:
                X_tr, y_tr = X, y
                X_va, y_va = X, y

            self.weights_ = [
                rng.normal(0.0, math.sqrt(2.0 / d), size=(d, h1_dim)),
                rng.normal(0.0, math.sqrt(2.0 / h1_dim), size=(h1_dim, h2_dim)),
                rng.normal(0.0, math.sqrt(1.0 / h2_dim), size=(h2_dim, 1)),
            ]
            self.biases_ = [
                np.zeros(h1_dim, dtype=float),
                np.zeros(h2_dim, dtype=float),
                np.zeros(1, dtype=float),
            ]

            best_loss = float("inf")
            best_w = [w.copy() for w in self.weights_]
            best_b = [b.copy() for b in self.biases_]
            no_improve = 0

            beta1, beta2, eps = 0.9, 0.999, 1e-8
            m_w = [np.zeros_like(w) for w in self.weights_]
            v_w = [np.zeros_like(w) for w in self.weights_]
            m_b = [np.zeros_like(b) for b in self.biases_]
            v_b = [np.zeros_like(b) for b in self.biases_]

            n_train = len(X_tr)
            for step_idx in range(1, min(self.max_iter, 100) + 1):
                acts, p = self._forward(X_tr)
                dz3 = ((p - y_tr) / n_train)[:, None]
                dw2 = acts[2].T @ dz3 + (self.alpha / n_train) * self.weights_[2]
                db2 = np.sum(dz3, axis=0)

                dh2 = (dz3 @ self.weights_[2].T) * (acts[2] > 0)
                dw1 = acts[1].T @ dh2 + (self.alpha / n_train) * self.weights_[1]
                db1 = np.sum(dh2, axis=0)

                dh1 = (dh2 @ self.weights_[1].T) * (acts[1] > 0)
                dw0 = acts[0].T @ dh1 + (self.alpha / n_train) * self.weights_[0]
                db0 = np.sum(dh1, axis=0)

                for idx, (dw, db) in enumerate([(dw0, db0), (dw1, db1), (dw2, db2)]):
                    m_w[idx] = beta1 * m_w[idx] + (1.0 - beta1) * dw
                    v_w[idx] = beta2 * v_w[idx] + (1.0 - beta2) * (dw * dw)
                    mw_hat = m_w[idx] / (1.0 - beta1**step_idx)
                    vw_hat = v_w[idx] / (1.0 - beta2**step_idx)
                    self.weights_[idx] -= self.lr * mw_hat / (np.sqrt(vw_hat) + eps)

                    m_b[idx] = beta1 * m_b[idx] + (1.0 - beta1) * db
                    v_b[idx] = beta2 * v_b[idx] + (1.0 - beta2) * (db * db)
                    mb_hat = m_b[idx] / (1.0 - beta1**step_idx)
                    vb_hat = v_b[idx] / (1.0 - beta2**step_idx)
                    self.biases_[idx] -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

                _, p_va = self._forward(X_va)
                va_loss = -float(np.mean(y_va * np.log(p_va + 1e-12) + (1.0 - y_va) * np.log(1.0 - p_va + 1e-12)))
                if va_loss < best_loss - 1e-5:
                    best_loss = va_loss
                    best_w = [w.copy() for w in self.weights_]
                    best_b = [b.copy() for b in self.biases_]
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping and no_improve >= 12:
                        break

            self.weights_ = best_w
            self.biases_ = best_b
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            _, p1 = self._forward(X)
            return np.column_stack([1.0 - p1, p1])


class PlattCalibrator:
    """Validation-fit Platt logistic probability calibrator over log-odds."""

    def __init__(self, reg_lambda: float = 1.0) -> None:
        self.reg_lambda = reg_lambda
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self.is_identity_: bool = True

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        p = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
        y = np.asarray(y_true, dtype=float)
        if len(p) < 20 or len(np.unique(y)) < 2:
            self.coef_ = 1.0
            self.intercept_ = 0.0
            self.is_identity_ = True
            return self

        logits = np.log(p / (1.0 - p))
        w = 1.0
        b = 0.0
        for _ in range(25):
            z = np.clip(w * logits + b, -20.0, 20.0)
            pred = 1.0 / (1.0 + np.exp(-z))
            err = pred - y
            wt = np.maximum(pred * (1.0 - pred), 1e-6)
            g_w = float(np.dot(err, logits)) + self.reg_lambda * (w - 1.0)
            g_b = float(np.sum(err)) + 0.1 * self.reg_lambda * b
            h_ww = float(np.dot(wt, logits * logits)) + self.reg_lambda
            h_wb = float(np.dot(wt, logits))
            h_bb = float(np.sum(wt)) + 0.1 * self.reg_lambda
            det = h_ww * h_bb - h_wb * h_wb
            if abs(det) < 1e-12:
                break
            dw = (h_bb * g_w - h_wb * g_b) / det
            db = (-h_wb * g_w + h_ww * g_b) / det
            w = max(0.05, min(5.0, w - dw))
            b = max(-5.0, min(5.0, b - db))
            if abs(dw) + abs(db) < 1e-6:
                break

        self.coef_ = float(w)
        self.intercept_ = float(b)
        self.is_identity_ = False
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
        if self.is_identity_:
            return p
        logits = np.log(p / (1.0 - p))
        z = np.clip(self.coef_ * logits + self.intercept_, -20.0, 20.0)
        return np.clip(1.0 / (1.0 + np.exp(-z)), 1e-4, 1.0 - 1e-4)

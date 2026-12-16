"""Multiclass calibration metrics and post-hoc maps (slice G).

Binary tools elsewhere in the package look at one probability per row. With K classes there
are three common views of "calibrated", and they disagree:

* **top-label (confidence) ECE**: bin rows by max_k p_k, compare to accuracy (Guo et al., 2017).
  Says nothing about the non-predicted classes.
* **classwise ECE**: for every class k, the binary ECE of (1[y = k], p_k), averaged over k
  (Kull et al., 2019). Sees miscalibration in minority classes and in second choices.
* **multiclass Brier / log loss**: proper scores over the full vector.

Maps act on the frozen base model's log-probabilities ``z = log p`` (shift-invariant per row):

* ``MulticlassTemperature``: softmax(z / T), one parameter, keeps the argmax.
* ``VectorScaling``: softmax(w * z + b) with per-class w, b (2K parameters, L2 on w - 1 and b),
  can move the argmax.

Both are fitted by minimising mean multiclass NLL on calibration rows with L-BFGS-B.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

_EPS = 1e-12


def _check(y, p):
    y = np.asarray(y).astype(int).ravel()
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[0] != y.size or p.shape[1] < 2:
        raise ValueError("need probs of shape (n, K >= 2) and n labels")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("labels must be in [0, K)")
    if np.any(p < -1e-9) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("rows of probs must be non-negative and sum to 1")
    return y, np.clip(p, 0.0, 1.0)


def _binned_gap(conf, hit, n_bins, adaptive):
    n = conf.size
    if adaptive:
        order = np.argsort(conf, kind="mergesort")
        bins = np.empty(n, dtype=int)
        bins[order] = np.minimum((np.arange(n) * n_bins) // n, n_bins - 1)
    else:
        bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    gap = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            gap += m.sum() / n * abs(hit[m].mean() - conf[m].mean())
    return float(gap)


def top_label_ece(y, p, n_bins: int = 15, adaptive: bool = False) -> float:
    """ECE of the confidence max_k p_k against top-label accuracy."""
    y, p = _check(y, p)
    return _binned_gap(p.max(axis=1), (p.argmax(axis=1) == y).astype(float), n_bins, adaptive)


def classwise_ece(y, p, n_bins: int = 15, adaptive: bool = True) -> float:
    """Mean over classes of the binary ECE of (1[y = k], p_k). Adaptive (equal-mass) bins by default."""
    y, p = _check(y, p)
    k = p.shape[1]
    return float(np.mean([_binned_gap(p[:, j], (y == j).astype(float), n_bins, adaptive) for j in range(k)]))


def _debiased_sq_gap(conf, hit, n_bins):
    """Debiased squared L2 calibration error over equal-mass bins (Kumar et al., 2019).

    The plug-in sum_b w_b (hit_b - conf_b)^2 is biased upward by each bin's sampling variance
    of the hit rate; subtracting hit_b (1 - hit_b) / (n_b - 1) per bin removes that bias to
    first order, so a calibrated model scores ~0 instead of a positive floor. Can be negative.
    """
    n = conf.size
    order = np.argsort(conf, kind="mergesort")
    bins = np.empty(n, dtype=int)
    bins[order] = np.minimum((np.arange(n) * n_bins) // n, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        nb = int(m.sum())
        if nb < 2:
            continue
        hb = hit[m].mean()
        total += nb / n * ((hb - conf[m].mean()) ** 2 - hb * (1.0 - hb) / (nb - 1))
    return float(total)


def classwise_ce_debiased(y, p, n_bins: int = 15) -> float:
    """Classwise calibration error with the debiased L2 estimator: sqrt(max(0, mean_k CE_k^2)).

    A second estimator for slice G2. Binned ECE has a positive floor that grows as bins get
    small, so a map that only changes how many rows sit in sparse bins can move ECE without
    changing calibration; the debiased estimate is far less sensitive to that.
    """
    y, p = _check(y, p)
    sq = np.mean([_debiased_sq_gap(p[:, j], (y == j).astype(float), n_bins) for j in range(p.shape[1])])
    return float(np.sqrt(max(0.0, sq)))


def multiclass_brier(y, p) -> float:
    """Mean over rows of sum_k (p_k - 1[y = k])^2 (range [0, 2])."""
    y, p = _check(y, p)
    onehot = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def multiclass_nll(y, p) -> float:
    y, p = _check(y, p)
    return float(-np.mean(np.log(np.clip(p[np.arange(y.size), y], _EPS, 1.0))))


def _logp(p):
    return np.log(np.clip(np.asarray(p, dtype=float), _EPS, 1.0))


class MulticlassTemperature:
    """softmax(log p / T), T > 0 fitted by NLL on calibration rows."""

    def __init__(self) -> None:
        self.T_: float | None = None

    def fit(self, p, y):
        y, p = _check(y, p)
        z = _logp(p)

        def f(theta):
            t = np.exp(theta[0])
            ls = log_softmax(z / t, axis=1)
            nll = -ls[np.arange(y.size), y].mean()
            q = np.exp(ls)
            # theta = log T: d nll / d theta = mean_i (z_iy - sum_k q_ik z_ik) / T
            g = np.mean(z[np.arange(y.size), y] - np.sum(q * z, axis=1)) / t
            return nll, np.array([g])

        r = minimize(f, x0=np.zeros(1), jac=True, method="L-BFGS-B", bounds=[(-5.0, 5.0)])
        self.T_ = float(np.exp(r.x[0]))
        return self

    def transform(self, p) -> np.ndarray:
        if self.T_ is None:
            raise RuntimeError("fit first")
        return np.exp(log_softmax(_logp(p) / self.T_, axis=1))


class GatedTemperature:
    """Temperature scaling applied only when cross-validation on the calibration rows says it helps (slice M).

    The calibration rows are split into ``folds`` stratified folds (``seed``). On each, temperature is fitted
    on the rest and the held-out NLL with and without it is compared. If the mean held-out gain exceeds
    ``eps`` nats, the map is temperature fitted on all calibration rows; otherwise it is the identity.
    ``cv_gain_`` and ``applied_`` record the decision; ``T_`` is the full-set T (1.0 when not applied).
    The default ``eps`` is 0 since slice N (eps* chosen on slice M's seeds, kept on seeds 70-79); slice M ran 0.002.
    """

    def __init__(self, folds: int = 5, eps: float = 0.0, seed: int = 0) -> None:
        if folds < 2:
            raise ValueError("folds must be >= 2")
        self.folds, self.eps, self.seed = int(folds), float(eps), int(seed)
        self.T_: float | None = None
        self.cv_gain_: float | None = None
        self.applied_: bool | None = None

    def fit(self, p, y):
        from sklearn.model_selection import StratifiedKFold

        y, p = _check(y, p)
        _, counts = np.unique(y, return_counts=True)
        k = int(min(self.folds, counts.min()))
        if k < 2:
            raise ValueError("every class needs at least 2 calibration rows for the gate")
        gains = []
        for tr, va in StratifiedKFold(k, shuffle=True, random_state=self.seed).split(p, y):
            t = MulticlassTemperature().fit(p[tr], y[tr])
            gains.append(multiclass_nll(y[va], p[va]) - multiclass_nll(y[va], t.transform(p[va])))
        self.cv_gain_ = float(np.mean(gains))
        self.applied_ = bool(self.cv_gain_ > self.eps)
        self._t = MulticlassTemperature().fit(p, y) if self.applied_ else None
        self.T_ = self._t.T_ if self.applied_ else 1.0
        return self

    def transform(self, p) -> np.ndarray:
        if self.applied_ is None:
            raise RuntimeError("fit first")
        if not self.applied_:
            return np.asarray(p, dtype=float)  # exactly the 'none' map
        return self._t.transform(p)


class VectorScaling:
    """softmax(w * log p + b), per-class w and b, with an L2 penalty ``reg`` on (w - 1, b)."""

    def __init__(self, reg: float = 1e-3) -> None:
        if reg < 0:
            raise ValueError("reg must be >= 0")
        self.reg = reg
        self.w_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def fit(self, p, y):
        y, p = _check(y, p)
        z = _logp(p)
        n, k = z.shape
        onehot = np.eye(k)[y]

        def f(theta):
            w, b = theta[:k], theta[k:]
            ls = log_softmax(z * w + b, axis=1)
            nll = -np.sum(ls * onehot) / n + self.reg * (np.sum((w - 1) ** 2) + np.sum(b ** 2))
            r = (np.exp(ls) - onehot) / n
            gw = np.sum(r * z, axis=0) + 2 * self.reg * (w - 1)
            gb = np.sum(r, axis=0) + 2 * self.reg * b
            return nll, np.concatenate([gw, gb])

        r = minimize(f, x0=np.concatenate([np.ones(k), np.zeros(k)]), jac=True, method="L-BFGS-B")
        self.w_, self.b_ = r.x[:k], r.x[k:]
        return self

    def transform(self, p) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("fit first")
        return np.exp(log_softmax(_logp(p) * self.w_ + self.b_, axis=1))


class DirichletScaling:
    """Matrix ("Dirichlet") calibration: softmax(log p @ W.T + b) with ODIR regularisation.

    Kull et al. (2019). ``W`` is a full k x k matrix started at the identity; the penalty
    (ODIR) pulls the *off-diagonal* entries of ``W`` and the intercepts ``b`` to zero:
    ``lam * (sum_{i != j} W_ij^2 / (k (k - 1)) + sum_j b_j^2 / k)``. The diagonal is free, so
    with a large ``lam`` the map degrades to vector scaling without the bias, not to the identity.
    ``lam=None`` picks it from ``lambdas`` (default :attr:`LAMBDAS`; slice I tests
    :attr:`WIDE_LAMBDAS`) by 3-fold stratified CV NLL on the calibration rows only (ties go to
    the larger, simpler value). ``select="holdout"`` (slice J) instead scores each candidate on one
    stratified 30% holdout of the calibration rows, fitted on the other 70%; the chosen value is then
    refitted on all calibration rows either way.
    ``converge=True`` (slice K) runs L-BFGS-B to ftol 1e-15 / gtol 1e-10 instead of its default stop,
    which lands at a platform-dependent point short of the optimum (slice J weaknesses).
    """

    LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    # Slice I: slice H's CV picked the top of LAMBDAS in 38 of 60 fits (an edge solution).
    WIDE_LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)

    SELECTORS = ("cv", "holdout")
    TIGHT = {"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10}
    HOLDOUT_FRAC = 0.3

    def __init__(self, lam: float | None = None, seed: int = 0, lambdas: tuple[float, ...] | None = None,
                 select: str = "cv", converge: bool = False) -> None:
        self.converge = bool(converge)
        if select not in self.SELECTORS:
            raise ValueError(f"select must be one of {self.SELECTORS}")
        self.select = select
        if lam is not None and lam < 0:
            raise ValueError("lam must be >= 0")
        if lambdas is not None and (len(lambdas) == 0 or min(lambdas) < 0):
            raise ValueError("lambdas must be a non-empty tuple of values >= 0")
        self.lam = lam
        self.seed = seed
        self.lambdas = tuple(lambdas) if lambdas is not None else self.LAMBDAS
        self.lam_: float | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def _fit(self, z, y, lam):
        n, k = z.shape
        onehot = np.eye(k)[y]
        off = 1.0 - np.eye(k)
        cw, cb = lam / max(k * (k - 1), 1), lam / k

        def f(theta):
            w, b = theta[: k * k].reshape(k, k), theta[k * k:]
            ls = log_softmax(z @ w.T + b, axis=1)
            nll = -np.sum(ls * onehot) / n + cw * np.sum((w * off) ** 2) + cb * np.sum(b ** 2)
            r = (np.exp(ls) - onehot) / n
            gw = r.T @ z + 2 * cw * w * off
            gb = r.sum(axis=0) + 2 * cb * b
            return nll, np.concatenate([gw.ravel(), gb])

        r = minimize(f, x0=np.concatenate([np.eye(k).ravel(), np.zeros(k)]), jac=True, method="L-BFGS-B",
                     options=self.TIGHT if self.converge else {"maxiter": 2000})
        return r.x[: k * k].reshape(k, k), r.x[k * k:]

    def fit(self, p, y):
        y, p = _check(y, p)
        z = _logp(p)
        lam = self.lam
        if lam is None:
            from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

            if self.select == "holdout":
                folds = list(StratifiedShuffleSplit(1, test_size=self.HOLDOUT_FRAC, random_state=self.seed).split(z, y))
            else:
                folds = list(StratifiedKFold(3, shuffle=True, random_state=self.seed).split(z, y))
            scores = []
            for cand in self.lambdas:
                nll = 0.0
                for tr, va in folds:
                    w, b = self._fit(z[tr], y[tr], cand)
                    ls = log_softmax(z[va] @ w.T + b, axis=1)
                    nll -= ls[np.arange(va.size), y[va]].sum()
                scores.append(nll / sum(va.size for _, va in folds))
            best = min(scores)
            lam = max(c for c, s in zip(self.lambdas, scores) if s <= best + 1e-9)
        self.lam_ = float(lam)
        self.W_, self.b_ = self._fit(z, y, lam)
        return self

    def transform(self, p) -> np.ndarray:
        if self.W_ is None:
            raise RuntimeError("fit first")
        return np.exp(log_softmax(_logp(p) @ self.W_.T + self.b_, axis=1))


# Slice G, pre-registered H1 passed and H2 failed (results/slice_g_decisions.json): temperature
# lowered test classwise ECE on 10/10 seeds in 4 of 6 (dataset, model) cells without raising NLL
# by more than 0.01 anywhere; vector scaling beat it in only 2 cells (both naive Bayes).
# Slice M (results/slice_m_decisions.json): the pre-registered M1-M3 passed on seeds 60-69, so the default is
# temperature behind the calibration-set gate. It kept 100% of temperature's NLL gain in the 6 cells with
# something to fix and never raised NLL vs none; where it closed it gave up small gains (digits/logistic +0.0034
# NLL vs plain temperature). 'temperature' stays available.
# Slice N (results/slice_n_decisions.json): head to head vs plain temperature on fresh seeds 70-79, with eps* = 0
# chosen on slice M's seeds, N1-N3 passed (mean NLL -0.00004 vs temperature, worst cell +0.0007), so the default
# stays gated and GatedTemperature's default eps drops from 0.002 to 0. The margin is noise-sized.
RECOMMENDED_MULTICLASS_MAP = "gated_temperature"


def fit_multiclass_map(p_cal, y_cal, method: str = RECOMMENDED_MULTICLASS_MAP):
    """Fit a post-hoc multiclass map on calibration rows; ``method`` in {'temperature', 'gated_temperature', 'vector', 'dirichlet', 'none'}.

    The default is the slice-G recommendation. ``'none'`` returns an object whose ``transform`` is
    the identity, so callers can switch calibration off without branching.
    """
    if method == "temperature":
        return MulticlassTemperature().fit(p_cal, y_cal)
    if method == "vector":
        return VectorScaling().fit(p_cal, y_cal)
    if method == "dirichlet":
        return DirichletScaling().fit(p_cal, y_cal)
    if method == "gated_temperature":
        return GatedTemperature().fit(p_cal, y_cal)
    if method == "none":
        _check(y_cal, p_cal)
        return _Identity()
    raise ValueError("method must be 'temperature', 'gated_temperature', 'vector', 'dirichlet' or 'none'")


class _Identity:
    def transform(self, p) -> np.ndarray:
        return np.asarray(p, dtype=float)


class LogitTemperature:
    """softmax(z / T) on raw logits ``z``, T > 0 fitted by NLL on calibration rows (slice L).

    :class:`MulticlassTemperature` works on probabilities and takes ``log p`` clipped at ``log(1e-12)``.
    Without the clip the two are the same map, because ``log softmax(z) = z - logsumexp(z)`` and the
    softmax ignores a per-row constant. They differ only on rows where some class probability
    underflows the clip, which happens with over-confident neural nets. This class skips the round
    trip through probabilities when the model exposes its logits.
    """

    def __init__(self) -> None:
        self.T_: float | None = None

    def fit(self, z, y):
        z = np.asarray(z, dtype=float)
        y = np.asarray(y, dtype=int)
        if z.ndim != 2 or y.shape != (z.shape[0],) or not np.isfinite(z).all():
            raise ValueError("need finite logits of shape (n, k) and labels of shape (n,)")
        if y.min() < 0 or y.max() >= z.shape[1]:
            raise ValueError("labels must index the logit columns")
        idx = np.arange(y.size)

        def f(theta):
            t = np.exp(theta[0])
            ls = log_softmax(z / t, axis=1)
            q = np.exp(ls)
            g = np.mean(z[idx, y] - np.sum(q * z, axis=1)) / t
            return -ls[idx, y].mean(), np.array([g])

        r = minimize(f, x0=np.zeros(1), jac=True, method="L-BFGS-B", bounds=[(-5.0, 5.0)])
        self.T_ = float(np.exp(r.x[0]))
        return self

    def transform(self, z) -> np.ndarray:
        if self.T_ is None:
            raise RuntimeError("fit first")
        return np.exp(log_softmax(np.asarray(z, dtype=float) / self.T_, axis=1))

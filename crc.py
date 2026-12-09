"""Core methods (Sukriti: CRC + Mondrian; Anupriya: baselines + weighted CRC).

Notation follows the problem statement:
    C_lambda(x) = {u : p_u(x) >= 1 - lambda},  lambda in [0, 1] (grid of B+1 values)
    loss l(lambda) = 1 - |C_lambda ∩ Y| / |Y|   (false-negative rate, non-increasing, bounded by 1)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

LAM = None  # filled by curves()


def curves(fg_hist, all_hist, true_area):
    """Return lambda grid, loss matrix L[N, B+1] and predicted-area matrix A[N, B+1].
    Column j <=> lambda_j = j/B <=> threshold t = 1 - j/B: pixels in bins >= B-j are kept."""
    B = fg_hist.shape[1]
    # cumulative counts from the top bin downwards, with a leading 0 column (lambda = 0 keeps nothing)
    cov_fg = np.concatenate([np.zeros((len(fg_hist), 1)), np.cumsum(fg_hist[:, ::-1], 1)], 1)
    cov_all = np.concatenate([np.zeros((len(all_hist), 1)), np.cumsum(all_hist[:, ::-1], 1)], 1)
    ta = np.maximum(true_area, 1)[:, None]
    L = np.where(true_area[:, None] > 0, 1.0 - cov_fg / ta, 0.0)
    lam = np.arange(B + 1) / B
    return lam, L, cov_all


# ---------------------------------------------------------------- conformal risk control
def crc_lambda(L_cal, alpha, Bmax=1.0):
    """Theorem 1 (Angelopoulos et al., ICLR 2024):
    lambda_hat = inf{ lambda : n/(n+1) * R_hat(lambda) + Bmax/(n+1) <= alpha }."""
    n = len(L_cal)
    R = L_cal.mean(0)
    ok = np.where(n / (n + 1) * R + Bmax / (n + 1) <= alpha)[0]
    return ok[0] if len(ok) else L_cal.shape[1] - 1  # index into lambda grid


def mondrian_strata(feat_area, cuts):
    """Assign each image to a size stratum using PREDICTED area (true area is unknown at test time)."""
    return np.digitize(feat_area, cuts)


def mondrian_lambda(L_cal, s_cal, K, alpha):
    """Lemma (size-stratified CRC): run CRC separately inside each stratum k.
    Conditional risk in stratum k is <= alpha, and >= alpha - 2/(n_k+1)."""
    return np.array([crc_lambda(L_cal[s_cal == k], alpha) if (s_cal == k).sum() > 0 else L_cal.shape[1] - 1
                     for k in range(K)])


def weighted_crc_lambda(L_cal, w_cal, w_test, alpha, Bmax=1.0):
    """Covariate-shift CRC (Tibshirani et al. 2019 weighting applied to CRC).
    For each test point: lambda_hat(x) = inf{lambda : (sum_i w_i l_i(lambda) + w(x) Bmax) / (sum_i w_i + w(x)) <= alpha}."""
    wsum = w_cal.sum()
    wR = w_cal @ L_cal  # [B+1]
    out = np.empty(len(w_test), int)
    for t, wt in enumerate(w_test):
        crit = (wR + wt * Bmax) / (wsum + wt)
        ok = np.where(crit <= alpha)[0]
        out[t] = ok[0] if len(ok) else L_cal.shape[1] - 1
    return out


def domain_weights(f_cal, f_test):
    """Estimate w(x) = dP_test/dP_cal with a logistic-regression domain classifier."""
    X = np.vstack([f_cal, f_test]); y = np.r_[np.zeros(len(f_cal)), np.ones(len(f_test))]
    mu, sd = X.mean(0), X.std(0) + 1e-8
    clf = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, y)
    def w(f):
        p = np.clip(clf.predict_proba((f - mu) / sd)[:, 1], 1e-4, 1 - 1e-4)
        return p / (1 - p) * len(f_cal) / len(f_test)
    return w(f_cal), w(f_test)


# ---------------------------------------------------------------- baselines
def idx_of_threshold(t, B):
    """Grid index for 'keep pixels with p >= t'."""
    return int(np.clip(round((1 - t) * B), 0, B))


def ltt_lambda(L_cal, alpha, delta=0.1):
    """Learn-then-Test with Hoeffding p-values and fixed-sequence testing from the
    safest lambda (=1) downwards; returns the smallest lambda certified (risk<=alpha w.p. 1-delta)."""
    n = len(L_cal); R = L_cal.mean(0)
    pvals = np.exp(-2 * n * np.clip(alpha - R, 0, None) ** 2)
    best = L_cal.shape[1] - 1
    for j in range(L_cal.shape[1] - 1, -1, -1):
        if pvals[j] <= delta:
            best = j
        else:
            break
    return best


def platt_threshold(fg_hist_cal, all_hist_cal):
    """Platt scaling of pixel probabilities (sigmoid(a*logit(p)+b)) fitted on calibration
    pixels, then thresholded at 0.5. Returns the equivalent raw-probability threshold."""
    B = fg_hist_cal.shape[1]
    c = (np.arange(B) + 0.5) / B
    z = np.log(c / (1 - c))
    pos = fg_hist_cal.sum(0).astype(float); neg = all_hist_cal.sum(0) - pos
    keep = (pos + neg) > 0
    X = np.r_[z[keep], z[keep]][:, None]; y = np.r_[np.ones(keep.sum()), np.zeros(keep.sum())]
    sw = np.r_[pos[keep], neg[keep]]
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(X, y, sample_weight=sw)
    a, b = lr.coef_[0, 0], lr.intercept_[0]
    zstar = -b / a
    return 1 / (1 + np.exp(-zstar))

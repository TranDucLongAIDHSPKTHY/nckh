"""Paired per-user tests: sign-flip (sign permutation), bootstrap confidence interval, Holm correction."""

import numpy as np


def sign_flip_pvalue(differences, permutations=10000, seed=2026):
    """H0: mean difference = 0 (difference distribution symmetric around 0). Two-sided; +1 correction
    (Phipson & Smyth)."""
    diff = np.asarray(differences, dtype=np.float64)
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, permutations, 1000):
        size = min(1000, permutations - start)
        signs = rng.choice((-1.0, 1.0), size=(size, diff.shape[0]))
        count += int((np.abs(signs @ diff / diff.shape[0]) >= observed - 1e-15).sum())
    return (count + 1) / (permutations + 1)


def bootstrap_ci(differences, resamples=10000, confidence=0.95, seed=2026):
    diff = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 500):
        size = min(500, resamples - start)
        index = rng.integers(0, diff.shape[0], size=(size, diff.shape[0]))
        means[start:start + size] = diff[index].mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def holm(pvalues):
    """Holm–Bonferroni adjusted p-values (input order kept)."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted

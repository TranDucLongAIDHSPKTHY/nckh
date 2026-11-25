"""The four item-vector transforms of the design (main arm and the 2×2 direction × magnitude design). For every
transform, w = 0 returns EXACTLY the original vectors.

    additive      e' = (1 − w)·e + w·t,  t = m·t̂                    (items with a target; main arm of the proposal)
    d11           e' = e·((1 − w) + w·m/‖e‖)                         (changes the norm, keeps the direction; items in `scope`)
    direction     e' = ‖e‖·normalize((1 − w)·ê + w·t̂)                (changes the direction, keeps the norm; items in `scope`)
    direction_d11 direction(d11(e, w_d11), w)                        (w_d11 chosen beforehand by the rule in the d11 arm)
"""

import numpy as np

EPSILON = 1e-12


def _copy(vectors):
    return np.array(vectors, dtype=np.float64, copy=True)


def additive(item_vectors, unit_targets, has, magnitude, weight):
    result = _copy(item_vectors)
    if weight == 0:
        return result
    rows = np.asarray(has, dtype=bool)
    result[rows] = (1.0 - weight) * result[rows] + weight * magnitude * unit_targets[rows]
    return result


def d11(item_vectors, scope, magnitude, weight):
    result = _copy(item_vectors)
    if weight == 0:
        return result
    norms = np.linalg.norm(result, axis=1)
    rows = np.asarray(scope, dtype=bool) & (norms > EPSILON)
    factor = (1.0 - weight) + weight * magnitude / norms[rows]
    result[rows] *= factor[:, None]
    return result


def direction(item_vectors, unit_targets, scope, weight):
    result = _copy(item_vectors)
    if weight == 0:
        return result
    norms = np.linalg.norm(result, axis=1)
    rows = np.asarray(scope, dtype=bool) & (norms > EPSILON)
    unit = result[rows] / norms[rows, None]
    mixed = (1.0 - weight) * unit + weight * unit_targets[rows]
    mixed_norm = np.linalg.norm(mixed, axis=1)
    ok = mixed_norm > EPSILON
    new = result[rows]
    new[ok] = norms[rows][ok, None] * mixed[ok] / mixed_norm[ok, None]
    result[rows] = new
    return result

"""Group prototypes and target vectors t_i (protocol G2) for every label source: taxonomy, shuffled labels, K-means,
root, leaf + parent.

- Prototype of group g = mean vector of the items labelled g AND with >= 1 train interaction (each item counts once).
- t_i = m · p_{g(i)} / ‖p_{g(i)}‖, where m = median norm of the vectors of items with train interactions in the base
  checkpoint.
- Combined source (leaf + parent): t_i = m · normalize(t̂_leaf + t̂_parent) – renormalised to exactly norm m.
- Items without a valid label, in a group with no train item, or with a near-zero prototype have no target (they keep
  their original vector).
Prototypes are always computed on the vectors of the BASE checkpoint (also in the direction arm after D11).
"""

import numpy as np

EPSILON = 1e-12


def median_train_norm(item_vectors, train_degree):
    norms = np.linalg.norm(np.asarray(item_vectors, dtype=np.float64), axis=1)
    return float(np.median(norms[np.asarray(train_degree) > 0]))


def group_prototypes(item_vectors, labels, train_degree, num_groups=None):
    """Returns (prototypes [G x d], support [G])."""
    vectors = np.asarray(item_vectors, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    num_groups = int(num_groups if num_groups is not None else (labels.max() + 1 if np.any(labels >= 0) else 0))
    members = (labels >= 0) & (np.asarray(train_degree) > 0)
    support = np.bincount(labels[members], minlength=num_groups).astype(np.int64)
    sums = np.zeros((num_groups, vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, labels[members], vectors[members])
    prototypes = np.zeros_like(sums)
    active = support > 0
    prototypes[active] = sums[active] / support[active, None]
    return prototypes, support


def unit_targets(item_vectors, labels, train_degree, num_groups=None):
    """Unit target directions t̂_i [I x d] and the mask has [I] for a single label source."""
    prototypes, support = group_prototypes(item_vectors, labels, train_degree, num_groups)
    norms = np.linalg.norm(prototypes, axis=1)
    usable = (support > 0) & (norms > EPSILON)
    labels = np.asarray(labels, dtype=np.int64)
    has = labels >= 0
    has[has] = usable[labels[has]]
    directions = np.zeros((labels.shape[0], prototypes.shape[1]), dtype=np.float64)
    unit = np.zeros_like(prototypes)
    unit[usable] = prototypes[usable] / norms[usable, None]
    directions[has] = unit[labels[has]]
    return directions, has


def combine_units(unit_a, has_a, unit_b, has_b):
    """Combined source: normalize(t̂_a + t̂_b) for items with both targets."""
    has = has_a & has_b
    summed = unit_a + unit_b
    norms = np.linalg.norm(summed, axis=1)
    has &= norms > EPSILON
    directions = np.zeros_like(summed)
    directions[has] = summed[has] / norms[has, None]
    return directions, has


def source_targets(item_vectors, train_degree, spec):
    """spec: {"labels": int [I]} or {"combine": [labels_a, labels_b]}. Returns (t̂ [I x d], has [I])."""
    if "combine" in spec:
        unit_a, has_a = unit_targets(item_vectors, spec["combine"][0], train_degree)
        unit_b, has_b = unit_targets(item_vectors, spec["combine"][1], train_degree)
        return combine_units(unit_a, has_a, unit_b, has_b)
    return unit_targets(item_vectors, spec["labels"], train_degree)

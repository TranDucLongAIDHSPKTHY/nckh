"""Label-source generators: real taxonomy, shuffled labels (group sizes kept), K-means with the same number of groups,
root, and the leaf + parent source.

Each control rules out a different explanation of a taxonomy gain:
- shuffled labels: the part due to semantics (number of groups, size of every group and the set of valid items kept);
- K-means (fitted on the frozen vectors of the checkpoint itself): the part due to behaviour-based grouping (it stands
  for the prototype idea of NCL; it is not NCL);
- root (one group = every valid item): the smoothing effect;
- D11 (taxsem/taxprior/transforms.py): the part due to the vector norm.
Leaf + parent source: shuffle the leaf labels, then derive the parents from the real tree (sizes at both levels and the
nesting are kept); K-means with k_leaf and K-means with k_parent, same seed.
"""

import numpy as np


def shuffle_labels(labels, seed):
    """Random permutation (np.random.default_rng(seed)) of the labels among valid items; items labelled -1 keep -1."""
    labels = np.asarray(labels, dtype=np.int64)
    result = labels.copy()
    valid = np.flatnonzero(labels >= 0)
    result[valid] = labels[valid][np.random.default_rng(int(seed)).permutation(len(valid))]
    return result


def derived_parent(leaf_labels, leaf_to_parent):
    """Parent labels derived from (real or shuffled) leaf labels through the real tree."""
    leaf_labels = np.asarray(leaf_labels, dtype=np.int64)
    result = np.full(leaf_labels.shape[0], -1, dtype=np.int64)
    valid = leaf_labels >= 0
    result[valid] = np.asarray(leaf_to_parent, dtype=np.int64)[leaf_labels[valid]]
    return result


def kmeans_labels(item_vectors, labels, train_degree, num_groups, seed, n_init=3, max_iter=300, return_inertia=False):
    """Fit centroids on valid items with train interactions; assign EVERY valid item to its nearest centroid;
    items labelled -1 keep -1."""
    from sklearn.cluster import KMeans
    vectors = np.asarray(item_vectors, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    valid = labels >= 0
    fit_rows = valid & (np.asarray(train_degree) > 0)
    model = KMeans(n_clusters=int(num_groups), n_init=int(n_init), max_iter=int(max_iter), random_state=int(seed))
    model.fit(vectors[fit_rows])
    result = np.full(labels.shape[0], -1, dtype=np.int64)
    result[valid] = model.predict(vectors[valid]).astype(np.int64)
    return (result, float(model.inertia_)) if return_inertia else result


def group_sizes(labels, num_groups):
    labels = np.asarray(labels, dtype=np.int64)
    return np.bincount(labels[labels >= 0], minlength=int(num_groups))


def num_groups(labels):
    labels = np.asarray(labels, dtype=np.int64)
    return int(len(np.unique(labels[labels >= 0])))


def kmeans_settings(controls):
    """[(n_init, is_sensitivity)] from the configuration: the main n_init first, then the sensitivity values."""
    primary = int(controls.get("kmeans_n_init", 3))
    return [(primary, False)] + [(int(n), True) for n in controls.get("kmeans_n_init_sensitivity", []) if int(n) != primary]


def kmeans_source_name(seed, n_init, sensitivity):
    return "kmeans_n{}_s{}".format(n_init, seed) if sensitivity else "kmeans_s{}".format(seed)


def is_sensitivity_source(source):
    return source.startswith("kmeans_n")


def label_sources(taxonomy, item_vectors, train_degree, controls, kmeans_cache=None):
    """Every label source of one checkpoint: {(level, source_name): spec}; spec = {"labels"} or {"combine"}.

    level ∈ {leaf, level2, leaf_parent, root}; source_name ∈ {real, shuffle_s<k>, kmeans_s<k>, kmeans_n<n>_s<k>}
    (kmeans_n<n>_s<k>: n_init sensitivity). kmeans_cache: {(level, n_init, seed): labels} – K-means is the slowest part;
    it is produced in the controls step and loaded from disk so that validation and test use the same labels.
    """
    cache = kmeans_cache if kmeans_cache is not None else {}
    leaf = taxonomy["labels"]["leaf"]
    level2 = taxonomy["labels"]["level2"]
    leaf_to_parent = taxonomy["leaf_to_level2"]
    settings = kmeans_settings(controls)
    sources = {}
    for level, labels in (("leaf", leaf), ("level2", level2)):
        sources[(level, "real")] = {"labels": labels}
        for seed in controls["shuffle_seeds"]:
            sources[(level, "shuffle_s{}".format(seed))] = {"labels": shuffle_labels(labels, seed)}
        for n_init, sensitivity in settings:
            for seed in controls["kmeans_seeds"]:
                key = (level, n_init, seed)
                if key not in cache:
                    cache[key] = kmeans_labels(item_vectors, labels, train_degree, num_groups(labels), seed, n_init,
                                               controls.get("kmeans_max_iter", 300))
                sources[(level, kmeans_source_name(seed, n_init, sensitivity))] = {"labels": cache[key]}
    sources[("leaf_parent", "real")] = {"combine": [leaf, level2]}
    for seed in controls["shuffle_seeds"]:
        shuffled = shuffle_labels(leaf, seed)
        sources[("leaf_parent", "shuffle_s{}".format(seed))] = {"combine": [shuffled, derived_parent(shuffled, leaf_to_parent)]}
    for n_init, sensitivity in settings:
        for seed in controls["kmeans_seeds"]:
            sources[("leaf_parent", kmeans_source_name(seed, n_init, sensitivity))] = {
                "combine": [cache[("leaf", n_init, seed)], cache[("level2", n_init, seed)]]}
    sources[("root", "real")] = {"labels": taxonomy["labels"]["root"]}
    return sources

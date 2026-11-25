import numpy as np
import pytest

from taxsem.taxprior import controls, prototypes, selection, transforms


def setup(seed=0, items=60, dim=5):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(items, dim)) * rng.uniform(0.2, 3.0, size=(items, 1))
    labels = rng.integers(0, 4, size=items)
    labels[:5] = -1
    degree = rng.integers(0, 15, size=items)
    degree[5:8] = 0
    return vectors, labels, degree


def test_prototypes_use_only_labelled_train_items():
    vectors, labels, degree = setup()
    protos, support = prototypes.group_prototypes(vectors, labels, degree, 4)
    for g in range(4):
        members = (labels == g) & (degree > 0)
        assert support[g] == members.sum()
        np.testing.assert_allclose(protos[g], vectors[members].mean(0))


def test_weight_zero_returns_base_exactly():
    vectors, labels, degree = setup()
    unit, has = prototypes.unit_targets(vectors, labels, degree)
    m = prototypes.median_train_norm(vectors, degree)
    scope = degree > 0
    for result in (transforms.additive(vectors, unit, has, m, 0.0), transforms.d11(vectors, scope, m, 0.0),
                   transforms.direction(vectors, unit, scope & has, 0.0)):
        assert np.array_equal(result, vectors)


def test_additive_formula_and_invalid_items_unchanged():
    vectors, labels, degree = setup()
    unit, has = prototypes.unit_targets(vectors, labels, degree)
    m = prototypes.median_train_norm(vectors, degree)
    out = transforms.additive(vectors, unit, has, m, 0.3)
    np.testing.assert_allclose(out[has], 0.7 * vectors[has] + 0.3 * m * unit[has])
    assert np.array_equal(out[~has], vectors[~has])
    assert not has[:5].any()
    np.testing.assert_allclose(np.linalg.norm(unit[has], axis=1), 1.0)


def test_d11_keeps_direction_and_moves_norm_toward_median():
    vectors, _, degree = setup()
    m = prototypes.median_train_norm(vectors, degree)
    scope = degree > 0
    out = transforms.d11(vectors, scope, m, 0.4)
    norms, new = np.linalg.norm(vectors, axis=1), np.linalg.norm(out, axis=1)
    np.testing.assert_allclose(new[scope], 0.6 * norms[scope] + 0.4 * m)
    np.testing.assert_allclose(out[scope] / new[scope, None], vectors[scope] / norms[scope, None])
    assert np.array_equal(out[~scope], vectors[~scope])


def test_direction_keeps_norm():
    vectors, labels, degree = setup()
    unit, has = prototypes.unit_targets(vectors, labels, degree)
    scope = (degree >= 1) & (degree <= 10) & has
    out = transforms.direction(vectors, unit, scope, 0.5)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), np.linalg.norm(vectors, axis=1))
    assert np.array_equal(out[~scope], vectors[~scope])
    full = transforms.direction(vectors, unit, scope, 1.0)
    np.testing.assert_allclose(full[scope] / np.linalg.norm(full[scope], axis=1, keepdims=True), unit[scope], atol=1e-12)


def test_combined_source_renormalised():
    vectors, labels, degree = setup()
    parent = labels // 2
    parent[labels < 0] = -1
    unit, has = prototypes.source_targets(vectors, degree, {"combine": [labels, parent]})
    np.testing.assert_allclose(np.linalg.norm(unit[has], axis=1), 1.0)
    ua, _ = prototypes.unit_targets(vectors, labels, degree)
    ub, _ = prototypes.unit_targets(vectors, parent, degree)
    expected = (ua + ub)[has]
    np.testing.assert_allclose(unit[has], expected / np.linalg.norm(expected, axis=1, keepdims=True))


def test_shuffle_and_derived_parent_preserve_structure():
    labels = np.array([-1, 0, 0, 1, 1, 1, 2, 2, 3, -1, 3, 3])
    leaf_to_parent = np.array([0, 0, 1, 1])
    for seed in range(5):
        s = controls.shuffle_labels(labels, seed)
        assert np.array_equal(s < 0, labels < 0)
        assert np.array_equal(controls.group_sizes(s, 4), controls.group_sizes(labels, 4))
        parent = controls.derived_parent(s, leaf_to_parent)
        assert np.array_equal(controls.group_sizes(parent, 2),
                              controls.group_sizes(controls.derived_parent(labels, leaf_to_parent), 2))


def test_kmeans_assigns_every_valid_item():
    vectors, labels, degree = setup()
    k = controls.kmeans_labels(vectors, labels, degree, 4, seed=0, n_init=2)
    assert np.array_equal(k >= 0, labels >= 0)
    assert controls.num_groups(k) <= 4


def test_label_sources_count():
    vectors, labels, degree = setup()
    parent = np.where(labels >= 0, labels // 2, -1)
    tax = {"labels": {"leaf": labels, "level2": parent, "root": np.where(labels >= 0, 0, -1)},
           "leaf_to_level2": np.array([0, 0, 1, 1])}
    cfg = {"shuffle_seeds": [0, 1, 2, 3, 4], "kmeans_seeds": [0, 1, 2], "kmeans_n_init": 3}
    sources = controls.label_sources(tax, vectors, degree, cfg)
    assert len(sources) == 28
    cfg["kmeans_n_init_sensitivity"] = [1, 2]
    sources = controls.label_sources(tax, vectors, degree, cfg)
    assert len(sources) == 46
    sensitivity = [k for k in sources if controls.is_sensitivity_source(k[1])]
    assert len(sensitivity) == 18 and {k[0] for k in sensitivity} == {"leaf", "level2", "leaf_parent"}


def test_kmeans_inertia_nonincreasing_in_n_init():
    vectors, labels, degree = setup(seed=3, items=200)
    values = [controls.kmeans_labels(vectors, labels, degree, 4, seed=7, n_init=n, return_inertia=True)[1]
              for n in (1, 2, 3)]
    assert values[0] >= values[1] >= values[2]


SEL = {"constraint": {"metric": "recall", "k": 20, "group": "overall"},
       "objective": {"metric": "recall", "k": 20, "group": "long_tail_1_10"}}


def row(w, overall, lt):
    return {"w": w, "R20_overall": overall, "R20_long_tail_1_10": lt}


def test_selection_rule():
    base = row(0.0, 0.100, 0.010)
    rows = [row(0.1, 0.0996, 0.012), row(0.2, 0.0990, 0.020), row(0.3, 0.0996, 0.012)]
    assert selection.select(rows, base, 0.995, SEL["constraint"], SEL["objective"])["w"] == 0.1   # tie → smaller w
    assert selection.select(rows, base, 0.98, SEL["constraint"], SEL["objective"])["w"] == 0.2
    worse = [row(0.1, 0.090, 0.050)]
    assert selection.select(worse, base, 0.995, SEL["constraint"], SEL["objective"])["w"] == 0.0  # falls back to the base model
    zero = row(0.0, 0.101, 0.030)   # D11 alone (the direction_d11 arm)
    pick = selection.select([row(0.1, 0.1, 0.025)], base, 0.995, SEL["constraint"], SEL["objective"], zero)
    assert pick["w"] == 0.0 and pick["R20_long_tail_1_10"] == 0.030


def test_selection_threshold_inclusive():
    base = row(0.0, 0.2, 0.01)
    rows = [row(0.1, 0.995 * 0.2, 0.02)]
    assert selection.select(rows, base, 0.995, SEL["constraint"], SEL["objective"])["w"] == pytest.approx(0.1)

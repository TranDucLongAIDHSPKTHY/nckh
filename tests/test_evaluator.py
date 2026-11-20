"""Check the fast evaluator against a pure-Python reference implementation (full stable sort, per-user metrics)."""

import math

import numpy as np
import pytest

from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator, tie_break_permutation
from taxsem.protocol import testlock

GROUPS = {"near_cold_1_5": [1, 5], "long_tail_1_10": [1, 10], "warm_gt10": [11, None]}


def reference_rankings(dataset, split, user_vectors, item_vectors, k, seed):
    """Reference implementation: -inf for excluded items, permute the columns, stable descending sort."""
    exclude = dataset.exclusion(split)
    targets = dataset.matrices[split]
    perm = tie_break_permutation(dataset.num_items, seed)
    rankings = {}
    for user in np.flatnonzero(np.diff(targets.indptr) > 0):
        scores = (user_vectors[user] @ item_vectors.T).astype(np.float32)
        scores[exclude[user].indices] = -np.inf
        reordered = scores[perm]
        order = np.argsort(-reordered, kind="stable")
        rankings[int(user)] = perm[order[:k]].tolist()
    return rankings


def reference_recall(ranking, positives, k):
    positives = set(positives)
    return sum(item in positives for item in ranking[:k]) / float(len(positives))


def reference_ndcg(ranking, positives, k):
    positives = set(positives)
    dcg = sum(1.0 / math.log2(r + 2) for r, item in enumerate(ranking[:k]) if item in positives)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(positives), k)))
    return dcg / idcg if idcg else 0.0


def synthetic(seed=0, users=60, items=120, dim=4, ties=True):
    rng = np.random.default_rng(seed)
    parts = {s: ([], []) for s in ("train", "validation", "test")}
    for u in range(users):
        chosen = rng.choice(items, size=rng.integers(8, 30), replace=False)
        n = len(chosen)
        cut1, cut2 = int(0.7 * n), int(0.8 * n)
        for split, chunk in (("train", chosen[:cut1]), ("validation", chosen[cut1:cut2]), ("test", chosen[cut2:])):
            parts[split][0].extend([u] * len(chunk))
            parts[split][1].extend(chunk.tolist())
    parts = {s: (np.asarray(a, np.int64), np.asarray(b, np.int64)) for s, (a, b) in parts.items()}
    data = Dataset.from_arrays("toy", users, items, parts, GROUPS)
    user_vectors = rng.normal(size=(users, dim))
    item_vectors = rng.normal(size=(items, dim))
    if ties:
        # many items share a vector to create score ties, including ties at the top-K boundary
        item_vectors[::3] = item_vectors[0]
        # multiples of 0.25: dot products are exact in float32 (numpy and torch give the same ties)
        item_vectors = np.round(item_vectors * 4) / 4
        user_vectors = np.round(user_vectors * 4) / 4
    return data, user_vectors.astype(np.float32), item_vectors.astype(np.float32)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("split", ["validation", "test"])
def test_matches_reference_implementation(ties, split):
    data, users, items = synthetic(ties=ties)
    with testlock._unit_test_override():
        evaluator = Evaluator(data, split, ks=(10, 20), tiebreak_seed=12345, device="cpu", batch_size=7)
        result = evaluator.evaluate(users, items, keep_per_user=True)
    rankings = reference_rankings(data, split, users, items, 20, 12345)
    targets = data.matrices[split]
    for group, mask in data.group_masks.items():
        per_user = []
        for user, ranking in rankings.items():
            positives = [i for i in targets[user].indices if mask[i]]
            if positives:
                per_user.append((reference_recall(ranking, positives, 20), reference_ndcg(ranking, positives, 10),
                                 reference_recall(ranking, positives, 10), reference_ndcg(ranking, positives, 20)))
        if not per_user:
            assert result[group]["users"] == 0
            continue
        expected = np.mean(per_user, axis=0)
        got = [result[group]["recall@20"], result[group]["ndcg@10"], result[group]["recall@10"], result[group]["ndcg@20"]]
        assert result[group]["users"] == len(per_user)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


def test_test_split_is_locked():
    data, users, items = synthetic()
    with pytest.raises(testlock.TestSplitLocked):
        Evaluator(data, "test", device="cpu")


def test_hand_example():
    """Hand example: targets {A, B}, top-3 = [X, A, B] → Recall@3 = 1, NDCG@3 ≈ 0.6934."""
    parts = {"train": (np.array([0, 0], np.int64), np.array([4, 5], np.int64)),
             "validation": (np.array([0, 0], np.int64), np.array([1, 2], np.int64))}
    data = Dataset.from_arrays("hand", 1, 6, parts, GROUPS)
    users = np.array([[1.0]], np.float32)
    items = np.array([[0.1], [0.9], [0.8], [1.0], [5.0], [5.0]], np.float32)  # X = item 3
    result = Evaluator(data, "validation", ks=(3,), device="cpu").evaluate(users, items)
    assert result["overall"]["recall@3"] == pytest.approx(1.0)
    assert result["overall"]["ndcg@3"] == pytest.approx(0.6934, abs=1e-4)

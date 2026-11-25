import numpy as np

from taxsem.data import interactions, metadata, taxonomy


def test_k_core_iterates_until_stable():
    pairs = {(u, i) for u in range(5) for i in range(5)} | {("x", 0), ("x", 1), (0, "y")}
    core, stats = interactions.iterative_k_core(pairs, 5)
    assert core == {(u, i) for u in range(5) for i in range(5)}
    assert stats["rounds"] >= 2


RATIOS = {"train": 0.7, "validation": 0.1, "test": 0.2}


def test_per_user_split_partition_sizes_and_determinism():
    rng = np.random.default_rng(0)
    pairs = {(u, int(i)) for u in range(50) for i in rng.choice(200, size=int(rng.integers(3, 40)), replace=False)}
    a = interactions.per_user_split(pairs, 2026, RATIOS)
    b = interactions.per_user_split(pairs, 2026, RATIOS)
    assert a == b
    train, validation, test = a
    assert not (train & validation or train & test or validation & test)
    assert train | validation | test == pairs
    for user in range(50):
        n = sum(1 for u, _ in pairs if u == user)
        assert sum(1 for u, _ in test if u == user) == max(1, int(0.2 * n))          # floors, at least one
        assert sum(1 for u, _ in validation if u == user) == max(1, int(0.1 * n))
        assert sum(1 for u, _ in train if u == user) == n - max(1, int(0.2 * n)) - max(1, int(0.1 * n))
    assert interactions.split_counts(3, RATIOS) == (1, 1, 1) and interactions.split_counts(19, RATIOS) == (15, 1, 3)
    assert interactions.split_counts(10, RATIOS) == (7, 1, 2)


def test_per_user_split_follows_the_rule_user_by_user():
    """Each user has its own generator default_rng([seed, user]) over its items in ascending order: the first test-size
    positions of the permutation are test, the next validation-size validation. Removing a user changes no other user."""
    pairs = {(u, i) for u in range(6) for i in range(3 * u + 3, 3 * u + 3 + 7 + u)}
    train, validation, test = interactions.per_user_split(pairs, 42, RATIOS)
    for user in range(6):
        items = sorted(i for u, i in pairs if u == user)
        order = np.random.default_rng([42, user]).permutation(len(items))
        n_test, n_val = max(1, int(0.2 * len(items))), max(1, int(0.1 * len(items)))
        assert {i for u, i in test if u == user} == {items[k] for k in order[:n_test]}
        assert {i for u, i in validation if u == user} == {items[k] for k in order[n_test:n_test + n_val]}
    fewer = interactions.per_user_split({p for p in pairs if p[0] != 2}, 42, RATIOS)
    assert fewer[2] == {p for p in test if p[0] != 2}


def test_small_users_are_dropped_before_the_ids_are_assigned():
    pairs = {("b", "x"), ("b", "y"), ("a", "x"), ("a", "y"), ("a", "z"), ("c", "z"), ("c", "y"), ("c", "w")}
    kept, dropped = interactions.drop_small_users(pairs, 3)
    assert dropped == ["b"] and {u for u, _ in kept} == {"a", "c"}
    remapped, users, items = interactions.remap(kept)
    assert users == ["a", "c"] and items == ["w", "x", "y", "z"]      # ascending original ids (string sort)


def test_metadata_selection_rule_and_html_cleaning():
    assert metadata.clean_segment("</span></span></span>") is None
    assert metadata.clean_segment("Games &amp; More") == "Games & More"
    assert metadata.single_path(["Video Games", "PC", "Games", "</span></span></span>"], "Video Games") == [
        ["Video Games", "PC", "Games"]]
    # main_cat is used only when there is no path (no false roots)
    assert metadata.single_path(["Arts, Crafts & Sewing", "Painting"], "Amazon Home") == [["Arts, Crafts & Sewing", "Painting"]]
    assert metadata.single_path([], "Books") == [["Books"]]
    root_only = {"version": "2014", "depth": 1, "num_paths": 1, "paths": [["a"]]}
    early = {"version": "2018", "depth": 2, "num_paths": 1, "paths": [["a", "b"]]}
    deep = {"version": "2023", "depth": 4, "num_paths": 1, "paths": [["a", "b", "c", "d"]]}
    assert metadata.select_candidate([root_only, early, deep], "first_informative") == (early, "first_informative")
    assert metadata.select_candidate([root_only], "first_informative") == (root_only, "first_any_path")
    assert metadata.select_candidate([root_only, early, deep], "earliest_release")[0] is root_only
    assert metadata.select_candidate([root_only, early, deep], "deepest") == (deep, "deeper_taxonomy")
    same = {"version": "2018", "depth": 4, "num_paths": 1, "paths": [["a", "b", "x", "y"]]}
    assert metadata.select_candidate([same, deep], "deepest") == (deep, "newer_metadata")


def test_taxonomy_merge_rule_hand_example():
    # 12 items in leaf A>B>C (enough support), 3 items in A>B>D (rare, merged into A>B), 1 item with the root only,
    # 1 item with a foreign root, 2 items in A>E>F (rare, A>E is rare too -> invalid), 1 item without train
    # interactions in A>B>C.
    paths = ([[["A", "B", "C"]]] * 12 + [[["A", "B", "D"]]] * 3 + [[["A"]]] + [[["Z", "Q"]]] + [[["A", "E", "F"]]] * 2
             + [[["A", "B", "C"]]])
    degrees = np.array([1] * 19 + [0])
    result = taxonomy.build_taxonomy(paths, degrees, "A", threshold=10)
    names = result["names"]["leaf"]
    assert names == ["A > B", "A > B > C"]
    leaf_of = [names[i] if i >= 0 else None for i in result["leaf"]]
    assert leaf_of[:12] == ["A > B > C"] * 12 and leaf_of[12:15] == ["A > B"] * 3
    assert leaf_of[15] is None and leaf_of[16] is None and leaf_of[17:19] == [None, None]
    assert leaf_of[19] == "A > B > C"   # an item without train interactions still gets a label (it only does not count
    # towards support or prototypes)
    status = result["statistics"]["status_counts"]
    assert status["promoted"] == 3 and status["invalid_root_only"] == 1 and status["invalid_foreign_root"] == 1
    assert status["invalid_no_supported_ancestor"] == 2
    assert result["names"]["level2"] == ["A > B"]
    assert set(result["level2"][result["valid"]]) == {0}


def test_original_path_prefers_root_path_then_trims():
    assert taxonomy.original_path([["Kindle", "x"], ["Books", "y"]], "Books") == (["Books", "y"], None)
    assert taxonomy.original_path([["Amazon", "Books", "y"]], "Books") == (["Books", "y"], None)
    assert taxonomy.original_path([["Amazon", "y"]], "Books") == ([], "invalid_foreign_root")
    assert taxonomy.original_path([], "Books") == ([], "metadata_missing")

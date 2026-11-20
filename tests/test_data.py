import numpy as np

from taxsem.data import interactions, metadata, taxonomy


def test_k_core_iterates_until_stable():
    pairs = {(u, i) for u in range(5) for i in range(5)} | {("x", 0), ("x", 1), (0, "y")}
    core, stats = interactions.iterative_k_core(pairs, 5)
    assert core == {(u, i) for u in range(5) for i in range(5)}
    assert stats["rounds"] >= 2


def test_per_user_split_partition_ratios_and_determinism():
    rng = np.random.default_rng(0)
    pairs = {(u, int(i)) for u in range(50) for i in rng.choice(200, size=int(rng.integers(10, 40)), replace=False)}
    a = interactions.per_user_split(pairs, 42, {"train": 0.7, "validation": 0.1, "test": 0.2})
    b = interactions.per_user_split(pairs, 42, {"train": 0.7, "validation": 0.1, "test": 0.2})
    assert a == b
    train, validation, test = a
    assert not (train & validation or train & test or validation & test)
    assert train | validation | test == pairs
    for user in range(50):
        n = sum(1 for u, _ in pairs if u == user)
        assert sum(1 for u, _ in train if u == user) == round(0.7 * n)
        assert sum(1 for u, _ in validation if u == user) == round(0.1 * n)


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

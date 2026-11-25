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


def test_per_user_split_follows_the_companion_rule_user_by_user():
    """Each user has its own generator default_rng([seed, user]) over its items in ascending order: the first test-size
    positions of the permutation are test, the next validation-size validation. Removing a user changes no other user."""
    pairs = {(u, i) for u in range(6) for i in range(3 * u + 3, 3 * u + 3 + 7 + u)}
    train, validation, test = interactions.per_user_split(pairs, 2026, RATIOS)
    for user in range(6):
        items = sorted(i for u, i in pairs if u == user)
        order = np.random.default_rng([2026, user]).permutation(len(items))
        n_test, n_val = max(1, int(0.2 * len(items))), max(1, int(0.1 * len(items)))
        assert {i for u, i in test if u == user} == {items[k] for k in order[:n_test]}
        assert {i for u, i in validation if u == user} == {items[k] for k in order[n_test:n_test + n_val]}
    fewer = interactions.per_user_split({p for p in pairs if p[0] != 2}, 2026, RATIOS)
    assert fewer[2] == {p for p in test if p[0] != 2}


def test_small_users_are_dropped_before_the_ids_are_assigned():
    pairs = {("b", "x"), ("b", "y"), ("a", "x"), ("a", "y"), ("a", "z"), ("c", "z"), ("c", "y"), ("c", "w")}
    kept, dropped = interactions.drop_small_users(pairs, 3)
    assert dropped == ["b"] and {u for u, _ in kept} == {"a", "c"}
    remapped, users, items = interactions.remap(kept)
    assert users == ["a", "c"] and items == ["w", "x", "y", "z"]      # ascending original ids (string sort)


def test_validation_halves():
    users = list(range(11)) + [3, 5]                                 # duplicates do not count twice
    selection, assessment = interactions.validation_halves(users, 2026)
    assert not selection & assessment and selection | assessment == set(range(11))
    assert len(selection) == 5 and len(assessment) == 6
    order = np.random.default_rng(2026).permutation(11)
    assert selection == set(order[:5].tolist())
    assert interactions.validation_halves(reversed(users), 2026) == (selection, assessment)


def test_companion_parts_keep_the_held_out_rows_out_and_halve_validation():
    import pytest
    from taxsem.data import prepare
    rng = np.random.default_rng(1)
    pairs = {(u, int(i)) for u in range(40) for i in rng.choice(60, size=int(rng.integers(5, 20)), replace=False)}
    train, validation, test = interactions.per_user_split(pairs, 2026, RATIOS)
    spec = {"evaluation_split": "companion_validation_halves",
            "companion": {"interactions_sha256": interactions.companion_interactions_sha256(train, validation),
                          "held_out_rows": len(test), "held_out_sha256": "x", "halves_seed": 2026}}
    parts, info = prepare.companion_parts("toy", spec, train, validation, test)
    assert parts["train"] == train
    assert parts["validation"] | parts["test"] == validation and not parts["validation"] & parts["test"]
    assert not (parts["validation"] | parts["test"] | parts["train"]) & test          # the held-out rows are not used
    selection, assessment = interactions.validation_halves({u for u, _ in validation}, 2026)
    assert {u for u, _ in parts["validation"]} == selection and {u for u, _ in parts["test"]} == assessment
    assert info["companion_held_out_rows_not_used"] == len(test) and info["companion_interactions_identical"]
    wrong = dict(spec, companion=dict(spec["companion"], interactions_sha256="0" * 64))
    with pytest.raises(RuntimeError):
        prepare.companion_parts("toy", wrong, train, validation, test)


def test_companion_hash_is_the_hash_of_the_companion_file_format():
    import hashlib
    train, validation = {(1, 5), (0, 2)}, {(0, 7)}
    text = "user_id,item_id,split\n0,2,train\n0,7,val\n1,5,train\n"
    assert interactions.companion_interactions_sha256(train, validation) == hashlib.sha256(text.encode()).hexdigest()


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

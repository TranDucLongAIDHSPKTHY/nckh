"""Three-level taxonomy (leaf, level 2, root) from category paths; rare leaves are merged by the number of items with
TRAIN interactions (merge_t10).

Rules (merge_t10, declared in advance):
- The original path of an item = its path in the chosen metadata release (taxsem/data/metadata.py).
- The path must start with the root category of the dataset; if another root comes first but the root category appears
  further down, the path is cut from there; otherwise the item is invalid (invalid_foreign_root).
- Support of a node = number of items with >= 1 train interaction whose path goes through that node.
- A leaf with support < threshold is merged into its nearest ancestor of depth >= 2 with support >= threshold;
  if there is none, the item is invalid.
- Items with only the root label are invalid. Invalid items are still ranked and evaluated; they only do not build
  prototypes.
- Level 2 = the first two segments of the final leaf path; root = the first segment.
Only train data is used; validation and test are not.
"""

import collections

import numpy as np

STATUS = {"retained": 0, "promoted": 1, "invalid_root_only": 2, "invalid_no_supported_ancestor": 3,
          "metadata_missing": 4, "invalid_foreign_root": 5}
SEPARATOR = " > "


def original_path(paths, root_category):
    """Choose the path of an item. Returns (path as list[str] or [], error status or None).

    Order: the FIRST path that starts with the root category; otherwise the first path that contains the root category
    further down (cut from there); otherwise the item is invalid (invalid_foreign_root).
    """
    cleaned = [[str(p).strip() for p in path if str(p).strip()] for path in paths]
    cleaned = [path for path in cleaned if path]
    if not cleaned:
        return [], "metadata_missing"
    root = root_category.casefold()
    for path in cleaned:
        if path[0].casefold() == root:
            return [root_category] + path[1:], None
    for path in cleaned:
        folded = [p.casefold() for p in path]
        if root in folded:
            return [root_category] + path[folded.index(root) + 1:], None
    return [], "invalid_foreign_root"


def build_taxonomy(item_paths, train_degrees, root_category, threshold=10):
    """item_paths: candidate paths per item; train_degrees: int [I].

    Returns a dict: leaf, level2, root (int64 [I], -1 = invalid), valid (bool [I]), status (int8 [I]),
    names {level: list of names}, leaf_to_level2 (int64 [L]), statistics.
    """
    degrees = np.asarray(train_degrees, dtype=np.int64)
    num_items = len(item_paths)
    if degrees.shape[0] != num_items:
        raise ValueError("The number of items in the paths and in the train degrees differ")
    originals, status = [], []
    for paths in item_paths:
        path, problem = original_path(paths, root_category)
        originals.append(path)
        status.append(problem)
    support = collections.Counter()
    for item, path in enumerate(originals):
        if degrees[item] > 0 and path:
            for depth in range(1, len(path) + 1):
                support[tuple(path[:depth])] += 1
    final_names = []
    for item, path in enumerate(originals):
        if status[item] is not None:
            final_names.append(None)
            continue
        if len(path) == 1:
            status[item] = "invalid_root_only"
            final_names.append(None)
            continue
        if support[tuple(path)] >= threshold:
            status[item] = "retained"
            final_names.append(SEPARATOR.join(path))
            continue
        chosen = None
        for depth in range(len(path) - 1, 1, -1):
            if support[tuple(path[:depth])] >= threshold:
                chosen = path[:depth]
                break
        if chosen is None:
            status[item] = "invalid_no_supported_ancestor"
            final_names.append(None)
        else:
            status[item] = "promoted"
            final_names.append(SEPARATOR.join(chosen))
    leaf_names = sorted({name for name in final_names if name is not None})
    level2_names = sorted({SEPARATOR.join(name.split(SEPARATOR)[:2]) for name in leaf_names})
    leaf_index = {name: index for index, name in enumerate(leaf_names)}
    level2_index = {name: index for index, name in enumerate(level2_names)}
    leaf_to_level2 = np.array([level2_index[SEPARATOR.join(n.split(SEPARATOR)[:2])] for n in leaf_names], dtype=np.int64)
    leaf = np.array([leaf_index[n] if n is not None else -1 for n in final_names], dtype=np.int64)
    valid = leaf >= 0
    level2 = np.full(num_items, -1, dtype=np.int64)
    level2[valid] = leaf_to_level2[leaf[valid]]
    root = np.where(valid, 0, -1).astype(np.int64)
    status_codes = np.array([STATUS[s] for s in status], dtype=np.int8)
    train_valid = valid & (degrees > 0)
    leaf_train_support = np.bincount(leaf[train_valid], minlength=len(leaf_names))
    statistics = {
        "root_category": root_category, "threshold": int(threshold), "catalog_items": int(num_items),
        "valid_items": int(valid.sum()), "valid_train_items": int(train_valid.sum()),
        "coverage_percent": round(100.0 * valid.sum() / max(num_items, 1), 4),
        "train_items": int((degrees > 0).sum()),
        "coverage_train_percent": round(100.0 * train_valid.sum() / max(int((degrees > 0).sum()), 1), 4),
        "levels": {"leaf": len(leaf_names), "level2": len(level2_names), "root": 1},
        "status_counts": {name: int((status_codes == code).sum()) for name, code in STATUS.items()},
        "leaf_train_support": {"min": int(leaf_train_support.min()) if len(leaf_names) else 0,
                               "median": float(np.median(leaf_train_support)) if len(leaf_names) else 0.0,
                               "max": int(leaf_train_support.max()) if len(leaf_names) else 0},
        "validation_or_test_used": False,
    }
    return {"leaf": leaf, "level2": level2, "root": root, "valid": valid, "status": status_codes,
            "names": {"leaf": leaf_names, "level2": level2_names, "root": [root_category]},
            "leaf_to_level2": leaf_to_level2, "statistics": statistics}

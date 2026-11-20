"""Read raw interactions, iterative k-core filtering, contiguous id remapping and the per-user 70/10/20 split.

Split algorithm (declared in advance): users in ascending order, each user's items sorted ascending and shuffled with
ONE `random.Random(seed)` generator for the whole dataset; train = round(0.7 n), validation = round(0.1 n),
test = the remainder. After the k-core filter, user and item ids are remapped to be contiguous.
"""

import collections
import gzip
import json
import random
from pathlib import Path

import numpy as np


def read_lightgcn_file(path):
    """LightGCN-style file: one line `user item1 item2 ...` per user (remapped ids). Returns a set of (user, item)."""
    pairs = set()
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            values = line.split()
            if len(values) < 2:
                continue
            user = int(values[0])
            pairs.update((user, int(item)) for item in values[1:])
    return pairs


def read_id_list(path):
    """`org_id remap_id` file with a header line. Returns {remap_id: org_id}."""
    mapping = {}
    with Path(path).open("r", encoding="utf-8") as stream:
        header = stream.readline().split()
        if header[:2] != ["org_id", "remap_id"]:
            raise ValueError("Unexpected header in {}: {}".format(path, header))
        for line in stream:
            parts = line.split()
            if len(parts) >= 2:
                mapping[int(parts[-1])] = " ".join(parts[:-1])
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate org_id in {}".format(path))
    return mapping


def read_amazon_reviews(path):
    """Amazon 2018 review file (JSON lines, optionally .gz). Returns a set of (reviewerID, asin)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    pairs = set()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            user, item = record.get("reviewerID"), record.get("asin")
            if not user or not item:
                raise ValueError("Missing reviewerID/asin at {}:{}".format(path, line_number))
            pairs.add((str(user), str(item)))
    return pairs


def iterative_k_core(pairs, k):
    """Repeatedly drop users/items with fewer than k interactions until stable. Returns (kept pairs, statistics)."""
    current = set(pairs)
    rounds = 0
    while True:
        rounds += 1
        user_degree = collections.Counter(u for u, _ in current)
        item_degree = collections.Counter(i for _, i in current)
        kept = {(u, i) for u, i in current if user_degree[u] >= k and item_degree[i] >= k}
        if len(kept) == len(current):
            break
        current = kept
    users = {u for u, _ in current}
    items = {i for _, i in current}
    return current, {"k": int(k), "rounds": rounds, "input_pairs": len(pairs), "kept_pairs": len(current),
                     "users": len(users), "items": len(items)}


def remap(pairs, user_key=None, item_key=None):
    """Map users/items to 0..n-1 in the sort order of the original keys. Returns (new pairs, user ids, item ids)."""
    users = sorted({u for u, _ in pairs}, key=user_key)
    items = sorted({i for _, i in pairs}, key=item_key)
    user_index = {u: index for index, u in enumerate(users)}
    item_index = {i: index for index, i in enumerate(items)}
    return {(user_index[u], item_index[i]) for u, i in pairs}, users, items


def per_user_split(pairs, seed, ratios):
    """Per-user split. Returns (train, validation, test) as sets of (user, item)."""
    by_user = collections.defaultdict(list)
    for user, item in pairs:
        by_user[user].append(item)
    parts = {"train": set(), "validation": set(), "test": set()}
    rng = random.Random(int(seed))
    for user in sorted(by_user):
        items = sorted(by_user[user])
        rng.shuffle(items)
        degree = len(items)
        train_count = min(round(ratios["train"] * degree), degree)
        validation_count = min(round(ratios["validation"] * degree), degree - train_count)
        parts["train"].update((user, item) for item in items[:train_count])
        parts["validation"].update((user, item) for item in items[train_count:train_count + validation_count])
        parts["test"].update((user, item) for item in items[train_count + validation_count:])
    return parts["train"], parts["validation"], parts["test"]


def write_split_file(path, pairs, num_users):
    """One line `user item1 item2 ...` per user (items ascending); a user without items still gets a `user` line."""
    by_user = collections.defaultdict(list)
    for user, item in pairs:
        by_user[user].append(item)
    lines = []
    for user in range(num_users):
        items = sorted(by_user.get(user, []))
        lines.append(" ".join(str(v) for v in [user] + items))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_id_list(path, originals):
    lines = ["org_id remap_id"] + ["{} {}".format(org, index) for index, org in enumerate(originals)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def pairs_to_arrays(pairs):
    if not pairs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    array = np.asarray(sorted(pairs), dtype=np.int64)
    return array[:, 0].copy(), array[:, 1].copy()

"""Read raw interactions, iterative k-core filtering, contiguous id remapping and the per-user 70/10/20 split.

Split algorithm (declared in advance; the split of the companion study, reproduced exactly):
- users with fewer than 3 interactions are dropped, then users and items are numbered in ascending order of their
  original ids (string sort);
- every user has its own generator `numpy.random.default_rng([seed, user])`, so a change of one user never moves the
  split of another; it permutes the user's items, sorted by id;
- the first max(1, floor(0.2 n)) positions of the permutation are test, the next max(1, floor(0.1 n)) validation, the
  rest train (floors, never Python round()).
Validation halves (`validation_halves`): the validation users, sorted, permuted by `numpy.random.default_rng(seed)`; the
first half (floor) is the selection half, the rest the assessment half.
"""

import collections
import csv
import gzip
import hashlib
import io
import json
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


MINIMUM_USER_INTERACTIONS = 3


def drop_small_users(pairs, minimum=MINIMUM_USER_INTERACTIONS):
    """Drop the users with fewer than `minimum` interactions (before the ids are assigned). Returns (pairs, dropped)."""
    degree = collections.Counter(u for u, _ in pairs)
    dropped = sorted(u for u, d in degree.items() if d < minimum)
    small = set(dropped)
    return {(u, i) for u, i in pairs if u not in small}, dropped


def split_counts(n, ratios):
    """(train, validation, test) sizes of a user with n interactions: held-out parts floored, at least 1 each."""
    test = max(1, int(ratios["test"] * n))
    validation = max(1, int(ratios["validation"] * n))
    if n - test - validation < 1:
        raise ValueError("a user needs at least {} interactions".format(MINIMUM_USER_INTERACTIONS))
    return n - test - validation, validation, test


def per_user_split(pairs, seed, ratios):
    """Per-user split (module docstring). pairs: (user, item) with remapped integer ids. Returns (train, validation,
    test) as sets of (user, item)."""
    by_user = collections.defaultdict(list)
    for user, item in pairs:
        by_user[user].append(item)
    parts = {"train": set(), "validation": set(), "test": set()}
    for user in sorted(by_user):
        items = sorted(by_user[user])
        _, n_validation, n_test = split_counts(len(items), ratios)
        order = np.random.default_rng([int(seed), int(user)]).permutation(len(items))
        parts["test"].update((user, items[k]) for k in order[:n_test])
        parts["validation"].update((user, items[k]) for k in order[n_test:n_test + n_validation])
        parts["train"].update((user, items[k]) for k in order[n_test + n_validation:])
    return parts["train"], parts["validation"], parts["test"]


def validation_halves(users, seed):
    """Split the validation users into a selection half and an assessment half (module docstring). Returns two sets."""
    ids = np.array(sorted(int(u) for u in set(users)), dtype=np.int64)
    order = np.random.default_rng(int(seed)).permutation(len(ids))
    half = len(ids) // 2
    return set(ids[order[:half]].tolist()), set(ids[order[half:]].tolist())


def companion_interactions_sha256(train, validation):
    """SHA-256 of the train + validation rows written as the companion study writes its interactions.csv
    (header `user_id,item_id,split`, rows sorted, split `train` or `val`, LF line ends). Its held-out part is not
    included, so this hash checks the shared part of the split without the held-out rows ever being written."""
    rows = sorted([(u, i, "train") for u, i in train] + [(u, i, "val") for u, i in validation])
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("user_id", "item_id", "split"))
    writer.writerows(rows)
    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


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

"""Ranking evaluator: Recall@K and NDCG@K per item group, over the whole catalogue and within a group.

Evaluation rules (declared in advance):
- Candidates = the whole catalogue. Validation removes train positives; test removes train and validation positives.
- Score = <u, v_i>. Items are ranked by decreasing score; ties are broken by a fixed permutation
  `RandomState(tiebreak_seed).permutation(num_items)` (the item that comes first in it ranks first), shared by every
  method.
- A group (`near_cold_1_5`, `long_tail_1_10`, ...) only changes the target set (targets in the group), never the
  ranking. Users without a target in a group do not enter that group's mean. Group NDCG uses the IDCG of the group's
  own number of targets.
- Within-group ranking (`<group>_within`, for the groups of `within`; the primary endpoint of the companion study,
  `long_tail_within`): the candidates are only the items of the group (the same removals apply), ranked by the same
  scores and tie rule; the targets are the user's targets in the group. Same users and IDCG as the group.
- The test split is locked (taxsem/protocol/testlock.py).

Fast but exact implementation: take the top-(K+1) with torch.topk over the permuted columns and re-sort the top-K by
(decreasing score, increasing permutation position); rows with a tie at position K are stably sorted in full. The tests
in tests/test_evaluator.py compare it with a pure-Python reference implementation.
"""

import numpy as np
import torch

from taxsem import common, runtime
from taxsem.protocol import testlock

WITHIN_SUFFIX = "_within"


def within_name(group):
    return group + WITHIN_SUFFIX


def tie_break_permutation(num_items, seed):
    return np.random.RandomState(int(seed)).permutation(int(num_items))


def _csr_rows_to_index(matrix, rows):
    """(row index within the batch, column) pairs for the rows `rows` of a CSR matrix."""
    indptr = matrix.indptr
    starts, ends = indptr[rows], indptr[rows + 1]
    lengths = ends - starts
    batch_rows = np.repeat(np.arange(len(rows), dtype=np.int64), lengths)
    cols = np.concatenate([matrix.indices[s:e] for s, e in zip(starts, ends)]) if lengths.sum() else np.empty(0, np.int64)
    return batch_rows, cols.astype(np.int64)


def rank_top_k(scores, k, permutation_t, inverse_t):
    """scores: [B x I] (excluded items already set to -inf); returns the top-k item ids [B x k] with the tie rule above."""
    permuted = scores[:, permutation_t]                      # column j = item permutation[j]
    extra = min(k + 1, permuted.shape[1])
    values, positions = torch.topk(permuted, extra, dim=1, largest=True, sorted=True)
    # re-sort the top-(k+1): decreasing score, equal scores by increasing permutation position (stable)
    order = torch.argsort(positions, dim=1)
    values, positions = values.gather(1, order), positions.gather(1, order)
    order = torch.sort(values, dim=1, descending=True, stable=True).indices
    values, positions = values.gather(1, order), positions.gather(1, order)
    top = positions[:, :k]
    if extra > k:
        # topk does not guarantee which elements are chosen on a tie at the boundary: sort those rows in full, stably
        boundary = values[:, k - 1] == values[:, k]
        if bool(boundary.any()):
            rows = torch.nonzero(boundary).reshape(-1)
            full = torch.sort(permuted[rows], dim=1, descending=True, stable=True).indices[:, :k]
            top = top.clone()
            top[rows] = full
    return permutation_t[top]


class Evaluator:
    """Evaluates user/item vectors on one split. Reused for every scoring pass (masks, permutation, target counts are
    precomputed)."""

    def __init__(self, dataset, split, ks=(10, 20), tiebreak_seed=12345, device=None, batch_size=1024, within=None):
        """within: groups that also get a within-group ranking (default: configs/experiment.json →
        evaluation.within_groups)."""
        if split == "test":
            testlock.require_open()
        elif split != "validation":
            raise ValueError("split must be validation or test")
        self.dataset, self.split = dataset, split
        self.ks = tuple(sorted(int(k) for k in ks))
        self.k_max = self.ks[-1]
        self.device = runtime.resolve_device(device)
        self.batch_size = int(batch_size)
        self.targets = dataset.matrices[split]
        self.exclude = dataset.exclusion(split)
        self.users = np.flatnonzero(np.diff(self.targets.indptr) > 0).astype(np.int64)
        permutation = tie_break_permutation(dataset.num_items, tiebreak_seed)
        self.permutation_t = torch.as_tensor(permutation, dtype=torch.long, device=self.device)
        self.inverse_t = torch.empty_like(self.permutation_t)
        self.inverse_t[self.permutation_t] = torch.arange(len(permutation), device=self.device)
        if within is None:
            within = common.load_config("experiment")["evaluation"].get("within_groups", [])
        unknown = [g for g in within if g not in dataset.group_masks or g == "overall"]
        if unknown:
            raise ValueError("within-group ranking needs item groups of the data, not {}".format(unknown))
        self.within = list(within)
        position = np.empty(len(permutation), dtype=np.int64)
        position[permutation] = np.arange(len(permutation))
        self.within_t = {}
        for g in self.within:
            items = np.flatnonzero(dataset.group_masks[g])                 # ascending item ids
            local_order = np.argsort(position[items], kind="stable")     # the tie-break permutation, restricted
            self.within_t[g] = (torch.as_tensor(items, dtype=torch.long, device=self.device),
                                torch.as_tensor(local_order, dtype=torch.long, device=self.device))
        self.groups = list(dataset.group_masks) + [within_name(g) for g in self.within]
        self.group_masks_t = {g: torch.as_tensor(m, dtype=torch.bool, device=self.device)
                              for g, m in dataset.group_masks.items()}
        # number of targets of each user in each group (only users with a target in the split)
        target_users = self.targets[self.users]
        self.counts = {g: np.asarray(target_users @ m.astype(np.float32)).reshape(-1).astype(np.int64)
                       for g, m in dataset.group_masks.items()}
        for g in self.within:
            self.counts[within_name(g)] = self.counts[g]
        discount = 1.0 / np.log2(np.arange(2, self.k_max + 2, dtype=np.float64))
        self.discount_t = torch.as_tensor(discount, dtype=torch.float64, device=self.device)
        self.cum_discount = np.concatenate([[0.0], np.cumsum(discount)])

    def _per_user_hits(self, user_vectors, item_vectors):
        """{group: bool tensor [users x k_max]} – a hit at each rank position on a target of the group."""
        users_t = torch.as_tensor(np.asarray(user_vectors), dtype=torch.float32, device=self.device)
        items_t = torch.as_tensor(np.asarray(item_vectors), dtype=torch.float32, device=self.device)
        if items_t.shape[0] != self.dataset.num_items:
            raise ValueError("item_vectors must have {} rows".format(self.dataset.num_items))
        hits = {g: [] for g in self.groups}
        for start in range(0, len(self.users), self.batch_size):
            batch = self.users[start:start + self.batch_size]
            batch_t = torch.as_tensor(batch, dtype=torch.long, device=self.device)
            scores = users_t[batch_t] @ items_t.T
            rows, cols = _csr_rows_to_index(self.exclude, batch)
            if len(rows):
                scores[torch.as_tensor(rows, device=self.device), torch.as_tensor(cols, device=self.device)] = float("-inf")
            top = rank_top_k(scores, self.k_max, self.permutation_t, self.inverse_t)
            target = torch.zeros((len(batch), self.dataset.num_items), dtype=torch.bool, device=self.device)
            rows, cols = _csr_rows_to_index(self.targets, batch)
            target[torch.as_tensor(rows, device=self.device), torch.as_tensor(cols, device=self.device)] = True
            hit = target.gather(1, top)
            for g in self.group_masks_t:
                hits[g].append(hit & self.group_masks_t[g][top])
            for g, (items_g, local_order) in self.within_t.items():
                k = min(self.k_max, len(items_g))
                local_top = rank_top_k(scores[:, items_g], k, local_order, None)    # candidates: the group's items only
                hit_g = target.gather(1, items_g[local_top])
                if k < self.k_max:                                                   # fewer items than K in the group
                    hit_g = torch.cat([hit_g, torch.zeros((len(batch), self.k_max - k), dtype=torch.bool,
                                                          device=self.device)], dim=1)
                hits[within_name(g)].append(hit_g)
        return {g: torch.cat(v) for g, v in hits.items()}

    def evaluate(self, user_vectors, item_vectors, keep_per_user=False):
        """Returns {group: {"users", "targets", "recall@k", "ndcg@k", ...}}; adds "per_user" when keep_per_user.

        per_user[group] = {"users": user ids, "recall@k": array, "ndcg@k": array} (only users with a target in the group).
        """
        hits = self._per_user_hits(user_vectors, item_vectors)
        result = {}
        for g in self.groups:
            counts = self.counts[g]
            present = counts > 0
            entry = {"users": int(present.sum()), "targets": int(counts.sum())}
            hit = hits[g].to(torch.float64)
            per_user = {"users": self.users[present]}
            for k in self.ks:
                found = hit[:, :k].sum(dim=1).cpu().numpy()
                dcg = (hit[:, :k] * self.discount_t[:k]).sum(dim=1).cpu().numpy()
                idcg = self.cum_discount[np.minimum(counts, k)]
                recall = np.divide(found, counts, out=np.zeros_like(found), where=present)
                ndcg = np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)
                entry["recall@{}".format(k)] = float(recall[present].mean()) if present.any() else 0.0
                entry["ndcg@{}".format(k)] = float(ndcg[present].mean()) if present.any() else 0.0
                per_user["recall@{}".format(k)] = recall[present]
                per_user["ndcg@{}".format(k)] = ndcg[present]
            if keep_per_user:
                entry["per_user"] = per_user
            result[g] = entry
        return result


def flat_row(result, ks=(10, 20)):
    """{group: metrics} → flat dict `R20_long_tail_1_10`, `N10_overall`, ... for CSV files."""
    row = {}
    for group, entry in result.items():
        for k in ks:
            row["R{}_{}".format(k, group)] = entry["recall@{}".format(k)]
            row["N{}_{}".format(k, group)] = entry["ndcg@{}".format(k)]
    return row

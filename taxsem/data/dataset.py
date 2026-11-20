"""Load a built dataset (data/processed/<dataset>/) as sparse matrices, with item groups by train interaction count."""

from pathlib import Path

import numpy as np
import scipy.sparse as sp

from taxsem import common

SPLITS = ("train", "validation", "test")


def read_split(path):
    users, items = [], []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            values = line.split()
            if len(values) > 1:
                user = int(values[0])
                users.extend([user] * (len(values) - 1))
                items.extend(int(v) for v in values[1:])
    return np.asarray(users, dtype=np.int64), np.asarray(items, dtype=np.int64)


class Dataset:
    """train/validation/test as CSR [user x item]; item train degree; NC/LT/Wm group masks."""

    def __init__(self, name, directory=None, groups=None):
        self.name = name
        self.directory = Path(directory) if directory else common.processed_dir(name)
        manifest = common.read_json(self.directory / "split_manifest.json")
        self.num_users = int(manifest["counts"]["users"])
        self.num_items = int(manifest["counts"]["items"])
        self.split_sha256 = manifest["split_sha256"]
        self.matrices = {}
        for split in SPLITS:
            users, items = read_split(self.directory / "{}.txt".format(split))
            matrix = sp.csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)),
                                   shape=(self.num_users, self.num_items))
            matrix.sum_duplicates()
            self.matrices[split] = matrix
        self.train = self.matrices["train"]
        self.item_degree = np.asarray(self.train.sum(axis=0)).reshape(-1).astype(np.int64)
        self.user_degree = np.asarray(self.train.sum(axis=1)).reshape(-1).astype(np.int64)
        if groups is None:
            groups = common.load_config("experiment")["evaluation"]["groups"]
        self.group_masks = group_masks(self.item_degree, groups)

    @classmethod
    def from_arrays(cls, name, num_users, num_items, parts, groups):
        """Build directly from {split: (users, items)} – used by the tests."""
        self = cls.__new__(cls)
        self.name, self.directory, self.split_sha256 = name, None, {}
        self.num_users, self.num_items = int(num_users), int(num_items)
        self.matrices = {}
        for split in SPLITS:
            users, items = parts.get(split, (np.empty(0, np.int64), np.empty(0, np.int64)))
            matrix = sp.csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)), shape=(num_users, num_items))
            matrix.sum_duplicates()
            matrix.data[:] = 1.0
            self.matrices[split] = matrix
        self.train = self.matrices["train"]
        self.item_degree = np.asarray(self.train.sum(axis=0)).reshape(-1).astype(np.int64)
        self.user_degree = np.asarray(self.train.sum(axis=1)).reshape(-1).astype(np.int64)
        self.group_masks = group_masks(self.item_degree, groups)
        return self

    def exclusion(self, split):
        """Items removed from the candidates: validation removes train positives; test removes train and validation."""
        if split == "validation":
            return self.train
        if split == "test":
            return (self.train + self.matrices["validation"]).tocsr()
        raise ValueError("split must be validation or test")

    def taxonomy(self):
        """The built three-level labels (taxsem/data/taxonomy.py)."""
        directory = self.directory / "taxonomy"
        labels = {level: np.load(directory / "item_{}.npy".format(level)) for level in ("leaf", "level2", "root")}
        for level, values in labels.items():
            if values.shape[0] != self.num_items:
                raise ValueError("taxonomy {} has {} items, the data has {}".format(level, values.shape[0], self.num_items))
        return {"labels": labels, "valid": np.load(directory / "valid.npy"),
                "leaf_to_level2": np.load(directory / "leaf_to_level2.npy"),
                "names": common.read_json(directory / "names.json")}


def group_masks(item_degree, groups):
    """{"overall": every item, <group>: train degree in [min, max]}; adds cold_0 when an item has no train interaction."""
    degree = np.asarray(item_degree)
    masks = {"overall": np.ones(degree.shape[0], dtype=bool)}
    for name, (low, high) in groups.items():
        masks[name] = (degree >= low) & ((degree <= high) if high is not None else True)
    if np.any(degree == 0):
        masks["cold_0"] = degree == 0
    return masks

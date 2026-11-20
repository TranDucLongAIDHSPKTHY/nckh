"""Shared context for the controls, sweep, selection and test steps: loads a trained checkpoint, the taxonomy and the
label sources, and builds the item vectors of one configuration (arm, level, source, w, w_d11). Every script goes
through `item_vectors_for`, so validation and test build the vectors in exactly the same way.
"""

from pathlib import Path

import numpy as np

from taxsem import common
from taxsem.data.dataset import Dataset
from taxsem.prior import controls as control_lib
from taxsem.prior import prototypes, transforms

ARMS = ("base", "additive", "d11", "direction", "direction_d11")
LEVELS = ("leaf", "level2", "leaf_parent", "root")


def run_dir(dataset, model, seed, tag="main"):
    return common.LOG_DIR / model / dataset / tag / "seed{}".format(seed)


def load_run(dataset, model, seed, tag="main", allow_smoke=False):
    directory = run_dir(dataset, model, seed, tag)
    manifest = common.read_json(directory / "run_manifest.json")
    if manifest.get("status") != "completed":
        raise RuntimeError("{} is not completed".format(directory))
    if manifest.get("smoke") and not allow_smoke:
        raise RuntimeError("{} is a trial (smoke) run and is not used for experiments".format(directory))
    vectors = directory / "vectors.npz"
    if common.sha256_file(vectors) != manifest["vectors_sha256"]:
        raise RuntimeError("vectors.npz of {} does not match the hash in run_manifest".format(directory))
    data = np.load(vectors)
    return manifest, data["users"].astype(np.float64), data["items"].astype(np.float64)


def kmeans_file(level, n_init, seed):
    return "kmeans_{}_n{}_s{}.npy".format(level, n_init, seed)


def controls_dir(dataset, model, seed, tag="main"):
    """The K-means controls of a checkpoint live in its own run folder: log/<Model>/<dataset>/<tag>/seed<k>/controls/."""
    return run_dir(dataset, model, seed, tag) / "controls"


class Context:
    """One checkpoint (dataset, model, seed) with everything needed to build the item vectors of any configuration."""

    def __init__(self, dataset_name, model, seed, tag="main", allow_smoke=False, dataset=None):
        self.dataset_name, self.model, self.seed, self.tag = dataset_name, model, int(seed), tag
        self.experiment = common.load_config("experiment")
        self.data = dataset or Dataset(dataset_name)
        self.manifest, self.users, self.items = load_run(dataset_name, model, seed, tag, allow_smoke)
        if self.items.shape[0] != self.data.num_items:
            raise RuntimeError("The checkpoint has a different number of items than the data")
        self.taxonomy = self.data.taxonomy()
        self.degree = self.data.item_degree
        self.train_items = self.degree > 0
        low, high = self.experiment["evaluation"]["groups"]["long_tail_1_10"]
        self.lt_items = (self.degree >= low) & (self.degree <= high)
        self.magnitude = prototypes.median_train_norm(self.items, self.degree)
        self._sources = None
        self._targets = {}

    def kmeans_cache(self):
        """K-means labels produced in the controls step (taxsem.experiments.build_controls), loaded from disk so that
        validation and test use the same labels."""
        cache = {}
        directory = controls_dir(self.dataset_name, self.model, self.seed, self.tag)
        for n_init, _ in control_lib.kmeans_settings(self.experiment["controls"]):
            for level in ("leaf", "level2"):
                for seed in self.experiment["controls"]["kmeans_seeds"]:
                    path = directory / kmeans_file(level, n_init, seed)
                    if not path.is_file():
                        raise FileNotFoundError("{} does not exist. Run: python -m taxsem.experiments.build_controls"
                                                .format(path))
                    cache[(level, n_init, seed)] = np.load(path)
        return cache

    def sources(self):
        if self._sources is None:
            self._sources = control_lib.label_sources(self.taxonomy, self.items, self.degree,
                                                      self.experiment["controls"], self.kmeans_cache())
        return self._sources

    def source_digest(self, level, source):
        """Hash of the labels of a source – two sources with identical labels (e.g. K-means n_init 1 and 3 giving the
        same clustering) give identical item vectors, so the sweep reuses the result instead of scoring again."""
        spec = self.sources()[(level, source)]
        arrays = spec["combine"] if "combine" in spec else [spec["labels"]]
        return common.sha256_bytes(b"".join(np.ascontiguousarray(a, dtype=np.int64).tobytes() for a in arrays))

    def targets(self, level, source):
        key = (level, source)
        if key not in self._targets:
            self._targets[key] = prototypes.source_targets(self.items, self.degree, self.sources()[key])
        return self._targets[key]

    def item_vectors_for(self, arm, level=None, source=None, w=0.0, w_d11=0.0):
        w, w_d11 = float(w), float(w_d11)
        if arm == "base":
            return self.items.copy()
        if arm == "d11":
            return transforms.d11(self.items, self.train_items, self.magnitude, w)
        unit, has = self.targets(level, source)
        if arm == "additive":
            return transforms.additive(self.items, unit, has, self.magnitude, w)
        if arm == "direction":
            return transforms.direction(self.items, unit, self.lt_items & has, w)
        if arm == "direction_d11":
            scaled = transforms.d11(self.items, self.train_items, self.magnitude, w_d11)
            return transforms.direction(scaled, unit, self.lt_items & has, w)
        raise ValueError("Unknown arm: {}".format(arm))

    def source_keys(self, levels=LEVELS, arm="additive"):
        """Sources used by one arm; the K-means sensitivity sources (n_init) are used only in the arms declared in the
        configuration."""
        sensitivity_arms = self.experiment["controls"].get("kmeans_sensitivity_arms", [])
        return [key for key in self.sources() if key[0] in levels
                and (arm in sensitivity_arms or not control_lib.is_sensitivity_source(key[1]))]


def result_path(dataset, name, smoke=False):
    base = common.RESULT_DIR / ("smoke" if smoke else "") / dataset
    return Path(base) / name

"""Shared context for the controls, sweep, selection and test steps: loads a trained checkpoint, the taxonomy and the
label sources, and builds the item vectors of one configuration (arm, level, source, w, w_d11). Every script goes
through `item_vectors_for`, so validation and test build the vectors in exactly the same way.
"""

from pathlib import Path

import numpy as np

from taxsem import common
from taxsem.data.dataset import Dataset
from taxsem.taxprior import controls as control_lib
from taxsem.taxprior import prototypes, transforms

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


def sensitivity_spec(experiment, dataset):
    """The taxonomy-sensitivity variant declared for a dataset in configs/experiment.json, or None.
    Returns {"name", "releases", "policy", ...}."""
    return ((experiment.get("taxonomy_sensitivity") or {}).get("variants") or {}).get(dataset)


def placebo_name(variant, seed):
    return "{}_placebo_s{}".format(variant, seed)


def sensitivity_views(experiment, dataset):
    """Names of the taxonomy sensitivity views of a dataset, as they appear in the folder names: the variant, then its
    coverage placebos (the main labels with the same number of labels removed at random, matched cell by cell).
    Empty when the dataset has no variant."""
    spec = sensitivity_spec(experiment, dataset)
    if not spec:
        return []
    return [spec["name"]] + [placebo_name(spec["name"], s) for s in (spec.get("coverage_placebo") or {}).get("seeds", [])]


def taxonomy_dirname(variant):
    return "taxonomy" if variant is None else "taxonomy_{}".format(variant)


def controls_config(experiment, variant=None):
    """Settings of the controls: the main ones, with the overrides declared for the sensitivity analysis (it does not
    repeat the K-means n_init sensitivity)."""
    settings = dict(experiment["controls"])
    if variant is not None:
        settings.update(experiment["taxonomy_sensitivity"].get("controls", {}))
    return settings


def selection_config(experiment, variant=None):
    """Selection rule: the main one; the sensitivity views use the main threshold only (their statistics use only that)."""
    settings = dict(experiment["selection"])
    if variant is not None:
        settings.update(experiment["taxonomy_sensitivity"].get("selection", {}))
    return settings


def load_taxonomy(data, variant=None):
    """The labels of the main taxonomy (variant None) or of a sensitivity variant. A variant is checked against the
    hashes in its manifest. Kept here, not in taxsem/data, so that the base stage of the freeze is unchanged."""
    if variant is None:
        return data.taxonomy()
    directory = data.directory / taxonomy_dirname(variant)
    manifest = common.read_json(directory / "taxonomy_manifest.json")
    for name, digest in manifest["files_sha256"].items():
        if common.sha256_file(directory / name) != digest:
            raise RuntimeError("{} does not match the hash in taxonomy_manifest.json".format(directory / name))
    labels = {level: np.load(directory / "item_{}.npy".format(level)) for level in ("leaf", "level2", "root")}
    for level, values in labels.items():
        if values.shape[0] != data.num_items:
            raise ValueError("taxonomy {} ({}) has {} items, the data has {}".format(
                level, variant, values.shape[0], data.num_items))
    return {"labels": labels, "valid": np.load(directory / "valid.npy"),
            "leaf_to_level2": np.load(directory / "leaf_to_level2.npy"),
            "names": common.read_json(directory / "names.json")}


def controls_dir(dataset, model, seed, tag="main", variant=None):
    """The K-means controls of a checkpoint live in its own run folder: log/<Model>/<dataset>/<tag>/seed<k>/controls/
    (controls_<variant>/ for a taxonomy sensitivity variant, which has its own groups)."""
    return run_dir(dataset, model, seed, tag) / ("controls" if variant is None else "controls_{}".format(variant))


class Context:
    """One checkpoint (dataset, model, seed) with everything needed to build the item vectors of any configuration.
    `variant` selects a taxonomy sensitivity variant; the checkpoint, the split and the item groups are the same."""

    def __init__(self, dataset_name, model, seed, tag="main", allow_smoke=False, dataset=None, variant=None):
        self.dataset_name, self.model, self.seed, self.tag, self.variant = dataset_name, model, int(seed), tag, variant
        self.experiment = common.load_config("experiment")
        self.controls = controls_config(self.experiment, variant)
        self.data = dataset or Dataset(dataset_name)
        self.manifest, self.users, self.items = load_run(dataset_name, model, seed, tag, allow_smoke)
        if self.items.shape[0] != self.data.num_items:
            raise RuntimeError("The checkpoint has a different number of items than the data")
        self.taxonomy = load_taxonomy(self.data, variant)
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
        directory = controls_dir(self.dataset_name, self.model, self.seed, self.tag, self.variant)
        for n_init, _ in control_lib.kmeans_settings(self.controls):
            for level in ("leaf", "level2"):
                for seed in self.controls["kmeans_seeds"]:
                    path = directory / kmeans_file(level, n_init, seed)
                    if not path.is_file():
                        raise FileNotFoundError("{} does not exist. Run: python -m taxsem.experiments.build_controls"
                                                .format(path))
                    cache[(level, n_init, seed)] = np.load(path)
        return cache

    def sources(self):
        if self._sources is None:
            self._sources = control_lib.label_sources(self.taxonomy, self.items, self.degree,
                                                      self.controls, self.kmeans_cache())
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
        sensitivity_arms = self.controls.get("kmeans_sensitivity_arms", [])
        return [key for key in self.sources() if key[0] in levels
                and (arm in sensitivity_arms or not control_lib.is_sensitivity_source(key[1]))]


def result_path(dataset, name, smoke=False, variant=None):
    """results/<dataset>/<name>; a taxonomy sensitivity variant writes in results/<dataset>/sensitivity_<variant>/."""
    base = Path(common.RESULT_DIR / ("smoke" if smoke else "") / dataset)
    if variant is not None:
        base = base / "sensitivity_{}".format(variant)
    return base / name

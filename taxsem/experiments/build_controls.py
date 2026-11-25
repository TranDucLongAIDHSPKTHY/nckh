"""Controls step – Build and store the K-means controls of every checkpoint; check that the shuffles keep the group
structure.

    python -m taxsem.experiments.build_controls --datasets amazon-book video-games --models LightGCN SimGCL
    python -m taxsem.experiments.build_controls --sensitivity        # the taxonomy sensitivity variants

Output: log/<Model>/<dataset>/<tag>/seed<k>/controls/kmeans_<level>_n<n_init>_s<seed>.npy (+ .json with the inertia),
controls_manifest.json and controls.log (controls_<variant>/ with --sensitivity).
Validation and test are not used.
"""

import argparse
import json
import logging
import sys
import time

import numpy as np

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.experiments.context import (controls_config, controls_dir, kmeans_file, load_run, load_taxonomy,
                                        sensitivity_views)
from taxsem.taxprior import controls as control_lib

logger = logging.getLogger("taxsem")


def build(dataset_name, model, seed, data, settings, tag="main", allow_smoke=False, variant=None):
    _, _, items = load_run(dataset_name, model, seed, tag=tag, allow_smoke=allow_smoke)
    taxonomy = load_taxonomy(data, variant)
    directory = controls_dir(dataset_name, model, seed, tag, variant)
    report = {"dataset": dataset_name, "model": model, "seed": seed, "taxonomy_variant": variant,
              "controls_settings": settings, "files": {}, "checks": {}}
    for level in ("leaf", "level2"):
        labels = taxonomy["labels"][level]
        groups = control_lib.num_groups(labels)
        sizes = control_lib.group_sizes(labels, groups)
        for shuffle_seed in settings["shuffle_seeds"]:
            shuffled = control_lib.shuffle_labels(labels, shuffle_seed)
            ok = bool(np.array_equal(np.sort(control_lib.group_sizes(shuffled, groups)), np.sort(sizes))
                      and np.array_equal(shuffled >= 0, labels >= 0))
            report["checks"]["shuffle_{}_s{}_preserves_sizes".format(level, shuffle_seed)] = ok
        inertia = {}
        for n_init, _ in control_lib.kmeans_settings(settings):
            for kmeans_seed in settings["kmeans_seeds"]:
                path = directory / kmeans_file(level, n_init, kmeans_seed)
                meta_path = path.with_suffix(".json")
                if not path.is_file() or not meta_path.is_file():
                    started = time.time()
                    result, value = control_lib.kmeans_labels(items, labels, data.item_degree, groups, kmeans_seed, n_init,
                                                              settings.get("kmeans_max_iter", 300), return_inertia=True)
                    common.save_npy(path, result)
                    common.write_json(meta_path, {"inertia": value, "n_init": n_init, "seed": kmeans_seed, "k": groups})
                    logger.info("K-means Fitted: level=%s k=%d n_init=%d kmeans_seed=%d inertia=%.6f time=%.1fs", level,
                                groups, n_init, kmeans_seed, value, time.time() - started)
                result = np.load(path)
                inertia[(n_init, kmeans_seed)] = common.read_json(meta_path)["inertia"]
                report["files"][path.name] = common.sha256_file(path)
                report["checks"]["kmeans_{}_n{}_s{}_valid_items".format(level, n_init, kmeans_seed)] = bool(
                    np.array_equal(result >= 0, labels >= 0))
                report["checks"]["kmeans_{}_n{}_s{}_nonempty_groups".format(level, n_init, kmeans_seed)] = int(
                    control_lib.num_groups(result))
        report.setdefault("inertia", {})[level] = {"n{}_s{}".format(n, k): v for (n, k), v in sorted(inertia.items())}
        for kmeans_seed in settings["kmeans_seeds"]:
            values = [inertia[(n, kmeans_seed)] for n in sorted({n for n, _ in inertia})]
            report["checks"]["kmeans_{}_s{}_inertia_nonincreasing_in_n_init".format(level, kmeans_seed)] = bool(
                all(b <= a * (1 + 1e-9) for a, b in zip(values, values[1:])))
    leaf_to_parent = taxonomy["leaf_to_level2"]
    for shuffle_seed in settings["shuffle_seeds"]:
        shuffled = control_lib.shuffle_labels(taxonomy["labels"]["leaf"], shuffle_seed)
        parent = control_lib.derived_parent(shuffled, leaf_to_parent)
        groups = control_lib.num_groups(taxonomy["labels"]["level2"])
        report["checks"]["leaf_parent_shuffle_s{}_parent_sizes".format(shuffle_seed)] = bool(np.array_equal(
            np.sort(control_lib.group_sizes(parent, groups)),
            np.sort(control_lib.group_sizes(taxonomy["labels"]["level2"], groups))))
    bad = [k for k, v in report["checks"].items() if v is False]
    if bad:
        raise AssertionError("Controls failed their checks: {}".format(bad))
    common.write_json(directory / "controls_manifest.json", report)
    return report


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=experiment["datasets"])
    parser.add_argument("--models", nargs="+", default=experiment["models"])
    parser.add_argument("--seeds", nargs="+", type=int, default=experiment["seeds"])
    parser.add_argument("--smoke", action="store_true", help="use the trial runs (tag smoke)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="controls of the taxonomy sensitivity variants and their coverage placebos "
                             "(configs/experiment.json) instead of the main taxonomy")
    args = parser.parse_args(argv)
    runtime.configure_logging()
    tag = "smoke" if args.smoke else "main"
    for dataset_name in args.datasets:
        views = sensitivity_views(experiment, dataset_name) if args.sensitivity else [None]
        if not views:
            logger.info("Skip Controls: dataset=%s has no taxonomy sensitivity variant", dataset_name)
            continue
        data = Dataset(dataset_name)
        for variant in views:                                   # the main taxonomy, or the variant and its placebos
            settings = controls_config(experiment, variant)
            for model in args.models:
                for seed in args.seeds:
                    handler = runtime.add_file_handler(controls_dir(dataset_name, model, seed, tag, variant) / "controls.log")
                    try:
                        logger.info("Start Controls: dataset=%s model=%s seed=%d tag=%s taxonomy_variant=%s",
                                    dataset_name, model, seed, tag, variant)
                        report = build(dataset_name, model, seed, data, settings, tag, args.smoke, variant)
                        logger.info("Controls Checked: %d checks passed; inertia=%s", len(report["checks"]),
                                    json.dumps(report["inertia"]))
                    finally:
                        runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

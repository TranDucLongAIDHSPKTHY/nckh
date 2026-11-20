"""Taxonomy sensitivity step – Build the alternative taxonomy of a dataset from a subset of the metadata releases.

    python -m taxsem.experiments.build_sensitivity_taxonomy [--datasets amazon-book video-games ...] [--force]

The variants are declared in configs/experiment.json → taxonomy_sensitivity.variants. A variant uses the SAME rule as the
main taxonomy (taxsem/data/metadata.py and taxsem/data/taxonomy.py: first_informative over the releases it keeps, one
label per item, merge_t10 on the train split) but only the releases listed for it. Only the train degrees are used: no
validation or test interaction and no model output. The split, the checkpoints and the item groups are shared with the
main taxonomy, so the base models are not affected and are not retrained.

Dropping a release also drops the items that only that release describes (on Amazon-Book, 17,930 Kindle e-books that only
the 2014 Books metadata lists), so a variant differs from the main taxonomy in its labels AND in the items it labels. To
tell the two apart, every variant has COVERAGE PLACEBOS: the main taxonomy with the same number of labels removed at random,
matched cell by cell (level-2 group of the main taxonomy × popularity stratum of the train degree) to the labels the variant
lost, then rebuilt with the same rule. The placebo differs from the main taxonomy only in coverage; the variant differs from
the placebo only in WHICH items lost their labels.

Output: data/processed/<dataset>/taxonomy_<view>/ (view = the variant or one of its placebos) with the same files as the
main taxonomy, item_paths.json, taxonomy_manifest.json (hashes of every file, statistics, and a comparison with the main
taxonomy) and build.log. Run it before the full-stage freeze: the manifests are part of the frozen files.
"""

import argparse
import logging
import sys

import numpy as np

from taxsem import common, runtime
from taxsem.data import interactions, metadata, taxonomy
from taxsem.experiments.context import placebo_name, sensitivity_spec, taxonomy_dirname

logger = logging.getLogger("taxsem")
LEVELS = ("leaf", "level2", "root")
ARRAYS = tuple("item_{}.npy".format(level) for level in LEVELS) + ("valid.npy", "status.npy", "leaf_to_level2.npy")
STRATA = (1, 6, 11)         # popularity strata of the train degree: 0 | 1-5 | 6-10 | >= 11 (NC, the rest of LT, Wm)


def log(message):
    logger.info(message)


def name_of(names, labels, level):
    """Name of the label of every item ('' where the item is invalid)."""
    table = np.array(list(names[level]) + [""], dtype=object)
    return table[np.asarray(labels, dtype=np.int64)]       # label -1 picks the appended empty name


def compare_with_main(main_directory, result):
    """How far the variant is from the main taxonomy, item by item (names, not ids: the two trees are built separately)."""
    main_names = common.read_json(main_directory / "names.json")
    main_valid = np.load(main_directory / "valid.npy")
    both = main_valid & result["valid"]
    out = {"items_valid_main": int(main_valid.sum()), "items_valid_variant": int(result["valid"].sum()),
           "items_valid_in_both": int(both.sum()),
           "items_valid_only_main": int((main_valid & ~result["valid"]).sum()),
           "items_valid_only_variant": int((~main_valid & result["valid"]).sum())}
    for level in ("leaf", "level2"):
        before = name_of(main_names, np.load(main_directory / "item_{}.npy".format(level)), level)
        after = name_of(result["names"], result[level], level)
        out["same_{}_name_percent_of_both".format(level)] = round(
            100.0 * float((before[both] == after[both]).mean()) if both.any() else 0.0, 4)
    return out


def placebo_removal(valid_main, valid_variant, level2_main, degrees, seed):
    """Items whose label a coverage placebo removes: for every cell (level-2 group of the main taxonomy × popularity
    stratum) as many random items, among the items the main taxonomy labels, as the variant lost in that cell.
    Returns a boolean mask over the items."""
    valid_main, valid_variant = np.asarray(valid_main, dtype=bool), np.asarray(valid_variant, dtype=bool)
    lost = valid_main & ~valid_variant
    cell = np.asarray(level2_main, dtype=np.int64) * (len(STRATA) + 1) + np.digitize(np.asarray(degrees), STRATA)
    rng, chosen = np.random.default_rng(int(seed)), np.zeros(valid_main.shape[0], dtype=bool)
    for value in np.unique(cell[lost]):
        need = int((lost & (cell == value)).sum())
        pool = np.flatnonzero(valid_main & (cell == value))
        chosen[rng.choice(pool, size=need, replace=False)] = True
    return chosen


def strata_counts(mask, degrees):
    labels = ("0", "1-5", "6-10", ">=11")
    index = np.digitize(np.asarray(degrees), STRATA)
    return {label: int((mask & (index == i)).sum()) for i, label in enumerate(labels)}


def write_taxonomy(directory, result, extra):
    """Write the taxonomy files and taxonomy_manifest.json (hash of every file)."""
    for level in LEVELS:
        common.save_npy(directory / "item_{}.npy".format(level), result[level])
    common.save_npy(directory / "valid.npy", result["valid"])
    common.save_npy(directory / "status.npy", result["status"])
    common.save_npy(directory / "leaf_to_level2.npy", result["leaf_to_level2"])
    common.write_json(directory / "names.json", result["names"])
    manifest = dict(result["statistics"])
    manifest["status_codes"] = taxonomy.STATUS
    manifest.update(extra)
    manifest["files_sha256"] = {name: common.sha256_file(directory / name) for name in ARRAYS + ("names.json",)}
    common.write_json(directory / "taxonomy_manifest.json", manifest)
    return manifest


def build(dataset_name, spec, force=False):
    config, dataset_spec = common.dataset_config(dataset_name)
    output = common.processed_dir(dataset_name)
    directory = output / taxonomy_dirname(spec["name"])
    if (directory / "taxonomy_manifest.json").is_file() and not force:
        log("Taxonomy Variant exists, reused: {}".format(directory))
        return common.read_json(directory / "taxonomy_manifest.json")
    id_list = interactions.read_id_list(output / "item_list.txt")
    org_ids = [id_list[i] for i in range(len(id_list))]
    sources = {version: common.resolve_path(path) for version, path in dataset_spec["metadata"].items()}
    releases, policy = [str(r) for r in spec["releases"]], spec.get("policy", "first_informative")
    paths, _, summary = metadata.merge(org_ids, sources, log, releases, policy)
    common.write_json(directory / "item_paths.json", {str(i): p for i, p in enumerate(paths)}, indent=None)
    degrees = np.load(output / "item_train_degree.npy")
    result = taxonomy.build_taxonomy(paths, degrees, dataset_spec["root_category"], config["taxonomy"]["merge_threshold"])
    extra = {"variant": spec["name"], "dataset": dataset_name, "releases": releases, "policy": policy,
             "metadata_coverage_percent": summary["coverage_percent"], "selected_from": summary["selected_from"],
             "rule": config["taxonomy"], "main_taxonomy": compare_with_main(output / "taxonomy", result),
             "item_paths_sha256": common.sha256_file(directory / "item_paths.json"),
             "item_train_degree_sha256": common.sha256_file(output / "item_train_degree.npy"),
             "split_sha256": common.read_json(output / "split_manifest.json")["split_sha256"]}
    manifest = write_taxonomy(directory, result, extra)
    log("Taxonomy Variant Built: dataset={} variant={} releases={} leaves={} level2={} coverage={}% "
        "same_leaf_name={}% same_level2_name={}% (of the items valid in both)".format(
            dataset_name, spec["name"], releases, manifest["levels"]["leaf"], manifest["levels"]["level2"],
            manifest["coverage_percent"], manifest["main_taxonomy"]["same_leaf_name_percent_of_both"],
            manifest["main_taxonomy"]["same_level2_name_percent_of_both"]))
    return manifest


def build_placebo(dataset_name, spec, seed, force=False):
    """A coverage placebo of the variant `spec`: the main metadata with the same number of items blanked at random, matched
    cell by cell to the items the variant lost, and the taxonomy rebuilt with the same rule."""
    config, dataset_spec = common.dataset_config(dataset_name)
    output = common.processed_dir(dataset_name)
    main_directory, variant_directory = output / "taxonomy", output / taxonomy_dirname(spec["name"])
    directory = output / taxonomy_dirname(placebo_name(spec["name"], seed))
    if (directory / "taxonomy_manifest.json").is_file() and not force:
        log("Coverage Placebo exists, reused: {}".format(directory))
        return common.read_json(directory / "taxonomy_manifest.json")
    paths_file = output / "metadata" / "item_paths.json"
    main_manifest = common.read_json(main_directory / "taxonomy_manifest.json")
    if common.sha256_file(paths_file) != main_manifest["sources_sha256"]["item_paths.json"]:
        raise RuntimeError("{} is not the metadata the main taxonomy was built from".format(paths_file))
    payload = common.read_json(paths_file)
    paths = [payload[str(i)] for i in range(len(payload))]
    degrees = np.load(output / "item_train_degree.npy")
    valid_main, valid_variant = np.load(main_directory / "valid.npy"), np.load(variant_directory / "valid.npy")
    removed = placebo_removal(valid_main, valid_variant, np.load(main_directory / "item_level2.npy"), degrees, seed)
    blanked = [[] if removed[i] else path for i, path in enumerate(paths)]
    common.write_json(directory / "item_paths.json", {str(i): p for i, p in enumerate(blanked)}, indent=None)
    result = taxonomy.build_taxonomy(blanked, degrees, dataset_spec["root_category"], config["taxonomy"]["merge_threshold"])
    extra = {"kind": "coverage_placebo", "variant": placebo_name(spec["name"], seed), "dataset": dataset_name,
             "source_variant": spec["name"], "seed": int(seed), "removed_items": int(removed.sum()),
             "removed_by_popularity": strata_counts(removed, degrees),
             "lost_by_popularity_in_variant": strata_counts(valid_main & ~valid_variant, degrees),
             "matching": "level-2 group of the main taxonomy x popularity stratum of the train degree",
             "rule": config["taxonomy"], "main_taxonomy": compare_with_main(main_directory, result),
             "item_paths_sha256": common.sha256_file(directory / "item_paths.json"),
             "item_train_degree_sha256": common.sha256_file(output / "item_train_degree.npy"),
             "split_sha256": common.read_json(output / "split_manifest.json")["split_sha256"]}
    manifest = write_taxonomy(directory, result, extra)
    log("Coverage Placebo Built: dataset={} source_variant={} seed={} removed={} leaves={} level2={} coverage={}% "
        "(variant coverage {}%)".format(dataset_name, spec["name"], seed, extra["removed_items"],
                                         manifest["levels"]["leaf"], manifest["levels"]["level2"],
                                         manifest["coverage_percent"],
                                         common.read_json(variant_directory / "taxonomy_manifest.json")["coverage_percent"]))
    return manifest


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=experiment["datasets"])
    parser.add_argument("--force", action="store_true", help="rebuild (ONLY before the protocol is frozen)")
    args = parser.parse_args(argv)
    runtime.configure_logging()
    for dataset_name in args.datasets:
        spec = sensitivity_spec(experiment, dataset_name)
        if spec is None:
            logger.info("Skip Taxonomy Variant: dataset=%s has no variant in configs/experiment.json", dataset_name)
            continue
        steps = [(spec["name"], lambda: build(dataset_name, spec, args.force))]
        for seed in (spec.get("coverage_placebo") or {}).get("seeds", []):
            steps.append((placebo_name(spec["name"], seed), lambda seed=seed: build_placebo(dataset_name, spec, seed, args.force)))
        for view, step in steps:                                 # the variant first: the placebos are matched to it
            directory = common.processed_dir(dataset_name) / taxonomy_dirname(view)
            directory.mkdir(parents=True, exist_ok=True)
            handler = runtime.add_file_handler(directory / "build.log")
            try:
                step()
            finally:
                runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

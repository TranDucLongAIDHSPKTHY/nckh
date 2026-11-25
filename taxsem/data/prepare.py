"""Build one dataset from raw data: k-core → id remapping → 70/10/20 split → 3-release metadata → taxonomy → tables.

    python -m taxsem.data.prepare --dataset video-games
    python -m taxsem.data.prepare --dataset amazon-book          # reads the Books metadata (~21 GB), about 3 minutes

The split is the one of the companion study (taxsem/data/interactions.py). On Amazon-Book (`evaluation_split =
companion_validation_halves` in configs/datasets.json) its held-out part is not written, and the validation users are
split into a selection half (validation.txt) and an assessment half (test.txt); the train and validation rows are
checked against the SHA-256 of the companion contract.
Output: data/processed/<dataset>/{train,validation,test}.txt, item_list.txt, user_list.txt, item_train_degree.npy,
metadata/ (merged category paths), taxonomy/ (three-level labels), table/ (readable tables), manifest.json,
prepare.log. The split is not rebuilt if it already exists (unless --force): the split is fixed after the first build.
"""

import argparse
import json
import logging
import sys

import numpy as np

from taxsem import common, runtime
from taxsem.data import interactions, metadata, taxonomy

SPLITS = ("train", "validation", "test")
REFRESH_METADATA = [False]
logger = logging.getLogger("taxsem")


def log(message):
    logger.info(message)


def load_raw_pairs(spec):
    """Returns ((original user id, original item id) pairs as strings, raw sources). The ids are the original ones (the
    ASIN for items), so that users and items are numbered in ascending order of their original ids (string sort), as
    in the companion study."""
    raw = {name: common.resolve_path(path) for name, path in spec["raw"].items()}
    if spec["source"] == "lightgcn_public":
        pairs = interactions.read_lightgcn_file(raw["train"]) | interactions.read_lightgcn_file(raw["test"])
        items = interactions.read_id_list(raw["item_list"])
        users = interactions.read_id_list(raw["user_list"])
        return {(users[u], items[i]) for u, i in pairs}, raw
    if spec["source"] == "amazon_2018_5core":
        return interactions.read_amazon_reviews(raw["reviews"]), raw
    raise ValueError("Unsupported data source: {}".format(spec["source"]))


def companion_parts(name, spec, train, validation, test):
    """Amazon-Book shares the split of the companion study, whose held-out (test) part is sealed until that study opens
    it. That part is not written here: its rows are neither trained on nor evaluated (they stay ordinary unseen
    candidates, as in the companion study's own validation). The validation users are split into a selection half
    (validation.txt: early stopping and the choice of w) and an assessment half (test.txt: the test split of this study,
    opened once). The train and validation rows must be byte-identical to the companion contract (pinned SHA-256)."""
    companion = spec["companion"]
    digest = interactions.companion_interactions_sha256(train, validation)
    if digest != companion["interactions_sha256"]:
        raise RuntimeError("{}: the split differs from the companion contract (sha256 {} != {}); nothing written".format(
            name, digest, companion["interactions_sha256"]))
    if len(test) != int(companion["held_out_rows"]):
        raise RuntimeError("{}: {} held-out rows, the companion contract has {}".format(
            name, len(test), companion["held_out_rows"]))
    selection, assessment = interactions.validation_halves({u for u, _ in validation}, companion["halves_seed"])
    parts = {"train": train, "validation": {(u, i) for u, i in validation if u in selection},
             "test": {(u, i) for u, i in validation if u in assessment}}
    info = {"evaluation_split": spec["evaluation_split"], "companion_interactions_sha256": digest,
            "companion_interactions_identical": True, "companion_held_out_rows_not_used": len(test),
            "companion_held_out_sha256": companion["held_out_sha256"],
            "halves_seed": companion["halves_seed"], "selection_users": len(selection),
            "assessment_users": len(assessment)}
    log("Companion Split Checked: dataset={} train+validation sha256={} identical; held-out rows not written={}; "
        "validation users: selection half {}, assessment half {} (the test split of this study)".format(
            name, digest, len(test), len(selection), len(assessment)))
    return parts, info


def build_split(name, config, spec, output, force):
    split_cfg = config["split"]
    if (output / "split_manifest.json").is_file() and not force:
        log("Split exists, reused (the split is fixed): {}".format(output))
        return common.read_json(output / "split_manifest.json")
    pairs, raw = load_raw_pairs(spec)
    log("Raw Interactions: dataset={} distinct (user, item) pairs={}".format(name, len(pairs)))
    minimum_degree = int(spec.get("minimum_degree", split_cfg["minimum_degree"]))
    core, core_stats = interactions.iterative_k_core(pairs, minimum_degree)
    log("K-core Filter: k={} {}".format(minimum_degree, core_stats))
    kept, dropped = interactions.drop_small_users(core, split_cfg["minimum_user_interactions"])
    remapped, users, items = interactions.remap(kept)
    train, validation, test = interactions.per_user_split(remapped, split_cfg["seed"], split_cfg["ratios"])
    assert not (train & validation or train & test or validation & test), "the split parts overlap"
    assert train | validation | test == remapped, "the split does not cover the data"
    evaluation_split = spec.get("evaluation_split", "standard")
    info = {"evaluation_split": evaluation_split}
    if evaluation_split == "companion_validation_halves":
        parts, info = companion_parts(name, spec, train, validation, test)
    elif evaluation_split == "standard":
        parts = {"train": train, "validation": validation, "test": test}
    else:
        raise ValueError("Unknown evaluation_split: {}".format(evaluation_split))
    num_users, num_items = len(users), len(items)
    for split in SPLITS:
        interactions.write_split_file(output / "{}.txt".format(split), parts[split], num_users)
    interactions.write_id_list(output / "user_list.txt", users)
    interactions.write_id_list(output / "item_list.txt", items)
    degrees = np.zeros(num_items, dtype=np.int64)
    np.add.at(degrees, np.fromiter((i for _, i in train), dtype=np.int64, count=len(train)), 1)
    common.save_npy(output / "item_train_degree.npy", degrees)
    manifest = {
        "dataset": name, "algorithm": split_cfg["algorithm"], "seed": split_cfg["seed"],
        "ratios": split_cfg["ratios"], "minimum_degree": minimum_degree, "rounding": split_cfg["rounding"],
        "minimum_user_interactions": split_cfg["minimum_user_interactions"], "dropped_users": len(dropped),
        "role": spec.get("role", "experiment"),
        "source": spec["source"], "raw_sha256": {k: common.sha256_file(v) for k, v in raw.items()},
        "k_core": core_stats,
        "counts": {"users": num_users, "items": num_items, "train": len(parts["train"]),
                   "validation": len(parts["validation"]), "test": len(parts["test"]),
                   "items_without_train": int((degrees == 0).sum()),
                   "users_without_validation": int(num_users - len({u for u, _ in parts["validation"]}))},
        **info,
        "split_sha256": {s: common.sha256_file(output / "{}.txt".format(s)) for s in SPLITS},
        "id_lists_sha256": {s: common.sha256_file(output / "{}_list.txt".format(s)) for s in ("user", "item")},
        "note": "Fixed split: do not rebuild or re-split.",
    }
    common.write_json(output / "split_manifest.json", manifest)
    log("Split Written: {}".format(manifest["counts"]))
    return manifest


def build_metadata(name, config, spec, output, force):
    directory = output / "metadata"
    item_list_hash = common.sha256_file(output / "item_list.txt")
    summary_path = directory / "summary.json"
    policy = spec.get("metadata_policy", {})
    if summary_path.is_file() and not (force or REFRESH_METADATA[0]):
        summary = common.read_json(summary_path)
        if (summary.get("item_list_sha256") == item_list_hash
                and summary.get("policy") == policy.get("policy", "first_informative")
                and summary.get("releases") == list(policy.get("releases", metadata.VERSIONS))):
            log("Metadata exists, reused")
            return summary
    id_list = interactions.read_id_list(output / "item_list.txt")
    org_ids = [id_list[i] for i in range(len(id_list))]
    sources = {version: common.resolve_path(path, config) for version, path in spec["metadata"].items()}
    paths, decisions, summary = metadata.merge(org_ids, sources, log, policy.get("releases", metadata.VERSIONS),
                                               policy.get("policy", "first_informative"))
    directory.mkdir(parents=True, exist_ok=True)
    common.write_json(directory / "item_paths.json", {str(i): p for i, p in enumerate(paths)}, indent=None)
    with (directory / "decisions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in decisions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary["item_list_sha256"] = item_list_hash
    summary["sources"] = {v: p.relative_to(common.ROOT).as_posix() if common.ROOT in p.parents else str(p)
                          for v, p in sources.items()}
    summary["sources_size_bytes"] = {v: p.stat().st_size for v, p in sources.items()}
    summary["item_paths_sha256"] = common.sha256_file(directory / "item_paths.json")
    common.write_json(summary_path, summary)
    log("Metadata Merged: policy={} releases={} coverage={}% ({}/{}) selected_from={}".format(
        summary["policy"], summary["releases"], summary["coverage_percent"], summary["matched_items"],
        summary["total_items"], summary["selected_from"]))
    return summary


def build_taxonomy(name, config, spec, output):
    tax_cfg = config["taxonomy"]
    payload = common.read_json(output / "metadata" / "item_paths.json")
    item_paths = [payload[str(i)] for i in range(len(payload))]
    degrees = np.load(output / "item_train_degree.npy")
    result = taxonomy.build_taxonomy(item_paths, degrees, spec["root_category"], tax_cfg["merge_threshold"])
    directory = output / "taxonomy"
    for level in ("leaf", "level2", "root"):
        common.save_npy(directory / "item_{}.npy".format(level), result[level])
    common.save_npy(directory / "valid.npy", result["valid"])
    common.save_npy(directory / "status.npy", result["status"])
    common.save_npy(directory / "leaf_to_level2.npy", result["leaf_to_level2"])
    common.write_json(directory / "names.json", result["names"])
    statistics = dict(result["statistics"])
    statistics["status_codes"] = taxonomy.STATUS
    statistics["rule"] = tax_cfg
    statistics["sources_sha256"] = {"item_paths.json": common.sha256_file(output / "metadata" / "item_paths.json"),
                                    "item_train_degree.npy": common.sha256_file(output / "item_train_degree.npy")}
    statistics["files_sha256"] = {p.name: common.sha256_file(p) for p in sorted(directory.glob("*")) if p.suffix in (".npy",)}
    statistics["files_sha256"]["names.json"] = common.sha256_file(directory / "names.json")
    common.write_json(directory / "taxonomy_manifest.json", statistics)
    log("Taxonomy Built: leaves={} level2={} coverage={}% (train items {}%)".format(
        statistics["levels"]["leaf"], statistics["levels"]["level2"], statistics["coverage_percent"],
        statistics["coverage_train_percent"]))
    return statistics


def group_statistics(output, evaluation):
    degrees = np.load(output / "item_train_degree.npy")
    stats = {}
    for group, (low, high) in evaluation["groups"].items():
        mask = (degrees >= low) & ((degrees <= high) if high is not None else True)
        stats[group] = int(mask.sum())
    stats["cold_0"] = int((degrees == 0).sum())
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--force", action="store_true", help="rebuild the split (ONLY before the protocol is frozen)")
    parser.add_argument("--skip-metadata", action="store_true", help="build the split only")
    parser.add_argument("--refresh-metadata", action="store_true", help="re-merge the metadata (the split is kept)")
    args = parser.parse_args(argv)
    REFRESH_METADATA[0] = args.refresh_metadata
    config, spec = common.dataset_config(args.dataset)
    output = common.processed_dir(args.dataset)
    output.mkdir(parents=True, exist_ok=True)
    runtime.configure_logging(output / "prepare.log")
    log("Start Preparation: dataset={}".format(args.dataset))
    split_manifest = build_split(args.dataset, config, spec, output, args.force)
    if args.skip_metadata:
        return 0
    meta_summary = build_metadata(args.dataset, config, spec, output, args.force)
    tax_stats = build_taxonomy(args.dataset, config, spec, output)
    evaluation = common.load_config("experiment")["evaluation"]
    manifest = {"dataset": args.dataset, "split": split_manifest["counts"],
                "split_sha256": split_manifest["split_sha256"],
                "metadata_coverage_percent": meta_summary["coverage_percent"],
                "taxonomy_levels": tax_stats["levels"], "taxonomy_coverage_percent": tax_stats["coverage_percent"],
                "taxonomy_status_counts": tax_stats["status_counts"],
                "catalog_items_by_group": group_statistics(output, evaluation)}
    common.write_json(output / "manifest.json", manifest)
    from taxsem.data import export
    table = export.export(args.dataset)
    log("Tables Exported: rows={} (data/processed/{}/table/)".format(table["rows"], args.dataset))
    log("Dataset Prepared: {}".format(json.dumps(manifest, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

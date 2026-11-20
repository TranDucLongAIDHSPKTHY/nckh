"""Export readable tables (user id, item id, interaction, taxonomy columns) from the built files – for explanation and
checking.

    python -m taxsem.data.export --dataset amazon-book

Output in data/processed/<dataset>/table/:
- interactions.csv.gz: user_id, item_id, interaction, split, leaf_id, leaf, level2_id, level2
  (one row per interaction; interaction = 1 – implicit feedback: an interaction is a positive, Amazon ratings are not
  used; leaf_id = -1 when the item has no valid taxonomy label).
- items.csv: item_id, item_org_id (ASIN), train_degree, group (near_cold_1_5 / long_tail_6_10 / warm_gt10 / cold_0),
  taxonomy_valid, taxonomy_status, leaf_id, leaf, level2_id, level2, root, metadata_version.
- users.csv: user_id, user_org_id, train_degree, validation_count, test_count.
- table_manifest.json: row counts and hashes, checked against split_manifest.
The tables are only a presentation; the experiments read the split and taxonomy files directly (their hashes are frozen).
"""

import argparse
import csv
import gzip
import json
import logging
import sys

import numpy as np

from taxsem import common, runtime
from taxsem.data import interactions
from taxsem.data.dataset import read_split
from taxsem.data.taxonomy import STATUS

SPLITS = ("train", "validation", "test")
logger = logging.getLogger("taxsem")


def item_group(degree):
    if degree == 0:
        return "cold_0"
    if degree <= 5:
        return "near_cold_1_5"
    if degree <= 10:
        return "long_tail_6_10"
    return "warm_gt10"


def export(dataset):
    directory = common.processed_dir(dataset)
    split_manifest = common.read_json(directory / "split_manifest.json")
    tax_dir = directory / "taxonomy"
    leaf = np.load(tax_dir / "item_leaf.npy")
    level2 = np.load(tax_dir / "item_level2.npy")
    valid = np.load(tax_dir / "valid.npy")
    status = np.load(tax_dir / "status.npy")
    names = common.read_json(tax_dir / "names.json")
    status_name = {code: name for name, code in STATUS.items()}
    degree = np.load(directory / "item_train_degree.npy")
    items_org = interactions.read_id_list(directory / "item_list.txt")
    users_org = interactions.read_id_list(directory / "user_list.txt")
    versions = {}
    decisions = directory / "metadata" / "decisions.jsonl"
    if decisions.is_file():
        with decisions.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                versions[int(row["item_id"])] = row.get("selected_version") or ""
    out = directory / "table"
    out.mkdir(parents=True, exist_ok=True)
    leaf_name = lambda i: names["leaf"][leaf[i]] if leaf[i] >= 0 else ""  # noqa: E731
    level2_name = lambda i: names["level2"][level2[i]] if level2[i] >= 0 else ""  # noqa: E731
    counts = {}
    per_user = {split: np.zeros(len(users_org), dtype=np.int64) for split in SPLITS}
    with gzip.open(out / "interactions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "item_id", "interaction", "split", "leaf_id", "leaf", "level2_id", "level2"])
        for split in SPLITS:
            users, item_ids = read_split(directory / "{}.txt".format(split))
            counts[split] = len(users)
            np.add.at(per_user[split], users, 1)
            for user, item in zip(users.tolist(), item_ids.tolist()):
                writer.writerow([user, item, 1, split, int(leaf[item]), leaf_name(item), int(level2[item]), level2_name(item)])
    for split in SPLITS:
        if counts[split] != split_manifest["counts"][split]:
            raise AssertionError("Row count of {} ({}) differs from split_manifest ({})".format(
                split, counts[split], split_manifest["counts"][split]))
    with (out / "items.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item_id", "item_org_id", "train_degree", "group", "taxonomy_valid", "taxonomy_status", "leaf_id",
                         "leaf", "level2_id", "level2", "root", "metadata_version"])
        for item in range(len(items_org)):
            writer.writerow([item, items_org[item], int(degree[item]), item_group(int(degree[item])), int(valid[item]),
                             status_name[int(status[item])], int(leaf[item]), leaf_name(item), int(level2[item]),
                             level2_name(item), names["root"][0] if valid[item] else "", versions.get(item, "")])
    with (out / "users.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "user_org_id", "train_degree", "validation_count", "test_count"])
        for user in range(len(users_org)):
            writer.writerow([user, users_org[user], int(per_user["train"][user]), int(per_user["validation"][user]),
                             int(per_user["test"][user])])
    manifest = {"dataset": dataset, "rows": counts, "items": len(items_org), "users": len(users_org),
                "interaction": "implicit feedback: 1 = an interaction (review/purchase); ratings are not used",
                "split_sha256": split_manifest["split_sha256"],
                "files_sha256": {p.name: common.sha256_file(p) for p in sorted(out.glob("*")) if p.suffix in (".gz", ".csv")}}
    common.write_json(out / "table_manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args(argv)
    runtime.configure_logging()
    manifest = export(args.dataset)
    logger.info("Tables Exported: %s", json.dumps({k: manifest[k] for k in ("dataset", "rows", "items", "users")},
                                                  ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

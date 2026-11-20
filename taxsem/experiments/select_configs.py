"""Selection step – Choose w by the frozen rule (validation only) for every (dataset, model, seed, arm, level, source,
threshold).

    python -m taxsem.experiments.select_configs [--smoke]

Output: results/<dataset>/selection.csv (its hash in results/<dataset>/selection.sha256) and selection.log.
"""

import argparse
import collections
import csv
import logging
import sys

from taxsem import common, runtime
from taxsem.experiments.context import result_path
from taxsem.prior import selection

logger = logging.getLogger("taxsem")


def read_rows(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select_dataset(rows, sel):
    thresholds = [sel["primary_threshold"]] + list(sel["sensitivity_thresholds"])
    by_checkpoint = collections.defaultdict(list)
    for row in rows:
        by_checkpoint[(row["model"], int(row["seed"]))].append(row)
    chosen = []
    for (model, seed), group in sorted(by_checkpoint.items()):
        base = next(r for r in group if r["arm"] == "base")
        d11_rows = [r for r in group if r["arm"] == "d11"]
        configs = collections.defaultdict(list)
        for row in group:
            if row["arm"] in ("additive", "direction", "direction_d11"):
                configs[(row["arm"], row["level"], row["source"])].append(row)
        for threshold in thresholds:
            label = {"threshold": threshold, "primary": int(threshold == sel["primary_threshold"])}
            if d11_rows:
                # When w = 0 wins, select() returns the base row; relabel it so that the D11 cell keeps its arm.
                pick = selection.select(d11_rows, base, threshold, sel["constraint"], sel["objective"])
                chosen.append(dict(pick, arm="d11", level="-", source="-", **label))
            for (arm, level, source), candidates in sorted(configs.items()):
                zero = None
                if arm == "direction_d11":
                    w_d11 = float(candidates[0]["w_d11"])
                    zero = base if w_d11 == 0 else next(r for r in d11_rows if float(r["w"]) == w_d11)
                    zero = dict(zero, arm=arm, level=level, source=source, w_d11=candidates[0]["w_d11"])
                pick = selection.select(candidates, base, threshold, sel["constraint"], sel["objective"], zero)
                chosen.append(dict(pick, arm=arm, level=level, source=source, **label))
    return chosen


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=experiment["datasets"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    runtime.configure_logging()
    for dataset_name in args.datasets:
        source = result_path(dataset_name, "validation_sweep.csv", args.smoke)
        if not source.is_file():
            logger.info("Skip Selection: dataset=%s (%s does not exist)", dataset_name, source)
            continue
        handler = runtime.add_file_handler(result_path(dataset_name, "selection.log", args.smoke))
        try:
            chosen = select_dataset(read_rows(source), experiment["selection"])
            output = result_path(dataset_name, "selection.csv", args.smoke)
            fields = ["threshold", "primary"] + [k for k in chosen[0] if k not in ("threshold", "primary")]
            with output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(chosen)
            digest = common.sha256_file(output)
            output.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
            logger.info("Selection Written: dataset=%s rows=%d thresholds=%s file=%s sha256=%s", dataset_name,
                        len(chosen), sorted({c["threshold"] for c in chosen}), output, digest)
        finally:
            runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

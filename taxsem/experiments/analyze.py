"""Statistics step – Statistical analysis of the test results (after the test step).

    python -m taxsem.experiments.analyze

- Primary test family (configs/experiment.json → statistics.primary_family): {real − shuffle, real − K-means} × {LT, NC},
  Recall@20, additive arm, leaf level, LightGCN, Amazon-Book, main selection threshold. Value of each user = mean over
  the seeds; control = mean over the replicates (5 shuffles / 3 K-means) and the seeds. Paired per-user sign-flip test,
  Holm over the 4 comparisons, 95% bootstrap interval; practical threshold 2% relative.
- Replication on the other datasets (statistics.replication): the same comparisons, outside the Holm family.
- "Replicated" criteria, declared in advance (results/statistics_replication.csv): on each replication dataset,
  (real − shuffle) and (real − K-means) have the same sign as on the primary dataset, for every group of the family;
  and D11 >= taxonomy (family arm and level, real labels) on LT Recall@20.
- Secondary analyses (statistics_secondary.csv), every model, main threshold, LT / NC / overall, paired per-user
  difference with a 95% bootstrap interval and no p-value (descriptive): conclusion (a) real − shuffle and real − root,
  (b) real − K-means, in the additive and direction arms, for the leaf, level 2 and leaf + parent levels (RQ2);
  (c) direction_d11 − D11; and the 2×2 design (direction − base, D11 − base, direction_d11 − direction).
- Descriptive table: every (arm, level, source kind) × threshold, mean over the seeds.
Output: results/<dataset>/statistics_contrasts.csv, statistics_secondary.csv, statistics_descriptive.csv,
statistics.log; results/statistics_replication.csv.
"""

import argparse
import collections
import csv
import logging
import sys

import numpy as np

from taxsem import common, runtime
from taxsem.experiments.context import result_path
from taxsem.experiments.final_test import config_id
from taxsem.stats import paired

logger = logging.getLogger("taxsem")


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_kind(source):
    return source.split("_s")[0] if source not in ("-", "real") else source


def per_user_values(dataset, model, seeds, keys_by_seed, group, metric):
    """Per-user metric averaged over the seeds; keys_by_seed: {seed: [config_id, ...]} (averaged over the list)."""
    users_ref, stacked = None, []
    for seed in seeds:
        store = np.load(result_path(dataset, "test_per_user") / "{}_seed{}.npz".format(model, seed))
        users = store["users::{}".format(group)]
        if users_ref is None:
            users_ref = users
        elif not np.array_equal(users, users_ref):
            raise RuntimeError("The users of group {} differ between seeds".format(group))
        values = [store["{}::{}::{}".format(key, group, metric)] for key in keys_by_seed[seed]]
        stacked.append(np.mean(values, axis=0))
    return users_ref, np.mean(stacked, axis=0)


def selected_keys(selection, model, arm, level, kind, threshold):
    keys = collections.defaultdict(list)
    for row in selection:
        if (row["model"] == model and row["arm"] == arm and row["level"] == level and float(row["threshold"]) == threshold
                and source_kind(row["source"]) == kind):
            keys[int(row["seed"])].append(config_id(row["arm"], row["level"], row["source"], row["w"], row["w_d11"]))
    return keys


BASE_KEY = config_id("base", "-", "-", "0", "0")
SECONDARY_GROUPS = ("long_tail_1_10", "near_cold_1_5", "overall")
SECONDARY_LEVELS = ("leaf", "level2", "leaf_parent")


def cell_keys(selection, model, seeds, cell, threshold):
    """cell = (arm, level, source kind); the base model is ("base", "-", "-")."""
    arm, level, kind = cell
    if arm == "base":
        return {seed: [BASE_KEY] for seed in seeds}
    keys = selected_keys(selection, model, arm, level, kind, threshold)
    missing = [seed for seed in seeds if not keys.get(seed)]
    if missing:
        raise RuntimeError("No selected configuration for {} {} at threshold {} (seeds {})".format(
            model, cell, threshold, missing))
    return keys


def secondary_cells():
    """(analysis, contrast, cell A, cell B); the difference is A − B. Declared in advance (protocol section 11)."""
    specs = []
    for arm in ("additive", "direction"):
        for level in SECONDARY_LEVELS:
            real = (arm, level, "real")
            specs.append(("{} {} (a)".format(arm, level), "real-shuffle", real, (arm, level, "shuffle")))
            specs.append(("{} {} (a)".format(arm, level), "real-root", real, (arm, "root", "real")))
            specs.append(("{} {} (b)".format(arm, level), "real-kmeans", real, (arm, level, "kmeans")))
    for level in SECONDARY_LEVELS:
        both = ("direction_d11", level, "real")
        specs.append(("2x2 {} (c)".format(level), "direction_d11-d11", both, ("d11", "-", "-")))
        specs.append(("2x2 {}".format(level), "direction_d11-direction", both, ("direction", level, "real")))
        specs.append(("2x2 {}".format(level), "direction-base", ("direction", level, "real"), ("base", "-", "-")))
    specs.append(("2x2", "d11-base", ("d11", "-", "-"), ("base", "-", "-")))
    return specs


def secondary(dataset, models, stats_cfg, seeds, threshold):
    selection = read_csv(result_path(dataset, "selection.csv"))
    metric = "recall@20"
    rows = []
    for model in models:
        for analysis, contrast, cell_a, cell_b in secondary_cells():
            keys_a = cell_keys(selection, model, seeds, cell_a, threshold)
            keys_b = cell_keys(selection, model, seeds, cell_b, threshold)
            for group in SECONDARY_GROUPS:
                users_a, values_a = per_user_values(dataset, model, seeds, keys_a, group, metric)
                users_b, values_b = per_user_values(dataset, model, seeds, keys_b, group, metric)
                if not np.array_equal(users_a, users_b):
                    raise RuntimeError("The users differ between the two cells of {}".format(contrast))
                diff = values_a - values_b
                low, high = paired.bootstrap_ci(diff, stats_cfg["bootstrap"], stats_cfg["confidence"],
                                                stats_cfg["random_seed"])
                rows.append({"dataset": dataset, "model": model, "analysis": analysis, "contrast": contrast,
                             "a": "/".join(cell_a), "b": "/".join(cell_b), "group": group, "metric": metric,
                             "users": len(diff), "value_a": values_a.mean(), "value_b": values_b.mean(),
                             "difference": diff.mean(),
                             "relative": diff.mean() / values_b.mean() if values_b.mean() else float("nan"),
                             "ci_low": low, "ci_high": high, "threshold": threshold})
    return rows


def d11_versus_taxonomy(dataset, family, seeds, threshold):
    """Mean LT Recall@20 of D11 alone and of the taxonomy (family arm and level, real labels)."""
    selection = read_csv(result_path(dataset, "selection.csv"))
    group, model = "long_tail_1_10", family["model"]
    _, d11 = per_user_values(dataset, model, seeds, cell_keys(selection, model, seeds, ("d11", "-", "-"), threshold),
                             group, "recall@20")
    real_cell = (family["arm"], family["source"], "real")
    _, real = per_user_values(dataset, model, seeds, cell_keys(selection, model, seeds, real_cell, threshold), group,
                              "recall@20")
    return float(d11.mean()), float(real.mean())


def replication(primary_dataset, primary_rows, dataset, rows, family, seeds, threshold):
    """The criteria declared in advance; the dataset counts as replicated only if every criterion holds."""
    reference = {(r["contrast"], r["group"]): r["difference"] for r in primary_rows}
    out = []
    for row in rows:
        expected = reference[(row["contrast"], row["group"])]
        out.append({"dataset": dataset, "reference_dataset": primary_dataset, "criterion": "same sign",
                    "contrast": row["contrast"], "group": row["group"], "reference_value": expected,
                    "value": row["difference"], "met": int(np.sign(expected) == np.sign(row["difference"]))})
    d11, real = d11_versus_taxonomy(dataset, family, seeds, threshold)
    out.append({"dataset": dataset, "reference_dataset": primary_dataset, "criterion": "D11 >= taxonomy on LT",
                "contrast": "d11 vs {}/{}/real".format(family["arm"], family["source"]), "group": "long_tail_1_10",
                "reference_value": real, "value": d11, "met": int(d11 >= real)})
    replicated = int(all(r["met"] for r in out))
    for r in out:
        r["replicated"] = replicated
    return out


def contrasts(dataset, family, stats_cfg, seeds, threshold, adjust):
    selection = read_csv(result_path(dataset, "selection.csv"))
    metric = "recall@20"
    rows = []
    for contrast in family["contrasts"]:
        control_kind = contrast.split("-")[1]
        for group in family["groups"]:
            real = selected_keys(selection, family["model"], family["arm"], family["source"], "real", threshold)
            control = selected_keys(selection, family["model"], family["arm"], family["source"], control_kind, threshold)
            _, real_values = per_user_values(dataset, family["model"], seeds, real, group, metric)
            _, control_values = per_user_values(dataset, family["model"], seeds, control, group, metric)
            diff = real_values - control_values
            low, high = paired.bootstrap_ci(diff, stats_cfg["bootstrap"], stats_cfg["confidence"], stats_cfg["random_seed"])
            rows.append({"dataset": dataset, "model": family["model"], "arm": family["arm"], "level": family["source"],
                         "contrast": contrast, "group": group, "metric": metric, "users": len(diff),
                         "real": real_values.mean(), "control": control_values.mean(), "difference": diff.mean(),
                         "relative": diff.mean() / control_values.mean() if control_values.mean() else float("nan"),
                         "ci_low": low, "ci_high": high,
                         "p": paired.sign_flip_pvalue(diff, stats_cfg["permutations"], stats_cfg["random_seed"])})
    if adjust:
        for row, p in zip(rows, paired.holm([r["p"] for r in rows])):
            row["p_holm"] = p
    for row in rows:
        row["practical"] = int(abs(row["relative"]) >= stats_cfg["practical_threshold_relative"])
    return rows


def descriptive(dataset, selection, test_rows):
    by_config = {(r["model"], int(r["seed"]), r["config"]): r for r in test_rows}
    cells = collections.defaultdict(list)
    for row in selection:
        key = config_id(row["arm"], row["level"], row["source"], row["w"], row["w_d11"])
        test = by_config[(row["model"], int(row["seed"]), key)]
        cells[(row["model"], row["arm"], row["level"], source_kind(row["source"]), row["threshold"])].append(test)
    for model in {r["model"] for r in test_rows}:
        base = [r for r in test_rows if r["model"] == model and r["arm"] == "base"]
        cells[(model, "base", "-", "-", "-")] = base
    out = []
    for (model, arm, level, kind, threshold), group in sorted(cells.items()):
        row = {"dataset": dataset, "model": model, "arm": arm, "level": level, "source": kind, "threshold": threshold,
               "n": len(group)}
        for column in ("R20_overall", "R20_long_tail_1_10", "R20_near_cold_1_5", "R20_warm_gt10", "N20_overall",
                       "N20_long_tail_1_10"):
            row[column] = float(np.mean([float(g[column]) for g in group]))
        out.append(row)
    return out


def write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    runtime.configure_logging()
    stats_cfg = experiment["statistics"]
    seeds = experiment["seeds"]
    threshold = experiment["selection"]["primary_threshold"]
    family = stats_cfg["primary_family"]
    contrast_rows = {}
    for dataset in experiment["datasets"]:
        if not result_path(dataset, "test_metrics.csv").is_file():
            logger.info("Skip Statistics: dataset=%s (test not opened)", dataset)
            continue
        handler = runtime.add_file_handler(result_path(dataset, "statistics.log"))
        try:
            primary = dataset == family["dataset"]
            spec = dict(family, dataset=dataset)
            rows = contrasts(dataset, spec, stats_cfg, seeds, threshold, adjust=primary)
            roles = stats_cfg.get("replication", {}).get("datasets", {})
            for row in rows:
                row["role"] = "primary" if primary else "replication: " + roles.get(dataset, "")
            write(result_path(dataset, "statistics_contrasts.csv"), rows)
            contrast_rows[dataset] = rows
            secondary_rows = secondary(dataset, experiment["models"], stats_cfg, seeds, threshold)
            write(result_path(dataset, "statistics_secondary.csv"), secondary_rows)
            logger.info("Secondary Analyses: dataset=%s rows=%d (bootstrap intervals, no p-values)", dataset,
                        len(secondary_rows))
            selection = read_csv(result_path(dataset, "selection.csv"))
            write(result_path(dataset, "statistics_descriptive.csv"),
                  descriptive(dataset, selection, read_csv(result_path(dataset, "test_metrics.csv"))))
            for row in rows:
                logger.info("Contrast: dataset=%s %s group=%s %s diff=%+.5f (%+.1f%%) CI=[%+.5f, %+.5f] p=%.4f%s", dataset,
                            row["contrast"], row["group"], row["metric"], row["difference"], 100 * row["relative"],
                            row["ci_low"], row["ci_high"], row["p"],
                            " p_holm={:.4f}".format(row["p_holm"]) if "p_holm" in row else "")
        finally:
            runtime.remove_handler(handler)
    primary_dataset = family["dataset"]
    if primary_dataset not in contrast_rows:
        logger.info("Skip Replication: the primary dataset %s has no test results", primary_dataset)
        return 0
    replication_rows = []
    for dataset, rows in contrast_rows.items():
        if dataset != primary_dataset:
            replication_rows += replication(primary_dataset, contrast_rows[primary_dataset], dataset, rows,
                                            dict(family, dataset=dataset), seeds, threshold)
    write(common.RESULT_DIR / "statistics_replication.csv", replication_rows)
    for dataset in sorted({r["dataset"] for r in replication_rows}):
        rows = [r for r in replication_rows if r["dataset"] == dataset]
        logger.info("Replication: dataset=%s replicated=%d criteria met %d/%d (%s)", dataset, rows[0]["replicated"],
                    sum(r["met"] for r in rows), len(rows),
                    "; ".join("{} {} {}={}".format(r["criterion"], r["contrast"], r["group"], r["met"]) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

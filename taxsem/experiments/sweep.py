"""Sweep step – Sweep w on VALIDATION for every arm and every label source; every row is written at once (the sweep
resumes if it is interrupted).

    python -m taxsem.experiments.sweep                                   # everything, in priority order
    python -m taxsem.experiments.sweep --datasets amazon-book --models LightGCN --arms base additive d11
    python -m taxsem.experiments.sweep --smoke ...                        # trial run before the freeze (results/smoke/)
    python -m taxsem.experiments.sweep --sensitivity                      # the taxonomy sensitivity variants

Priority order (declared in advance): datasets as in configs/experiment.json; LightGCN before SimGCL; seeds in the
configured order; arms base → additive (leaf, level 2, leaf + parent, root) → d11 → direction → direction_d11.
The direction_d11 arm uses w_d11 = the w chosen in the d11 arm with the main threshold, separately for every seed.
With --sensitivity only the levels and arms declared in configs/experiment.json → taxonomy_sensitivity are swept (the base
model and the additive arm at the leaf and level-2 levels), on the variant taxonomy of each dataset and on its coverage
placebos.
Output: results/<dataset>/validation_sweep.csv and validation_sweep.log (results/<dataset>/sensitivity_<view>/ with
--sensitivity, one folder for the variant and one for each placebo).
"""

import argparse
import csv
import logging
import sys
import time

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator, flat_row
from taxsem.experiments.context import LEVELS, Context, result_path, sensitivity_views
from taxsem.taxprior import selection
from taxsem.protocol import freeze

logger = logging.getLogger("taxsem")
KEY_FIELDS = ["dataset", "model", "seed", "arm", "level", "source", "w", "w_d11"]


def key_of(row):
    return tuple(str(row[k]) for k in KEY_FIELDS)


def fmt(value):
    return "{:.4g}".format(float(value))


class Sheet:
    """CSV appended row by row; existing keys are read back so that a resumed sweep skips them."""

    def __init__(self, path, metric_fields):
        self.path = path
        self.fields = KEY_FIELDS + ["seconds"] + metric_fields
        self.rows = []
        if path.is_file():
            with path.open("r", encoding="utf-8", newline="") as stream:
                self.rows = list(csv.DictReader(stream))
        self.done = {key_of(r) for r in self.rows}
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        self.stream = path.open("a", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=self.fields)
        if new:
            self.writer.writeheader()

    def add(self, row):
        self.writer.writerow(row)
        self.stream.flush()
        self.rows.append({k: str(v) for k, v in row.items()})
        self.done.add(key_of(row))

    def close(self):
        self.stream.close()


def d11_choice(sheet, dataset, model, seed, threshold, sel):
    rows = [r for r in sheet.rows if r["dataset"] == dataset and r["model"] == model and int(r["seed"]) == seed]
    base = next(r for r in rows if r["arm"] == "base")
    d11_rows = [r for r in rows if r["arm"] == "d11"]
    return float(selection.select(d11_rows, base, threshold, sel["constraint"], sel["objective"])["w"]), base


def run_checkpoint(ctx, evaluator, sheet, weights, arms, levels):
    common_fields = {"dataset": ctx.dataset_name, "model": ctx.model, "seed": ctx.seed}
    memo = {}

    def evaluate(arm, level, source, w, w_d11=0.0):
        row = dict(common_fields, arm=arm, level=level or "-", source=source or "-", w=fmt(w), w_d11=fmt(w_d11))
        digest = ctx.source_digest(level, source) if source else "-"
        memo_key = (arm, level, digest, row["w"], row["w_d11"])
        if key_of(row) in sheet.done:
            return
        started = time.time()
        if memo_key in memo:
            metrics = memo[memo_key]            # same labels as a source already scored: same item vectors, same result
        else:
            items = ctx.item_vectors_for(arm, level, source, w, w_d11)
            metrics = flat_row(evaluator.evaluate(ctx.users, items), evaluator.ks)
            memo[memo_key] = metrics
        row.update(metrics, seconds=round(time.time() - started, 2))
        sheet.add(row)

    nonzero = [w for w in weights if float(w) != 0.0]
    evaluate("base", None, None, 0.0)
    keys = ctx.source_keys(levels, arm="direction")
    if "additive" in arms:
        additive_keys = ctx.source_keys(levels, arm="additive")
        for level, source in additive_keys:
            for w in nonzero:
                evaluate("additive", level, source, w)
        logger.info("Arm Finished: additive sources=%d", len(additive_keys))
    if "d11" in arms or "direction_d11" in arms:
        for w in nonzero:
            evaluate("d11", None, None, w)
        logger.info("Arm Finished: d11")
    if "direction" in arms:
        for level, source in keys:
            for w in nonzero:
                evaluate("direction", level, source, w)
        logger.info("Arm Finished: direction sources=%d", len(keys))
    if "direction_d11" in arms:
        sel = ctx.experiment["selection"]
        w_d11, _ = d11_choice(sheet, ctx.dataset_name, ctx.model, ctx.seed, sel["primary_threshold"], sel)
        logger.info("D11 Weight Selected: w_d11=%s (main threshold, this seed)", w_d11)
        for level, source in keys:
            for w in nonzero:
                evaluate("direction_d11", level, source, w, w_d11)
        logger.info("Arm Finished: direction_d11 sources=%d", len(keys))


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=experiment["datasets"])
    parser.add_argument("--models", nargs="+", default=experiment["models"])
    parser.add_argument("--seeds", nargs="+", type=int, default=experiment["seeds"])
    parser.add_argument("--arms", nargs="+", default=None,
                        help="default: every arm; with --sensitivity, the arms of taxonomy_sensitivity")
    parser.add_argument("--levels", nargs="+", default=None,
                        help="default: every level; with --sensitivity, the levels of taxonomy_sensitivity")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="trial runs only")
    parser.add_argument("--smoke", action="store_true",
                        help="trial run: no freeze required, uses smoke runs, writes to results/smoke/")
    parser.add_argument("--sensitivity", action="store_true",
                        help="sweep the taxonomy sensitivity variants and their coverage placebos (configs/experiment.json) "
                             "instead of the main taxonomy")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--device", default="auto", help=runtime.DEVICE_HELP)
    args = parser.parse_args(argv)
    runtime.configure_logging()
    sensitivity = experiment.get("taxonomy_sensitivity", {})
    if args.sensitivity:
        args.arms = args.arms or ["base"] + list(sensitivity["arms"])
        args.levels = args.levels or list(sensitivity["levels"])
    args.arms = args.arms or ["base", "additive", "d11", "direction", "direction_d11"]
    args.levels = args.levels or list(LEVELS)
    if not args.smoke:
        problems = freeze.check("full")
        if problems:
            raise SystemExit("The protocol is not frozen (full) or has changed: {}".format("; ".join(problems[:5])))
        if args.weights:
            raise SystemExit("--weights is for trial runs only (--smoke)")
    weights = args.weights or experiment["prior"]["weights"]
    ev_cfg = experiment["evaluation"]
    tag = "smoke" if args.smoke else args.tag
    for dataset_name in args.datasets:
        views = sensitivity_views(experiment, dataset_name) if args.sensitivity else [None]
        if not views:
            logger.info("Skip Sweep: dataset=%s has no taxonomy sensitivity variant", dataset_name)
            continue
        data = Dataset(dataset_name)
        evaluator = Evaluator(data, "validation", ks=ev_cfg["ks"], tiebreak_seed=ev_cfg["tiebreak_seed"], device=args.device)
        metric_fields = sorted(flat_row({g: {"recall@{}".format(k): 0 for k in ev_cfg["ks"]} | {"ndcg@{}".format(k): 0 for k in ev_cfg["ks"]}
                                         for g in evaluator.groups}, ev_cfg["ks"]))
        for variant in views:                                   # the main taxonomy, or the variant and its placebos
            sheet = Sheet(result_path(dataset_name, "validation_sweep.csv", args.smoke, variant), metric_fields)
            handler = runtime.add_file_handler(result_path(dataset_name, "validation_sweep.log", args.smoke, variant))
            logger.info("Start Sweep: dataset=%s taxonomy_variant=%s models=%s seeds=%s arms=%s levels=%s weights=%s "
                        "(validation only)", dataset_name, variant, args.models, args.seeds, args.arms, args.levels, weights)
            try:
                for model in args.models:
                    for seed in args.seeds:
                        logger.info("Start Checkpoint: dataset=%s model=%s seed=%d tag=%s", dataset_name, model, seed, tag)
                        started = time.time()
                        ctx = Context(dataset_name, model, seed, tag=tag, allow_smoke=args.smoke, dataset=data,
                                      variant=variant)
                        run_checkpoint(ctx, evaluator, sheet, weights, args.arms, args.levels)
                        logger.info("Checkpoint Finished: dataset=%s model=%s seed=%d rows=%d time=%s", dataset_name,
                                    model, seed, len(sheet.rows), runtime.format_duration(time.time() - started))
            finally:
                sheet.close()
                runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

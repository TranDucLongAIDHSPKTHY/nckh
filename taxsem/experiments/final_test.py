"""Test step – Open the test split ONCE for the configurations selected on validation (and the base models).

    python -m taxsem.experiments.final_test --dataset amazon-book
    python -m taxsem.experiments.final_test --dataset amazon-book --rerun-reason "machine shut down on 12/01"   # only if unavoidable

Requirements: the protocol is frozen at stage full and unchanged; selection.csv exists. Every opening is recorded in
results/test_registry.json (time, protocol hash, hash of the selection file). Every unique configuration is scored
once; per-user results are stored for the statistics step.
The taxonomy sensitivity variant of the dataset and its coverage placebos (configs/experiment.json →
taxonomy_sensitivity), if there are any, are scored in the SAME opening, each from its own selection file under
results/<dataset>/sensitivity_<view>/; the split is not opened if one of those selections is missing, because it could
not be added afterwards. The hash recorded in the registry is then
the hash of the hashes of the selection files.
Output: results/<dataset>/test_metrics.csv, results/<dataset>/test_per_user/<Model>_seed<k>.npz, test_manifest.json,
test.log (the same files, without the log, in results/<dataset>/sensitivity_<view>/ for each sensitivity view).
"""

import argparse
import contextlib
import csv
import logging
import sys
import time

import numpy as np

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator, flat_row
from taxsem.experiments.context import Context, result_path, sensitivity_views
from taxsem.protocol import freeze, testlock

logger = logging.getLogger("taxsem")


def config_id(arm, level, source, w, w_d11):
    return "{}|{}|{}|{}|{}".format(arm, level, source, w, w_d11)


def unique_configs(selection_rows, model, seed):
    configs = {config_id("base", "-", "-", "0", "0"): ("base", "-", "-", 0.0, 0.0)}
    for row in selection_rows:
        if row["model"] == model and int(row["seed"]) == seed:
            key = config_id(row["arm"], row["level"], row["source"], row["w"], row["w_d11"])
            configs[key] = (row["arm"], row["level"], row["source"], float(row["w"]), float(row["w_d11"]))
    return configs


def evaluate_checkpoint(ctx, evaluator, configs, writer):
    endpoint = ctx.experiment["evaluation"]["primary"]["group"]
    per_user = {}
    for group in ctx.data.group_masks:
        per_user["users::{}".format(group)] = None
    for key, (arm, level, source, w, w_d11) in configs.items():
        started = time.time()
        items = ctx.item_vectors_for(arm, None if level == "-" else level, None if source == "-" else source, w, w_d11)
        result = evaluator.evaluate(ctx.users, items, keep_per_user=True)
        row = {"dataset": ctx.dataset_name, "model": ctx.model, "seed": ctx.seed, "config": key, "arm": arm,
               "level": level, "source": source, "w": w, "w_d11": w_d11}
        row.update(flat_row(result, evaluator.ks))
        writer.writerow(row)
        for group, entry in result.items():
            users_key = "users::{}".format(group)
            if per_user.get(users_key) is None:
                per_user[users_key] = entry["per_user"]["users"]
            for metric, values in entry["per_user"].items():
                if metric != "users":
                    per_user["{}::{}::{}".format(key, group, metric)] = values
        logger.info("Test Evaluated: config=%s recall@20_overall=%.8f recall@20_%s=%.8f time=%.1fs", key,
                    result["overall"]["recall@20"], endpoint, result.get(endpoint, {}).get("recall@20", float("nan")),
                    time.time() - started)
    return {k: v for k, v in per_user.items() if v is not None}


def selection_digest(paths):
    """The hash of one selection file; for several files (main taxonomy + sensitivity variant), the hash of their hashes."""
    hashes = [common.sha256_file(path) for path in paths]
    return hashes[0] if len(hashes) == 1 else common.sha256_bytes("\n".join(hashes).encode("utf-8"))


def main(argv=None):
    experiment = common.load_config("experiment")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--rerun-reason", default=None)
    parser.add_argument("--device", default="auto", help=runtime.DEVICE_HELP)
    args = parser.parse_args(argv)
    runtime.configure_logging()
    problems = freeze.check("full")
    if problems:
        raise SystemExit("Test not opened: the protocol is not frozen (full) or has changed: {}".format(
            "; ".join(problems[:5])))
    sensitivity = sensitivity_views(experiment, args.dataset)
    views = [None] + sensitivity                            # the main taxonomy, then the variant and its placebos
    selection_paths = {view: result_path(args.dataset, "selection.csv", variant=view) for view in views}
    for view, path in selection_paths.items():
        if not path.is_file():
            raise SystemExit("{} does not exist. Run the sweep and selection steps first{} (the test split is opened "
                             "once, so every taxonomy must be selected before it is opened)."
                             .format(path, " (with --sensitivity for the taxonomy sensitivity variant and its placebos)" if view else ""))
    selection_rows = {}
    for view, path in selection_paths.items():
        with path.open("r", encoding="utf-8", newline="") as stream:
            selection_rows[view] = list(csv.DictReader(stream))
    selection_sha256 = selection_digest(list(selection_paths.values()))
    ev_cfg = experiment["evaluation"]
    handler = runtime.add_file_handler(result_path(args.dataset, "test.log"))
    logger.info("Start Test: dataset=%s taxonomies=%s protocol_full_hash=%s selection_sha256=%s rerun_reason=%s",
                args.dataset, ["main"] + sensitivity, freeze.current_hash("full"), selection_sha256,
                args.rerun_reason)
    run_id = "test_{}".format(args.dataset)
    outputs = {view: result_path(args.dataset, "test_metrics.csv", variant=view) for view in views}
    try:
        data = Dataset(args.dataset)
        with testlock.open_test(run_id, freeze.current_hash("full"), selection_sha256, args.rerun_reason):
            evaluator = Evaluator(data, "test", ks=ev_cfg["ks"], tiebreak_seed=ev_cfg["tiebreak_seed"], device=args.device)
            fields = ["dataset", "model", "seed", "config", "arm", "level", "source", "w", "w_d11"] + sorted(
                flat_row({g: {"recall@{}".format(k): 0 for k in ev_cfg["ks"]} | {"ndcg@{}".format(k): 0 for k in ev_cfg["ks"]}
                          for g in evaluator.groups}, ev_cfg["ks"]))
            with contextlib.ExitStack() as stack:
                writers = {}
                for view, output in outputs.items():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    stream = stack.enter_context(output.open("w", encoding="utf-8", newline=""))
                    writers[view] = csv.DictWriter(stream, fieldnames=fields)
                    writers[view].writeheader()
                for model in experiment["models"]:
                    for seed in experiment["seeds"]:
                        for view in views:
                            logger.info("Start Test Checkpoint: dataset=%s taxonomy_variant=%s model=%s seed=%d",
                                        args.dataset, view, model, seed)
                            ctx = Context(args.dataset, model, seed, dataset=data, variant=view)
                            per_user = evaluate_checkpoint(ctx, evaluator, unique_configs(selection_rows[view], model, seed),
                                                           writers[view])
                            path = result_path(args.dataset, "test_per_user", variant=view) / "{}_seed{}.npz".format(model, seed)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(path, **per_user)
        manifest = {"run_id": run_id, "protocol_full_hash": freeze.current_hash("full"),
                    "selection_sha256": selection_sha256, "test_csv_sha256": common.sha256_file(outputs[None]),
                    "registry_entry": testlock.registry().get(run_id)}
        if sensitivity:
            manifest["selection_sha256_main"] = common.sha256_file(selection_paths[None])
            manifest["taxonomy_sensitivity"] = {view: {"selection_sha256": common.sha256_file(selection_paths[view]),
                                                       "test_csv_sha256": common.sha256_file(outputs[view])}
                                                for view in sensitivity}
        common.write_json(result_path(args.dataset, "test_manifest.json"), manifest)
        logger.info("Test Finished: dataset=%s results=%s registry_entry=%s", args.dataset,
                    [str(path) for path in outputs.values()], run_id)
    except testlock.TestSplitLocked as error:
        logger.error("Test Refused: dataset=%s %s", args.dataset, error)
        raise
    finally:
        runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

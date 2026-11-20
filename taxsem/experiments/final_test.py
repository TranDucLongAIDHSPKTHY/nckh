"""Test step – Open the test split ONCE for the configurations selected on validation (and the base models).

    python -m taxsem.experiments.final_test --dataset amazon-book
    python -m taxsem.experiments.final_test --dataset amazon-book --rerun-reason "machine shut down on 12/01"   # only if unavoidable

Requirements: the protocol is frozen at stage full and unchanged; selection.csv exists. Every opening is recorded in
results/test_registry.json (time, protocol hash, hash of the selection file). Every unique configuration is scored
once; per-user results are stored for the statistics step.
Output: results/<dataset>/test_metrics.csv, results/<dataset>/test_per_user/<Model>_seed<k>.npz, test_manifest.json,
test.log.
"""

import argparse
import csv
import logging
import sys
import time

import numpy as np

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator, flat_row
from taxsem.experiments.context import Context, result_path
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
        logger.info("Test Evaluated: config=%s recall@20_overall=%.8f recall@20_lt=%.8f time=%.1fs", key,
                    result["overall"]["recall@20"], result.get("long_tail_1_10", {}).get("recall@20", float("nan")),
                    time.time() - started)
    return {k: v for k, v in per_user.items() if v is not None}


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
    selection_path = result_path(args.dataset, "selection.csv")
    if not selection_path.is_file():
        raise SystemExit("{} does not exist. Run the sweep and selection steps (sweep, select_configs) first."
                         .format(selection_path))
    with selection_path.open("r", encoding="utf-8", newline="") as stream:
        selection_rows = list(csv.DictReader(stream))
    ev_cfg = experiment["evaluation"]
    handler = runtime.add_file_handler(result_path(args.dataset, "test.log"))
    logger.info("Start Test: dataset=%s protocol_full_hash=%s selection_sha256=%s rerun_reason=%s", args.dataset,
                freeze.current_hash("full"), common.sha256_file(selection_path), args.rerun_reason)
    run_id = "test_{}".format(args.dataset)
    output = result_path(args.dataset, "test_metrics.csv")
    try:
        data = Dataset(args.dataset)
        with testlock.open_test(run_id, freeze.current_hash("full"), common.sha256_file(selection_path), args.rerun_reason):
            evaluator = Evaluator(data, "test", ks=ev_cfg["ks"], tiebreak_seed=ev_cfg["tiebreak_seed"], device=args.device)
            fields = ["dataset", "model", "seed", "config", "arm", "level", "source", "w", "w_d11"] + sorted(
                flat_row({g: {"recall@{}".format(k): 0 for k in ev_cfg["ks"]} | {"ndcg@{}".format(k): 0 for k in ev_cfg["ks"]}
                          for g in evaluator.groups}, ev_cfg["ks"]))
            with output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for model in experiment["models"]:
                    for seed in experiment["seeds"]:
                        logger.info("Start Test Checkpoint: dataset=%s model=%s seed=%d", args.dataset, model, seed)
                        ctx = Context(args.dataset, model, seed, dataset=data)
                        per_user = evaluate_checkpoint(ctx, evaluator, unique_configs(selection_rows, model, seed), writer)
                        path = result_path(args.dataset, "test_per_user") / "{}_seed{}.npz".format(model, seed)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path, **per_user)
        common.write_json(result_path(args.dataset, "test_manifest.json"), {
            "run_id": run_id, "protocol_full_hash": freeze.current_hash("full"),
            "selection_sha256": common.sha256_file(selection_path), "test_csv_sha256": common.sha256_file(output),
            "registry_entry": testlock.registry().get(run_id)})
        logger.info("Test Finished: dataset=%s results=%s registry_entry=%s", args.dataset, output, run_id)
    except testlock.TestSplitLocked as error:
        logger.error("Test Refused: dataset=%s %s", args.dataset, error)
        raise
    finally:
        runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

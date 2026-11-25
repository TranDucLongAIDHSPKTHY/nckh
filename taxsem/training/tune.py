"""Base-model parameter sweep on VALIDATION (configs/<Model>.txt → tuning), with the seed tuning.seed only.

    python -m taxsem.training.tune --dataset amazon-book --model SimGCL

- Every grid value is trained with seed 42 (tag tune_<parameter>=<value>), with the same checkpoint selection as a main
  run.
- The value with the highest overall Recall@20 on validation is chosen; ties go to the smaller value.
- Writes log/<Model>/<dataset>/tuning.json and tuning.log. Main runs (taxsem.training.train, tag main) read the chosen
  value; the main seed-42 run reuses the tuning run of the chosen value (same seed, same configuration) instead of
  training again.
The test split is not evaluated.
"""

import argparse
import logging
import sys

from taxsem import common, runtime
from taxsem.training import train as train_lib
from taxsem.protocol import freeze

logger = logging.getLogger("taxsem")


def tuning_path(dataset, model):
    return common.LOG_DIR / model / dataset / "tuning.json"


def tune_tag(name, value):
    return "tune_{}={}".format(name, value)


def chosen_value(dataset, model):
    """(parameter name, chosen value, tag of the tuning run), or None when the model has no tuning."""
    spec = common.load_model_config(model).get("tuning")
    if not spec or not spec.get("enabled"):
        return None
    path = tuning_path(dataset, model)
    if not path.is_file():
        raise SystemExit("{} {}: the parameter sweep has not been run. Run first: python -m taxsem.training.tune "
                         "--dataset {} --model {}".format(dataset, model, dataset, model))
    record = common.read_json(path)
    return record["parameter"], record["chosen"], tune_tag(record["parameter"], record["chosen"])


def run(dataset, model, device=None):
    spec = common.load_model_config(model)["tuning"]
    (name, grid), = spec["grid"].items()
    seed = int(spec["seed"])
    handler = runtime.add_file_handler(common.LOG_DIR / model / dataset / "tuning.log")
    try:
        logger.info("Start Tuning: model=%s dataset=%s parameter=%s grid=%s seed=%d (validation only)", model, dataset,
                    name, grid, seed)
        results = []
        for value in grid:
            logger.info("Tuning Candidate: %s=%s", name, value)
            manifest = train_lib.train(dataset, model, seed, tune_tag(name, value), ["{}={}".format(name, value)],
                                       device=device)
            selected = manifest["selected_validation"]
            results.append({"value": value, "selected_epoch": manifest["selected_epoch"],
                            "validation_recall@20_overall": selected["overall"]["Recall@20"],
                            "validation_recall@20_lt": selected.get("long_tail_1_10", {}).get("Recall@20"),
                            "validation_recall@20_lt_within": selected.get("long_tail_1_10_within", {}).get("Recall@20")})
            logger.info("Tuning Result: %s=%s selected_epoch=%d recall@20_overall=%.8f", name, value,
                        manifest["selected_epoch"], selected["overall"]["Recall@20"])
        best = max(r["validation_recall@20_overall"] for r in results)
        chosen = min(r["value"] for r in results if r["validation_recall@20_overall"] == best)
        record = {"dataset": dataset, "model": model, "parameter": name, "grid": grid, "seed": seed,
                  "criterion": "overall Recall@20 on validation; ties go to the smaller value", "results": results,
                  "chosen": chosen, "protocol_base_hash": freeze.current_hash("base")}
        common.write_json(tuning_path(dataset, model), record)
        logger.info("Tuning Finished: chosen %s=%s (recall@20_overall=%.8f) record=%s", name, chosen, best,
                    tuning_path(dataset, model))
        return record
    finally:
        runtime.remove_handler(handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto", help=runtime.DEVICE_HELP)
    args = parser.parse_args(argv)
    runtime.configure_logging()
    problems = freeze.check("base")
    if problems:
        raise SystemExit("Stage base is not frozen or has changed: {}".format("; ".join(problems[:5])))
    run(args.dataset, args.model, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())

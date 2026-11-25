"""Optional step – Companion confirmation (protocol section 10): score the configurations selected and tested here once
more, on the held-out rows of the companion study, AFTER that study has opened its own sealed test under its own
protocol. It is not part of scripts/run_all.sh and is only needed to compare the two studies on the same test rows (for
example in a paper).

    python -m taxsem.experiments.companion_confirmation --held-out <its test_interactions.csv> \
        --companion-opening "<when and where the companion study opened its test>"

Requirements: the protocol is frozen (stage full) and unchanged; the test of this dataset has been opened here
(results/<dataset>/test_manifest.json); the file has the SHA-256 and the number of rows pinned in configs/datasets.json
(<dataset>.companion). It is scored once (results/test_registry.json, run_id companion_confirmation_<dataset>).
Candidates: every item except the user's train rows and the user's validation rows of the companion study (here: the
selection and the assessment halves). The same configurations as in the test step (main taxonomy, every threshold, the
base models) and the same evaluator; nothing selected, tested or concluded here is changed by it.
Output: results/<dataset>/companion_confirmation/: test_metrics.csv, test_per_user/<Model>_seed<k>.npz,
statistics_contrasts.csv (the primary family, its own Holm correction), manifest.json, confirmation.log.
"""

import argparse
import copy
import csv
import logging
import sys

import numpy as np
import scipy.sparse as sp

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator, flat_row
from taxsem.experiments import analyze, final_test
from taxsem.experiments.context import Context, result_path
from taxsem.protocol import freeze, testlock

logger = logging.getLogger("taxsem")


def read_held_out(path, num_users, num_items):
    """The companion study's held-out file (header user_id,item_id,split; split = test) as a CSR matrix."""
    users, items = [], []
    with open(path, "r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["user_id", "item_id", "split"]:
            raise SystemExit("{}: unexpected header (user_id,item_id,split expected)".format(path))
        for user, item, split in reader:
            if split != "test":
                raise SystemExit("{}: a row is not a test row: {},{},{}".format(path, user, item, split))
            users.append(int(user))
            items.append(int(item))
    matrix = sp.csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)), shape=(num_users, num_items))
    matrix.sum_duplicates()
    return matrix, len(users)


def confirmation_view(data, held_out):
    """The dataset as the companion study sees its test: targets = its held-out rows; removed = train + all of its
    validation rows (the selection and the assessment halves here)."""
    validation = (data.matrices["validation"] + data.matrices["test"]).tocsr()
    for name, part in (("train", data.train), ("validation", validation)):
        if held_out.multiply(part).nnz:
            raise SystemExit("The held-out rows overlap the {} rows: this is not the companion split".format(name))
    view = copy.copy(data)
    view.matrices = dict(data.matrices, validation=validation, test=held_out)
    return view


def main(argv=None):
    experiment = common.load_config("experiment")
    settings = experiment["companion_confirmation"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=settings["dataset"])
    parser.add_argument("--held-out", required=True, help="the companion study's sealed test file")
    parser.add_argument("--companion-opening", required=True,
                        help="when and where the companion study opened its test (recorded in the manifest)")
    parser.add_argument("--device", default="auto", help=runtime.DEVICE_HELP)
    args = parser.parse_args(argv)
    runtime.configure_logging()
    problems = freeze.check("full")
    if problems:
        raise SystemExit("Not scored: the protocol is not frozen (full) or has changed: {}".format("; ".join(problems[:5])))
    try:
        _, spec = common.dataset_config(args.dataset)
    except KeyError as error:
        raise SystemExit(str(error))
    companion = spec.get("companion")
    if not companion:
        raise SystemExit("{} has no companion split (configs/datasets.json)".format(args.dataset))
    if not result_path(args.dataset, "test_manifest.json").is_file():
        raise SystemExit("The test of {} has not been opened here yet: the confirmation comes after it".format(args.dataset))
    digest = common.sha256_file(args.held_out)
    if digest != companion["held_out_sha256"]:
        raise SystemExit("{} does not match the pinned held_out_sha256 ({} != {})".format(
            args.held_out, digest, companion["held_out_sha256"]))
    folder = result_path(args.dataset, "companion_confirmation")
    folder.mkdir(parents=True, exist_ok=True)
    handler = runtime.add_file_handler(folder / "confirmation.log")
    try:
        data = Dataset(args.dataset)
        held_out, rows = read_held_out(args.held_out, data.num_users, data.num_items)
        if rows != int(companion["held_out_rows"]):
            raise SystemExit("{} rows, {} pinned".format(rows, companion["held_out_rows"]))
        view = confirmation_view(data, held_out)
        selection_path = result_path(args.dataset, "selection.csv")
        with selection_path.open("r", encoding="utf-8", newline="") as stream:
            selection = list(csv.DictReader(stream))
        selection_sha256 = common.sha256_file(selection_path)
        run_id = "companion_confirmation_{}".format(args.dataset)
        logger.info("Start Companion Confirmation: dataset=%s held_out=%s rows=%d sha256=%s companion_opening=%s",
                    args.dataset, args.held_out, rows, digest, args.companion_opening)
        ev_cfg = experiment["evaluation"]
        output = folder / "test_metrics.csv"
        with testlock.open_test(run_id, freeze.current_hash("full"), selection_sha256):
            evaluator = Evaluator(view, "test", ks=ev_cfg["ks"], tiebreak_seed=ev_cfg["tiebreak_seed"], device=args.device)
            fields = ["dataset", "model", "seed", "config", "arm", "level", "source", "w", "w_d11"] + sorted(
                flat_row({g: {"recall@{}".format(k): 0 for k in ev_cfg["ks"]} | {"ndcg@{}".format(k): 0 for k in ev_cfg["ks"]}
                          for g in evaluator.groups}, ev_cfg["ks"]))
            with output.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for model in experiment["models"]:
                    for seed in experiment["seeds"]:
                        ctx = Context(args.dataset, model, seed, dataset=data)
                        per_user = final_test.evaluate_checkpoint(ctx, evaluator,
                                                                  final_test.unique_configs(selection, model, seed), writer)
                        path = folder / "test_per_user" / "{}_seed{}.npz".format(model, seed)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path, **per_user)
        stats_cfg = experiment["statistics"]
        family = dict(stats_cfg["primary_family"], dataset=args.dataset)
        rows_out = analyze.contrasts(args.dataset, family, stats_cfg, experiment["seeds"],
                                     experiment["selection"]["primary_threshold"], adjust=True,
                                     folder=folder / "test_per_user")
        for row in rows_out:
            row["role"] = "companion confirmation (held-out rows of the companion study)"
        analyze.write(folder / "statistics_contrasts.csv", rows_out)
        common.write_json(folder / "manifest.json", {
            "run_id": run_id, "dataset": args.dataset, "held_out_sha256": digest, "held_out_rows": rows,
            "companion_opening": args.companion_opening, "protocol_full_hash": freeze.current_hash("full"),
            "selection_sha256": selection_sha256, "test_csv_sha256": common.sha256_file(output),
            "registry_entry": testlock.registry().get(run_id)})
        for row in rows_out:
            logger.info("Confirmation Contrast: %s group=%s diff=%+.5f (%+.1f%%) CI=[%+.5f, %+.5f] p=%.4f p_holm=%.4f",
                        row["contrast"], row["group"], row["difference"], 100 * row["relative"], row["ci_low"],
                        row["ci_high"], row["p"], row["p_holm"])
        logger.info("Companion Confirmation Finished: %s", folder)
    finally:
        runtime.remove_handler(handler)
    return 0


if __name__ == "__main__":
    sys.exit(main())

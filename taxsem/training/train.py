"""Train the base models (LightGCN, SimGCL – model classes copied from ID-GRec), select the checkpoint by overall
Recall@20 on VALIDATION, and export the frozen vectors.

    python -m taxsem.training.train --dataset amazon-book --model LightGCN --seed 42
    python -m taxsem.training.train --dataset video-games --model SimGCL --seed 42 --set ssl_lambda=0.5 --tag tune
    python -m taxsem.training.train ... --smoke 3        # 3-epoch trial run (marked smoke, never used for experiments)

The test split is not evaluated. Output: log/<Model>/<dataset>/<tag>/seed<seed>/
    training.log             log (time | level | module | message)
    config_resolved.json     resolved configuration (model parameters, data, checkpoint selection)
    environment.json         library versions, GPU, git commit, source-code hash
    validation_metrics.json  loss of every epoch and per-group validation metrics at the evaluated epochs
    best_validation_model.pt best state on validation
    last_model.pt            state at the latest evaluation (for resuming)
    vectors.npz              frozen user/item vectors of the best checkpoint
    run_manifest.json        run summary (status, times, selected epoch, metrics, hashes)
Running again in the same folder resumes from last_model.pt if the run is not completed.
"""

import argparse
import datetime
import json
import logging
import random
import sys
import time

import numpy as np
import torch

from taxsem import common, runtime
from taxsem.data.dataset import Dataset
from taxsem.eval.evaluator import Evaluator
from taxsem.nn import backbones
from taxsem.nn.backbones import MODELS
from taxsem.protocol import freeze

logger = logging.getLogger("taxsem")
KS = (10, 20)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NegativeSampler:
    """Uniform negatives over the whole catalogue, excluding the user's train positives (vectorised rejection sampling)."""

    def __init__(self, train_matrix, seed):
        coo = train_matrix.tocoo()
        self.users = coo.row.astype(np.int64)
        self.items = coo.col.astype(np.int64)
        self.num_items = train_matrix.shape[1]
        self.keys = np.sort(self.users * self.num_items + self.items)
        self.rng = np.random.default_rng(seed)

    def _is_positive(self, users, items):
        keys = users * self.num_items + items
        index = np.searchsorted(self.keys, keys)
        index[index >= len(self.keys)] = 0
        return self.keys[index] == keys

    def epoch(self):
        order = self.rng.permutation(len(self.users))
        users, positives = self.users[order], self.items[order]
        negatives = self.rng.integers(0, self.num_items, size=len(users))
        bad = self._is_positive(users, negatives)
        while bad.any():
            negatives[bad] = self.rng.integers(0, self.num_items, size=int(bad.sum()))
            bad[bad] = self._is_positive(users[bad], negatives[bad])
        return users, positives, negatives

    def state(self):
        return self.rng.bit_generator.state

    def restore(self, state):
        self.rng.bit_generator.state = state


SHARED_SETTINGS = ("selection", "negative_sampling")       # keys of configs/_common.txt that are not model parameters
MODEL_FILE_SETTINGS = ("tuning", "final_vector", "dataset_overrides")   # keys of configs/<Model>.txt that are not either


def model_config(model_name, overrides, dataset=None):
    """(what every model shares, the parameters of `model_name`). The parameters are inherited: the training keys of
    configs/_common.txt, then the keys of configs/<model_name>.txt, then the overrides of the dataset, then those given on
    the command line."""
    shared = common.load_model_common()
    config = {k: shared[k] for k in SHARED_SETTINGS}
    spec = common.load_model_config(model_name)
    params = {k: v for k, v in shared.items() if k not in SHARED_SETTINGS}
    params.update({k: v for k, v in spec.items() if k not in MODEL_FILE_SETTINGS})
    params.update(spec.get("dataset_overrides", {}).get(dataset, {}))
    for item in overrides or []:
        key, value = item.split("=", 1)
        if key not in params:
            raise KeyError("Parameter {} is not in configs/{}.txt".format(key, model_name))
        params[key] = type(params[key])(json.loads(value)) if not isinstance(params[key], str) else value
    return config, params


def run_directory(dataset, model, tag, seed):
    return common.LOG_DIR / model / dataset / tag / "seed{}".format(seed)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def metrics_table(result):
    """Evaluator result → {group: {"Recall@k", "NDCG@k", "n_users"}} (the format stored in validation_metrics.json)."""
    table = {}
    for group, entry in result.items():
        row = {"n_users": entry["users"]}
        for k in KS:
            row["Recall@{}".format(k)] = entry["recall@{}".format(k)]
            row["NDCG@{}".format(k)] = entry["ndcg@{}".format(k)]
        table[group] = row
    return table


def validate(model, evaluator, selection):
    users, items = backbones.final_vectors(model)
    result = evaluator.evaluate(users.cpu().numpy(), items.cpu().numpy())
    value = result[selection["group"]]["{}@{}".format(selection["metric"], selection["k"])]
    return value, metrics_table(result)


def log_validation(epoch, table):
    overall = table["overall"]
    logger.info("Validation Metrics: epoch=%d recall@%s=%s ndcg@%s=%s", epoch, list(KS),
                [round(overall["Recall@{}".format(k)], 8) for k in KS], list(KS),
                [round(overall["NDCG@{}".format(k)], 8) for k in KS])
    groups = " ".join("{}={:.8f}".format(g, row["Recall@20"]) if row["n_users"] else "{}=n/a".format(g)
                      for g, row in table.items() if g != "overall")
    logger.info("Validation Groups: epoch=%d recall@20 %s", epoch, groups)


def train(dataset_name, model_name, seed, tag="main", overrides=None, smoke=None, device=None):
    config, params = model_config(model_name, overrides, dataset_name)
    selection = config["selection"]
    output = run_directory(dataset_name, model_name, tag, seed)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    if manifest_path.is_file() and common.read_json(manifest_path).get("status") == "completed" and not smoke:
        logger.info("Run already completed: %s", output)
        return common.read_json(manifest_path)
    log_path = output / "training.log"
    handler = runtime.add_file_handler(log_path)
    try:
        return _train(dataset_name, model_name, seed, tag, params, selection, smoke, device, output, log_path)
    finally:
        runtime.remove_handler(handler)


def _train(dataset_name, model_name, seed, tag, params, selection, smoke, device, output, log_path):
    started_wall, started_utc = time.time(), utc_now()
    logger.info("Start Training: model=%s dataset=%s seed=%d tag=%s", model_name, dataset_name, seed, tag)
    logger.info("Training log: %s", log_path)
    device = runtime.resolve_device(device)
    logger.info("Device: %s%s", device,
                " ({})".format(torch.cuda.get_device_name(device)) if device.type == "cuda" else "")
    set_seed(seed)
    logger.info("Random seed: %d", seed)
    data = Dataset(dataset_name)
    logger.info("Dataset statistics: users=%d items=%d train=%d validation=%d role=%s (test split not used)",
                data.num_users, data.num_items, data.train.nnz, data.matrices["validation"].nnz,
                "smoke" if smoke else "experiment")
    logger.info("Dataset Loaded: %s", data.directory)
    model = backbones.build(model_name, data, params, device)
    logger.info("Model Initialized: %s on %s", model_name, device)
    resolved = dict(params, dataset=dataset_name, model=model_name, seed=int(seed), tag=tag, ks=list(KS),
                    selection="{} {}@{}".format(selection["group"], selection["metric"], selection["k"]),
                    negative_sampling="uniform over the catalogue, train positives excluded")
    for key in sorted(resolved):
        logger.info("Configuration %s=%s", key, resolved[key])
    common.write_json(output / "config_resolved.json", resolved)
    common.write_json(output / "environment.json", runtime.environment(device))
    logger.info("Model parameters: {:,}".format(sum(p.numel() for p in model.parameters())))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(params["learning_rate"]))
    logger.info("Optimizer Initialized: Adam lr=%s", params["learning_rate"])
    sampler = NegativeSampler(data.train, seed)
    evaluator = Evaluator(data, "validation", ks=KS, device=device)
    max_epochs = int(smoke or params["max_epochs"])
    interval = 1 if smoke else int(params["eval_interval"])
    patience = int(params["patience"])
    logger.info("Validation interval: every %d epoch(s); selection: validation %s %s@%d; patience=%d", interval,
                selection["group"], selection["metric"], selection["k"], patience)
    state = {"epoch": 0, "best_value": -1.0, "best_epoch": 0, "bad_checks": 0, "history": [], "seconds": 0.0}
    last_path, best_path = output / "last_model.pt", output / "best_validation_model.pt"
    if last_path.is_file() and not smoke:
        saved = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        sampler.restore(saved["sampler_state"])
        torch.set_rng_state(saved["torch_rng"].cpu())      # map_location moved the generator states to the device;
        if saved.get("cuda_rng") is not None and device.type == "cuda":      # both setters need CPU byte tensors
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        state = saved["state"]
        logger.info("Resuming Training: from epoch=%d last_model=%s", state["epoch"], last_path)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    names = backbones.LOSS_NAMES[model_name]
    batch_size = int(params["batch_size"])
    loop_started = time.time() - state["seconds"]
    stopped_early = False
    while state["epoch"] < max_epochs:
        epoch = state["epoch"] + 1
        logger.info("Start Epoch: %d", epoch)
        started = time.time()
        model.train()
        users, positives, negatives = sampler.epoch()
        totals, batches = [0.0] * len(names), 0
        for start in range(0, len(users), batch_size):
            u = torch.as_tensor(users[start:start + batch_size], device=device)
            p = torch.as_tensor(positives[start:start + batch_size], device=device)
            n = torch.as_tensor(negatives[start:start + batch_size], device=device)
            losses = model(u, p, n)
            loss = sum(losses)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals = [t + float(v.detach()) for t, v in zip(totals, losses)]
            batches += 1
        terms = [t / max(batches, 1) for t in totals]
        seconds = time.time() - started
        state["epoch"], state["seconds"] = epoch, state["seconds"] + seconds
        logger.info("Train Loss: epoch=%d loss=%.6f = %s", epoch, sum(terms),
                    " + ".join("{:.6g}".format(t) for t in terms))
        logger.info("End Epoch: %d training_time=%.3f", epoch, seconds)
        entry = {"epoch": epoch, "loss": sum(terms), "loss_terms": dict(zip(names, terms)), "training_time": seconds}
        if epoch % interval == 0 or epoch == max_epochs:
            model.eval()
            value, table = validate(model, evaluator, selection)
            entry["metrics"] = table
            if value > state["best_value"]:
                state.update(best_value=value, best_epoch=epoch, bad_checks=0)
                logger.info("Best Validation Updated: epoch=%d %s@%d_%s=%.8f", epoch, selection["metric"], selection["k"],
                            selection["group"], value)
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "validation_metrics": table,
                            "configuration": params}, best_path)
                logger.info("Saving Checkpoint: best_validation_model=%s", best_path)
            else:
                state["bad_checks"] += 1
            state["history"].append(entry)
            if not smoke:
                torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                            "sampler_state": sampler.state(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None, "state": state},
                           last_path)
                logger.info("Saving Checkpoint: last_model=%s", last_path)
            log_validation(epoch, table)
        else:
            state["history"].append(entry)
        elapsed = time.time() - loop_started
        eta = elapsed / epoch * (max_epochs - epoch)
        logger.info("Epoch Progress: %d/%d elapsed=%s ETA=%s", epoch, max_epochs, runtime.format_duration(elapsed),
                    runtime.format_duration(eta))
        if state["bad_checks"] >= patience:
            logger.info("Early stopping condition reached: best_epoch=%d patience=%d", state["best_epoch"], patience)
            stopped_early = True
            break
    logger.info("Training loop completed: best_epoch=%d selection_value=%.8f", state["best_epoch"], state["best_value"])
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    users_final, items_final = backbones.final_vectors(model)
    vectors_path = output / "vectors.npz"
    np.savez(vectors_path, users=users_final.cpu().numpy().astype(np.float32),
             items=items_final.cpu().numpy().astype(np.float32))
    vectors_sha = common.sha256_file(vectors_path)
    logger.info("Frozen Vectors Saved: %s sha256=%s", vectors_path, vectors_sha)
    common.write_json(output / "validation_metrics.json", state["history"])
    duration = time.time() - started_wall
    manifest = {
        "status": "completed", "smoke": bool(smoke),
        "role": "smoke" if smoke else ("tuning" if tag.startswith("tune_") else "experiment"),
        "dataset": dataset_name, "model": model_name, "seed": int(seed), "tag": tag,
        "started_at_utc": started_utc, "completed_at_utc": utc_now(), "duration_seconds": round(duration, 1),
        "training_seconds": round(state["seconds"], 1), "completed_epochs": state["epoch"],
        "selected_epoch": state["best_epoch"], "selection_value": state["best_value"],
        "selection": "validation {} {}@{}; the test split is evaluated later, once".format(
            selection["group"], selection["metric"], selection["k"]),
        "selected_validation": best["validation_metrics"], "stopped_early": stopped_early,
        "hit_cap": (not stopped_early) and state["epoch"] >= max_epochs,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "params": params, "config_hash": common.sha256_bytes(json.dumps(params, sort_keys=True).encode("utf-8")),
        "data_split_sha256": data.split_sha256, "vectors_sha256": vectors_sha,
        "protocol_base_hash": freeze.current_hash("base"), "protocol_base_frozen": freeze.is_frozen("base"),
        "test_evaluated": False,
    }
    common.write_json(output / "run_manifest.json", manifest)
    logger.info("Test evaluation deferred: sealed test protocol (the test split is evaluated once, later)")
    logger.info("Training Finished")
    logger.info("Seed %d Training Time: %.3f seconds", seed, duration)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--set", action="append", default=[], help="override a parameter, e.g. ssl_lambda=0.5")
    parser.add_argument("--smoke", type=int, default=None, help="trial run of N epochs, marked smoke")
    parser.add_argument("--device", default="auto", help=runtime.DEVICE_HELP)
    parser.add_argument("--allow-unfrozen", action="store_true",
                        help="allow training before stage base is frozen (the run is marked and not used officially)")
    args = parser.parse_args(argv)
    runtime.configure_logging()
    if not args.smoke and not args.allow_unfrozen:
        problems = freeze.check("base")
        if problems:
            raise SystemExit("Stage base is not frozen or has changed: {}. Run: python -m taxsem.protocol.freeze "
                             "--stage base --freeze (after configs/datasets.json and the model files configs/<Model>.txt are approved)".format(
                                 "; ".join(problems)))
    tag = "smoke" if args.smoke else args.tag
    overrides = list(args.set)
    if tag == "main":
        from taxsem.training import tune
        tuned = tune.chosen_value(args.dataset, args.model)
        if tuned is not None:
            name, value, tune_tag = tuned
            if any(item.split("=", 1)[0] == name for item in overrides):
                raise SystemExit("{} was chosen by tuning ({}); it is not overridden in a main run".format(name, value))
            overrides.append("{}={}".format(name, value))
            tuning_seed = int(common.load_model_config(args.model)["tuning"]["seed"])
            if args.seed == tuning_seed and reuse_tuning_run(args.dataset, args.model, args.seed, tune_tag):
                return 0
    train(args.dataset, args.model, args.seed, tag, overrides, args.smoke, args.device)
    return 0


REUSED_FILES = ("training.log", "config_resolved.json", "environment.json", "validation_metrics.json",
                "best_validation_model.pt", "vectors.npz")


def reuse_tuning_run(dataset, model, seed, tune_tag):
    """The main run of the tuning seed = the tuning run of the chosen value (same seed, same configuration): copied
    instead of trained again."""
    import shutil
    source = run_directory(dataset, model, tune_tag, seed)
    target = run_directory(dataset, model, "main", seed)
    manifest_path = source / "run_manifest.json"
    if not manifest_path.is_file() or common.read_json(manifest_path).get("status") != "completed":
        return False
    if (target / "run_manifest.json").is_file():
        logger.info("Run already completed: %s", target)
        return True
    target.mkdir(parents=True, exist_ok=True)
    for name in REUSED_FILES:
        shutil.copy2(source / name, target / name)
    manifest = common.read_json(manifest_path)
    manifest.update(tag="main", role="experiment", reused_from=tune_tag)
    if common.sha256_file(target / "vectors.npz") != manifest["vectors_sha256"]:
        raise RuntimeError("Copying the tuning run failed: the vectors.npz hash does not match")
    common.write_json(target / "run_manifest.json", manifest)
    handler = runtime.add_file_handler(target / "training.log")
    try:
        logger.info("Run Reused: %s seed=%d main run = tuning run %s (same seed and configuration)", model, seed, tune_tag)
    finally:
        runtime.remove_handler(handler)
    return True


if __name__ == "__main__":
    sys.exit(main())

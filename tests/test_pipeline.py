"""End-to-end run of the whole workflow on two small synthetic datasets, in a temporary workspace:
freeze → train (LightGCN, SimGCL tuning + seeds) → controls → validation sweep → selection → test (opened once)
→ statistics. It calls the same `main()` functions as the command line, so the test and statistics steps are checked
before the real test split is ever opened. The real data, logs and results are not touched.
"""

import csv
import json
import random
import shutil

import numpy as np
import pytest
import torch

from taxsem import common, runtime
from taxsem.data import interactions, taxonomy
from taxsem.eval.evaluator import Evaluator
from taxsem.experiments import analyze, build_controls, final_test, select_configs, sweep
from taxsem.models import train, tune
from taxsem.protocol import freeze, testlock

DATASETS = ("syn-primary", "syn-replication")
SEEDS = [42, 0]
NUM_USERS, NUM_CATEGORIES, SUBS_PER_CATEGORY, ITEMS_PER_SUB = 90, 3, 2, 14


def synthetic_dataset(directory, seed, split_cfg, threshold):
    """Users prefer one category; item popularity is skewed, so the near-cold, long-tail and warm groups and a few
    cold items all occur. Written in the same format as taxsem.data.prepare."""
    rng = np.random.default_rng(seed)
    num_items = NUM_CATEGORIES * SUBS_PER_CATEGORY * ITEMS_PER_SUB
    category = np.repeat(np.arange(NUM_CATEGORIES), SUBS_PER_CATEGORY * ITEMS_PER_SUB)
    sub = np.repeat(np.arange(NUM_CATEGORIES * SUBS_PER_CATEGORY), ITEMS_PER_SUB)
    popularity = 1.0 / np.arange(1, num_items + 1) ** 0.9
    popularity = popularity[rng.permutation(num_items)]
    pairs = set()
    for user in range(NUM_USERS):
        liked = user % NUM_CATEGORIES
        weights = popularity * np.where(category == liked, 6.0, 1.0)
        count = int(rng.integers(10, 22))
        for item in rng.choice(num_items, size=count, replace=False, p=weights / weights.sum()):
            pairs.add((user, int(item)))
    split = interactions.per_user_split(pairs, split_cfg["seed"], split_cfg["ratios"])
    directory.mkdir(parents=True)
    for name, part in zip(("train", "validation", "test"), split):
        interactions.write_split_file(directory / "{}.txt".format(name), part, NUM_USERS)
    degrees = np.zeros(num_items, dtype=np.int64)
    np.add.at(degrees, np.fromiter((i for _, i in split[0]), dtype=np.int64), 1)
    common.save_npy(directory / "item_train_degree.npy", degrees)
    common.write_json(directory / "split_manifest.json", {
        "dataset": directory.name, "counts": {"users": NUM_USERS, "items": num_items, "train": len(split[0]),
                                              "validation": len(split[1]), "test": len(split[2])},
        "split_sha256": {s: common.sha256_file(directory / "{}.txt".format(s)) for s in ("train", "validation", "test")}})
    paths = [[["Root", "Cat{}".format(category[i]), "Sub{}".format(sub[i])]] for i in range(num_items)]
    paths[0] = []                                            # one item without metadata (invalid, still ranked)
    result = taxonomy.build_taxonomy(paths, degrees, "Root", threshold)
    tax_dir = directory / "taxonomy"
    for level in ("leaf", "level2", "root"):
        common.save_npy(tax_dir / "item_{}.npy".format(level), result[level])
    common.save_npy(tax_dir / "valid.npy", result["valid"])
    common.save_npy(tax_dir / "leaf_to_level2.npy", result["leaf_to_level2"])
    common.write_json(tax_dir / "names.json", result["names"])
    common.write_json(tax_dir / "taxonomy_manifest.json", result["statistics"])
    return degrees


def workspace(tmp_path, monkeypatch):
    real_configs = common.CONFIG_DIR
    datasets = common.read_json(real_configs / "datasets.json")
    models = common.read_json(real_configs / "models.json")
    experiment = common.read_json(real_configs / "experiment.json")
    for name in ("LightGCN", "SimGCL"):
        models[name].update(embedding_size=8, layers=2, batch_size=256, max_epochs=6, eval_interval=1, patience=2)
    models["SimGCL"]["tuning"]["grid"] = {"ssl_lambda": [0.1, 0.5]}
    models["dataset_overrides"] = {}
    experiment.update(datasets=list(DATASETS), seeds=SEEDS)
    experiment["prior"]["weights"] = [0.0, 0.2, 0.6]
    experiment["controls"].update(shuffle_seeds=[0, 1], kmeans_seeds=[0, 1], kmeans_n_init=2,
                                  kmeans_n_init_sensitivity=[1], kmeans_max_iter=50)
    stats = experiment["statistics"]
    stats["primary_family"]["dataset"] = DATASETS[0]
    stats["replication"]["datasets"] = {DATASETS[1]: "replication (synthetic)"}
    stats.update(permutations=500, bootstrap=500)

    configs = tmp_path / "configs"
    configs.mkdir()
    for name, value in (("datasets", datasets), ("models", models), ("experiment", experiment)):
        (configs / "{}.json".format(name)).write_text(json.dumps(value, indent=2), encoding="utf-8")
    (tmp_path / "protocol").mkdir()
    shutil.copy(common.PROTOCOL_DIR / "PROTOCOL.md", tmp_path / "protocol" / "PROTOCOL.md")
    for attribute, path in (("ROOT", tmp_path), ("CONFIG_DIR", configs), ("DATA_DIR", tmp_path / "data"),
                            ("PROCESSED_DIR", tmp_path / "data" / "processed"), ("LOG_DIR", tmp_path / "log"),
                            ("RESULT_DIR", tmp_path / "results"), ("PROTOCOL_DIR", tmp_path / "protocol"),
                            ("REPORT_DIR", tmp_path / "report")):
        monkeypatch.setattr(common, attribute, path)
    monkeypatch.setattr(testlock, "REGISTRY", tmp_path / "results" / "test_registry.json")
    for index, name in enumerate(DATASETS):
        synthetic_dataset(tmp_path / "data" / "processed" / name, 100 + index, datasets["split"], threshold=3)
    return experiment


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_full_workflow(tmp_path, monkeypatch, device):
    random.seed(0)
    experiment = workspace(tmp_path, monkeypatch)
    results = tmp_path / "results"

    # Training and the later steps refuse to run before the freeze.
    with pytest.raises(SystemExit):
        train.main(["--dataset", DATASETS[0], "--model", "LightGCN", "--seed", "42", "--device", device])
    with pytest.raises(SystemExit):
        sweep.main(["--device", device])
    with pytest.raises(SystemExit):
        final_test.main(["--dataset", DATASETS[0], "--device", device])
    freeze.do_freeze("base", "end-to-end test")
    freeze.do_freeze("full", "end-to-end test")

    for name in DATASETS:
        for seed in SEEDS:
            assert train.main(["--dataset", name, "--model", "LightGCN", "--seed", str(seed), "--device", device]) == 0
        assert tune.main(["--dataset", name, "--model", "SimGCL", "--device", device]) == 0
        for seed in SEEDS:
            assert train.main(["--dataset", name, "--model", "SimGCL", "--seed", str(seed), "--device", device]) == 0
        reused = common.read_json(tmp_path / "log" / "SimGCL" / name / "main" / "seed42" / "run_manifest.json")
        assert reused["reused_from"].startswith("tune_ssl_lambda=")
        for model in experiment["models"]:
            for seed in SEEDS:
                manifest = common.read_json(tmp_path / "log" / model / name / "main" / "seed{}".format(seed)
                                            / "run_manifest.json")
                assert manifest["status"] == "completed" and manifest["test_evaluated"] is False
                assert manifest["protocol_base_frozen"] is True
    assert build_controls.main([]) == 0
    assert sweep.main(["--device", device]) == 0
    assert select_configs.main([]) == 0

    # The test split stays locked outside the test step.
    from taxsem.data.dataset import Dataset
    with pytest.raises(testlock.TestSplitLocked):
        Evaluator(Dataset(DATASETS[0]), "test", device=device)
    assert not (results / "test_registry.json").exists()

    for name in DATASETS:
        assert final_test.main(["--dataset", name, "--device", device]) == 0
    registry = common.read_json(results / "test_registry.json")
    assert {registry["test_{}".format(n)]["status"] for n in DATASETS} == {"completed"}
    before = common.sha256_file(results / DATASETS[0] / "test_metrics.csv")
    with pytest.raises(testlock.TestSplitLocked):          # opened once: a second opening is refused
        final_test.main(["--dataset", DATASETS[0], "--device", device])
    assert common.sha256_file(results / DATASETS[0] / "test_metrics.csv") == before
    assert common.read_json(results / "test_registry.json") == registry
    assert "Test Refused" in (results / DATASETS[0] / "test.log").read_text(encoding="utf-8")

    assert analyze.main([]) == 0

    groups = experiment["statistics"]["primary_family"]["groups"]
    family = experiment["statistics"]["primary_family"]
    threshold = experiment["selection"]["primary_threshold"]
    for name in DATASETS:
        folder = results / name
        selection = read_csv(folder / "selection.csv")
        test_rows = read_csv(folder / "test_metrics.csv")
        manifest = common.read_json(folder / "test_manifest.json")
        assert manifest["test_csv_sha256"] == common.sha256_file(folder / "test_metrics.csv")
        assert manifest["selection_sha256"] == common.sha256_file(folder / "selection.csv")
        # Every selected configuration (and every base model) was scored on test exactly once per checkpoint.
        for model in experiment["models"]:
            for seed in SEEDS:
                expected = final_test.unique_configs(selection, model, seed)
                scored = [r["config"] for r in test_rows if r["model"] == model and int(r["seed"]) == seed]
                assert sorted(scored) == sorted(expected)
                # The stored per-user values average to the aggregated metric.
                store = np.load(folder / "test_per_user" / "{}_seed{}.npz".format(model, seed))
                for row in (r for r in test_rows if r["model"] == model and int(r["seed"]) == seed):
                    for group in ("overall", "long_tail_1_10"):
                        values = store["{}::{}::recall@20".format(row["config"], group)]
                        assert values.mean() == pytest.approx(float(row["R20_{}".format(group)]), abs=1e-9)
        # w = 0 in any arm reproduces the base model exactly.
        base = {(r["model"], r["seed"]): r for r in test_rows if r["arm"] == "base"}
        for row in test_rows:
            if row["arm"] in ("additive", "direction", "d11") and float(row["w"]) == 0.0:
                assert row["R20_overall"] == base[(row["model"], row["seed"])]["R20_overall"]

        contrasts = read_csv(folder / "statistics_contrasts.csv")
        assert len(contrasts) == 2 * len(groups)
        primary = name == experiment["statistics"]["primary_family"]["dataset"]
        for row in contrasts:
            assert np.isfinite(float(row["difference"])) and 0.0 <= float(row["p"]) <= 1.0
            assert float(row["ci_low"]) <= float(row["difference"]) <= float(row["ci_high"])
            assert ("p_holm" in row and row["p_holm"] != "") == primary
            if primary:
                assert float(row["p_holm"]) >= float(row["p"])
        # Independent recomputation of the family contrasts from test_metrics.csv and selection.csv: with the same users
        # in every configuration, mean over users of the per-user seed average = mean of the aggregated metrics.
        def cell_mean(level, kind, group):
            values = []
            for seed in SEEDS:
                keys = [final_test.config_id(r["arm"], r["level"], r["source"], r["w"], r["w_d11"]) for r in selection
                        if r["model"] == family["model"] and int(r["seed"]) == seed and r["arm"] == family["arm"]
                        and r["level"] == level and float(r["threshold"]) == threshold
                        and analyze.source_kind(r["source"]) == kind]
                assert keys
                values.append(np.mean([float(next(t for t in test_rows if t["model"] == family["model"]
                                                  and int(t["seed"]) == seed and t["config"] == key)[
                    "R20_{}".format(group)]) for key in keys]))
            return float(np.mean(values))

        for row in contrasts:
            kind = row["contrast"].split("-")[1]
            expected = cell_mean(family["source"], "real", row["group"]) - cell_mean(family["source"], kind, row["group"])
            assert float(row["difference"]) == pytest.approx(expected, abs=1e-9)

        secondary = read_csv(folder / "statistics_secondary.csv")
        assert len(secondary) == len(experiment["models"]) * len(analyze.secondary_cells()) * len(
            analyze.SECONDARY_GROUPS)
        for row in secondary:
            assert float(row["ci_low"]) <= float(row["difference"]) <= float(row["ci_high"])
            assert float(row["difference"]) == pytest.approx(float(row["value_a"]) - float(row["value_b"]), abs=1e-12)
        # The secondary "additive leaf real − shuffle" cell is the same computation as the family contrast.
        for row in contrasts:
            twin = next(r for r in secondary if r["model"] == family["model"] and r["analysis"] == "additive leaf (a)"
                        and r["contrast"] == row["contrast"] and r["group"] == row["group"]) \
                if row["contrast"] == "real-shuffle" else None
            if twin:
                assert float(twin["difference"]) == pytest.approx(float(row["difference"]), abs=1e-12)

        descriptive = read_csv(folder / "statistics_descriptive.csv")
        kinds = {(r["arm"], r["source"]) for r in descriptive}
        assert {("base", "-"), ("d11", "-"), ("additive", "real"), ("additive", "shuffle"),
                ("additive", "kmeans")} <= kinds
        for log_name in ("validation_sweep.log", "selection.log", "test.log", "statistics.log"):
            assert (folder / log_name).stat().st_size > 0

    # Replication criteria declared in advance.
    replication = read_csv(results / "statistics_replication.csv")
    assert {r["dataset"] for r in replication} == {DATASETS[1]}
    assert len(replication) == 2 * len(groups) + 1
    primary = {(r["contrast"], r["group"]): float(r["difference"])
               for r in read_csv(results / DATASETS[0] / "statistics_contrasts.csv")}
    other = {(r["contrast"], r["group"]): float(r["difference"])
             for r in read_csv(results / DATASETS[1] / "statistics_contrasts.csv")}
    for row in replication:
        if row["criterion"] == "same sign":
            key = (row["contrast"], row["group"])
            assert int(row["met"]) == int(np.sign(primary[key]) == np.sign(other[key]))
        else:
            assert int(row["met"]) == int(float(row["value"]) >= float(row["reference_value"]))
    assert {int(r["replicated"]) for r in replication} == {int(all(int(r["met"]) for r in replication))}
    assert freeze.check("full") == []                       # nothing frozen was modified by the run


def test_device_choice(monkeypatch):
    assert runtime.resolve_device("cpu") == torch.device("cpu")
    assert runtime.resolve_device(None) == runtime.resolve_device("auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.resolve_device("auto") == torch.device("cpu")          # no GPU: auto falls back to the CPU
    with pytest.raises(RuntimeError):
        runtime.resolve_device("cuda")                                    # an explicit GPU request is not ignored

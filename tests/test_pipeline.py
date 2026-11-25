"""End-to-end run of the whole workflow on two small synthetic datasets, in a temporary workspace:
freeze → train (LightGCN, SimGCL tuning + seeds) → controls → validation sweep → selection → test (opened once)
→ statistics. It calls the same `main()` functions as the command line, so the test and statistics steps are checked
before the real test split is ever opened. The real data, logs and results are not touched.
The first dataset also has a taxonomy sensitivity variant (its own controls, sweep and selection, scored in the same single
test opening), the second has none; `test_sensitivity_taxonomy_build` checks how a variant is built from the releases.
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
from taxsem.experiments import (analyze, build_controls, build_sensitivity_taxonomy, companion_confirmation, context,
                                final_test, select_configs, sweep)
from taxsem.training import train, tune
from taxsem.protocol import freeze, testlock

DATASETS = ("syn-primary", "syn-replication")
VARIANT = "alt"                                  # the taxonomy sensitivity variant of the first dataset only
PLACEBO_SEEDS = [0, 1]                           # ... and its coverage placebos
SEEDS = [42, 0]
NUM_USERS, NUM_CATEGORIES, SUBS_PER_CATEGORY, ITEMS_PER_SUB = 90, 3, 2, 14


def synthetic_dataset(directory, seed, split_cfg, threshold, variant=None):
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
    if variant:
        # A different tree: finer leaves (7 items instead of 14) and some items without a label.
        alt_paths = [[["Root", "Cat{}".format(category[i]), "Alt{}".format(i // 7)]] for i in range(num_items)]
        for i in range(1, num_items, 9):
            alt_paths[i] = []
        alt = taxonomy.build_taxonomy(alt_paths, degrees, "Root", threshold)
        build_sensitivity_taxonomy.write_taxonomy(directory / context.taxonomy_dirname(variant), alt,
                                                  {"variant": variant, "releases": ["2018"]})
        for placebo_seed in PLACEBO_SEEDS:               # coverage placebos: the main labels, as many removed at random
            removed = build_sensitivity_taxonomy.placebo_removal(result["valid"], alt["valid"], result["level2"], degrees,
                                                                 placebo_seed)
            blanked = [[] if removed[i] else paths[i] for i in range(num_items)]
            placebo = taxonomy.build_taxonomy(blanked, degrees, "Root", threshold)
            build_sensitivity_taxonomy.write_taxonomy(
                directory / context.taxonomy_dirname(context.placebo_name(variant, placebo_seed)), placebo,
                {"variant": context.placebo_name(variant, placebo_seed), "kind": "coverage_placebo"})
    return degrees


def held_out_file(path, directory, seed):
    """A companion held-out file for a synthetic dataset: two unseen items per user (not in train, validation or test),
    written as the companion study writes its sealed test."""
    from taxsem.data.dataset import read_split
    rng = np.random.default_rng(seed)
    seen = set()
    for split in ("train", "validation", "test"):
        users, items = read_split(directory / "{}.txt".format(split))
        seen.update(zip(users.tolist(), items.tolist()))
    num_items = NUM_CATEGORIES * SUBS_PER_CATEGORY * ITEMS_PER_SUB
    rows = []
    for user in range(NUM_USERS):
        free = [i for i in range(num_items) if (user, i) not in seen]
        rows += [(user, int(i), "test") for i in sorted(rng.choice(free, size=2, replace=False))]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("user_id", "item_id", "split"))
        writer.writerows(rows)
    return common.sha256_file(path), len(rows)


def workspace(tmp_path, monkeypatch):
    real_configs = common.CONFIG_DIR
    datasets = common.read_json(real_configs / "datasets.json")
    shared = common.load_model_common()
    models = {name: common.load_model_config(name) for name in ("LightGCN", "SimGCL")}
    experiment = common.read_json(real_configs / "experiment.json")
    for name in models:
        models[name].update(embedding_size=8, layers=2, batch_size=256, max_epochs=6, eval_interval=1, patience=2,
                            dataset_overrides={})
    models["SimGCL"]["tuning"]["grid"] = {"ssl_lambda": [0.1, 0.5]}
    experiment.update(datasets=list(DATASETS), seeds=SEEDS)
    experiment["prior"]["weights"] = [0.0, 0.2, 0.6]
    experiment["controls"].update(shuffle_seeds=[0, 1], kmeans_seeds=[0, 1], kmeans_n_init=2,
                                  kmeans_n_init_sensitivity=[1], kmeans_max_iter=50)
    stats = experiment["statistics"]
    stats["primary_family"]["dataset"] = DATASETS[0]
    stats["replication"]["datasets"] = {DATASETS[1]: "replication (synthetic)"}
    stats.update(permutations=500, bootstrap=500)
    experiment["taxonomy_sensitivity"]["variants"] = {
        DATASETS[0]: {"name": VARIANT, "releases": ["2018"], "policy": "first_informative",
                      "coverage_placebo": {"seeds": PLACEBO_SEEDS}}}

    configs = tmp_path / "configs"
    configs.mkdir()
    for name, value in (("datasets", datasets), ("experiment", experiment)):
        (configs / "{}.json".format(name)).write_text(json.dumps(value, indent=2), encoding="utf-8")
    for name, settings in dict(models, _common=shared).items():          # the `key = value` files of configs/
        (configs / "{}.txt".format(name)).write_text(
            "".join("{} = {}\n".format(key, json.dumps(value)) for key, value in settings.items()), encoding="utf-8")
    (tmp_path / "protocol").mkdir()
    shutil.copy(common.PROTOCOL_DIR / "PROTOCOL.md", tmp_path / "protocol" / "PROTOCOL.md")
    for attribute, path in (("ROOT", tmp_path), ("CONFIG_DIR", configs), ("DATA_DIR", tmp_path / "data"),
                            ("PROCESSED_DIR", tmp_path / "data" / "processed"), ("LOG_DIR", tmp_path / "log"),
                            ("RESULT_DIR", tmp_path / "results"), ("PROTOCOL_DIR", tmp_path / "protocol"),
                            ("REPORT_DIR", tmp_path / "report")):
        monkeypatch.setattr(common, attribute, path)
    monkeypatch.setattr(testlock, "REGISTRY", tmp_path / "results" / "test_registry.json")
    for index, name in enumerate(DATASETS):
        synthetic_dataset(tmp_path / "data" / "processed" / name, 100 + index, datasets["split"], threshold=3,
                          variant=VARIANT if index == 0 else None)
    # The first dataset has a companion held-out file, pinned in configs/datasets.json as on Amazon-Book.
    digest, rows = held_out_file(tmp_path / "held_out.csv", tmp_path / "data" / "processed" / DATASETS[0], 7)
    datasets["datasets"][DATASETS[0]] = {"companion": {"held_out_sha256": digest, "held_out_rows": rows}}
    (configs / "datasets.json").write_text(json.dumps(datasets, indent=2), encoding="utf-8")
    experiment["companion_confirmation"]["dataset"] = DATASETS[0]
    (configs / "experiment.json").write_text(json.dumps(experiment, indent=2), encoding="utf-8")
    return experiment


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def contrast_mean(selection, test_rows, model, arm, level, kind, group, threshold):
    """Recall@20 of the real labels minus that of the control `kind`, mean over the seeds, recomputed from the aggregated
    test metrics (every configuration is scored on the same users, so this equals the mean of the per-user differences)."""
    def cell(source_kind):
        values = []
        for seed in SEEDS:
            keys = [final_test.config_id(r["arm"], r["level"], r["source"], r["w"], r["w_d11"]) for r in selection
                    if r["model"] == model and int(r["seed"]) == seed and r["arm"] == arm and r["level"] == level
                    and float(r["threshold"]) == threshold and analyze.source_kind(r["source"]) == source_kind]
            assert keys
            values.append(np.mean([float(next(t for t in test_rows if t["model"] == model and int(t["seed"]) == seed
                                              and t["config"] == key)["R20_{}".format(group)]) for key in keys]))
        return float(np.mean(values))
    return cell("real") - cell(kind)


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

    # The test split is opened once, so it is not opened while a taxonomy variant has no selection: it could not be added
    # afterwards. The refusal happens before anything is recorded.
    with pytest.raises(SystemExit) as refused:
        final_test.main(["--dataset", DATASETS[0], "--device", device])
    assert "sensitivity" in str(refused.value)
    assert not (results / "test_registry.json").exists()
    assert not (results / DATASETS[0] / "test_metrics.csv").exists()

    # Taxonomy sensitivity: controls, sweep and selection on the variant and its coverage placebos (the second dataset has
    # none and is skipped).
    views = context.sensitivity_views(experiment, DATASETS[0])
    assert views == [VARIANT] + [context.placebo_name(VARIANT, s) for s in PLACEBO_SEEDS]
    assert context.sensitivity_views(experiment, DATASETS[1]) == []
    assert build_controls.main(["--sensitivity"]) == 0
    assert sweep.main(["--sensitivity", "--device", device]) == 0
    assert select_configs.main(["--sensitivity"]) == 0
    assert not list((results / DATASETS[1]).glob("sensitivity_*"))
    cfg = experiment["taxonomy_sensitivity"]
    main_sheet = read_csv(results / DATASETS[0] / "validation_sweep.csv")
    assert any(r["source"].startswith("kmeans_n") for r in main_sheet)        # the main taxonomy keeps the n_init sources
    assert {r["arm"] for r in main_sheet} >= {"d11", "direction", "direction_d11"}   # the main sweep is unchanged
    main_selection_rows = read_csv(results / DATASETS[0] / "selection.csv")
    assert len({r["threshold"] for r in main_selection_rows}) == 3            # the main selection keeps its 3 thresholds
    controls_main = tmp_path / "log" / "LightGCN" / DATASETS[0] / "main" / "seed42" / "controls"
    assert (controls_main / "kmeans_leaf_n1_s0.npy").is_file()
    for view in views:
        folder = results / DATASETS[0] / "sensitivity_{}".format(view)
        sheet = read_csv(folder / "validation_sweep.csv")
        assert {r["arm"] for r in sheet} == {"base"} | set(cfg["arms"])       # only what the configuration declares
        assert {r["level"] for r in sheet} == {"-"} | set(cfg["levels"])
        assert not any(r["source"].startswith("kmeans_n") for r in sheet)     # no n_init sensitivity sources
        assert {float(r["threshold"]) for r in read_csv(folder / "selection.csv")} == {
            experiment["selection"]["primary_threshold"]}                     # the main threshold only
        controls_view = controls_main.with_name("controls_{}".format(view))
        assert (controls_view / "kmeans_leaf_n2_s0.npy").is_file() and not (controls_view / "kmeans_leaf_n1_s0.npy").exists()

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

    # Companion confirmation (optional step): only with the pinned file, once, after this study's own test.
    held_out = tmp_path / "held_out.csv"
    opening = ["--companion-opening", "synthetic"]
    with pytest.raises(SystemExit):
        companion_confirmation.main(["--dataset", DATASETS[1], "--held-out", str(held_out), "--device", device] + opening)
    wrong = tmp_path / "wrong.csv"
    wrong.write_text(held_out.read_text(encoding="utf-8") + "0,1,test\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        companion_confirmation.main(["--held-out", str(wrong), "--device", device] + opening)
    assert "companion_confirmation_{}".format(DATASETS[0]) not in common.read_json(results / "test_registry.json")
    assert companion_confirmation.main(["--held-out", str(held_out), "--device", device] + opening) == 0
    with pytest.raises(testlock.TestSplitLocked):          # scored once
        companion_confirmation.main(["--held-out", str(held_out), "--device", device] + opening)
    confirmation = results / DATASETS[0] / "companion_confirmation"
    confirmed = read_csv(confirmation / "statistics_contrasts.csv")
    assert len(confirmed) == 2 * len(experiment["statistics"]["primary_family"]["groups"])
    assert all(float(r["p_holm"]) >= float(r["p"]) for r in confirmed)
    scored = read_csv(confirmation / "test_metrics.csv")
    assert {r["config"] for r in scored} == {r["config"] for r in read_csv(results / DATASETS[0] / "test_metrics.csv")}
    assert common.read_json(confirmation / "manifest.json")["companion_opening"] == "synthetic"
    assert scored[0]["R20_overall"] != read_csv(results / DATASETS[0] / "test_metrics.csv")[0]["R20_overall"]

    groups = experiment["statistics"]["primary_family"]["groups"]
    family = experiment["statistics"]["primary_family"]
    threshold = experiment["selection"]["primary_threshold"]
    for name in DATASETS:
        folder = results / name
        selection = read_csv(folder / "selection.csv")
        test_rows = read_csv(folder / "test_metrics.csv")
        manifest = common.read_json(folder / "test_manifest.json")
        assert manifest["test_csv_sha256"] == common.sha256_file(folder / "test_metrics.csv")
        if name == DATASETS[0]:
            # One opening for every taxonomy: the recorded hash is the hash of the selection files' hashes.
            selections = [folder / "selection.csv"] + [folder / "sensitivity_{}".format(v) / "selection.csv" for v in views]
            digest = final_test.selection_digest(selections)
            assert manifest["selection_sha256"] == digest == registry["test_{}".format(name)]["selection_sha256"]
            assert manifest["selection_sha256_main"] == common.sha256_file(folder / "selection.csv")
            assert set(manifest["taxonomy_sensitivity"]) == set(views)
            for view in views:
                entry = manifest["taxonomy_sensitivity"][view]
                assert entry["selection_sha256"] == common.sha256_file(folder / "sensitivity_{}".format(view) / "selection.csv")
                assert entry["test_csv_sha256"] == common.sha256_file(folder / "sensitivity_{}".format(view) / "test_metrics.csv")
        else:
            assert manifest["selection_sha256"] == common.sha256_file(folder / "selection.csv")
            assert "taxonomy_sensitivity" not in manifest and not list(folder.glob("sensitivity_*"))
        # Every selected configuration (and every base model) was scored on test exactly once per checkpoint.
        for model in experiment["models"]:
            for seed in SEEDS:
                expected = final_test.unique_configs(selection, model, seed)
                scored = [r["config"] for r in test_rows if r["model"] == model and int(r["seed"]) == seed]
                assert sorted(scored) == sorted(expected)
                # The stored per-user values average to the aggregated metric.
                store = np.load(folder / "test_per_user" / "{}_seed{}.npz".format(model, seed))
                for row in (r for r in test_rows if r["model"] == model and int(r["seed"]) == seed):
                    for group in ("overall", "long_tail_1_10", "long_tail_1_10_within", "near_cold_1_5_within"):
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
            experiment["statistics"]["secondary_groups"])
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

    # Taxonomy sensitivity (first dataset only): the variant and its placebos were scored in the same opening, once per
    # checkpoint, each in its own folder.
    folder = results / DATASETS[0]
    view_rows = {}
    for view in views:
        view_folder = folder / "sensitivity_{}".format(view)
        view_selection, view_test = read_csv(view_folder / "selection.csv"), read_csv(view_folder / "test_metrics.csv")
        view_rows[view] = (view_selection, view_test)
        for model in experiment["models"]:
            for seed in SEEDS:
                expected = final_test.unique_configs(view_selection, model, seed)
                scored = [r["config"] for r in view_test if r["model"] == model and int(r["seed"]) == seed]
                assert sorted(scored) == sorted(expected)
                store = np.load(view_folder / "test_per_user" / "{}_seed{}.npz".format(model, seed))
                for row in (r for r in view_test if r["model"] == model and int(r["seed"]) == seed):
                    values = store["{}::long_tail_1_10::recall@20".format(row["config"])]
                    assert values.mean() == pytest.approx(float(row["R20_long_tail_1_10"]), abs=1e-9)
        # The base model is the same checkpoint under every taxonomy, so it scores the same number.
        main_base = {(r["model"], r["seed"]): r["R20_overall"] for r in read_csv(folder / "test_metrics.csv")
                     if r["arm"] == "base"}
        for row in view_test:
            if row["arm"] == "base":
                assert row["R20_overall"] == main_base[(row["model"], row["seed"])]
        assert read_csv(view_folder / "statistics_descriptive.csv")
    assert not (results / DATASETS[1] / "statistics_sensitivity.csv").exists()
    sensitivity = read_csv(folder / "statistics_sensitivity.csv")
    cfg = experiment["taxonomy_sensitivity"]
    assert len(sensitivity) == len(experiment["models"]) * len(cfg["arms"]) * len(cfg["levels"]) * len(
        cfg["contrasts"]) * len(cfg["groups"])
    main_selection, main_test = read_csv(folder / "selection.csv"), read_csv(folder / "test_metrics.csv")
    for row in sensitivity:
        kind = row["contrast"].split("-")[1]
        where = (row["model"], row["arm"], row["level"], kind, row["group"], threshold)
        main = contrast_mean(main_selection, main_test, *where)
        alt = contrast_mean(*view_rows[VARIANT], *where)
        placebo = float(np.mean([contrast_mean(*view_rows[v], *where) for v in views[1:]]))
        assert float(row["main_difference"]) == pytest.approx(main, abs=1e-9)
        assert float(row["variant_difference"]) == pytest.approx(alt, abs=1e-9)
        assert float(row["placebo_difference"]) == pytest.approx(placebo, abs=1e-9)
        assert float(row["change"]) == pytest.approx(alt - main, abs=1e-9)
        # The total change is the coverage effect plus the effect beyond coverage.
        assert float(row["coverage_effect"]) == pytest.approx(placebo - main, abs=1e-9)
        assert float(row["beyond_coverage"]) == pytest.approx(alt - placebo, abs=1e-9)
        assert float(row["coverage_effect"]) + float(row["beyond_coverage"]) == pytest.approx(float(row["change"]), abs=1e-9)
        for prefix, label in (("main", "main_difference"), ("variant", "variant_difference"),
                              ("placebo", "placebo_difference"), ("change", "change"),
                              ("coverage_effect", "coverage_effect"), ("beyond_coverage", "beyond_coverage")):
            low, high = float(row["{}_ci_low".format(prefix)]), float(row["{}_ci_high".format(prefix)])
            assert low <= float(row[label]) <= high
        assert int(row["same_sign"]) == int(np.sign(main) == np.sign(alt))
        assert int(row["placebo_same_sign"]) == int(np.sign(main) == np.sign(placebo))
        assert int(row["beyond_coverage_excludes_zero"]) == int(float(row["beyond_coverage_ci_low"]) > 0
                                                                or float(row["beyond_coverage_ci_high"]) < 0)
        # The reading follows the rule declared in the configuration.
        if int(row["same_sign"]):
            assert row["reading"] == "sign kept"
        elif not int(row["placebo_same_sign"]):
            assert row["reading"] == "sign changed, also by the placebo: coverage effect"
        else:
            assert row["reading"] == ("sign changed, not by the placebo: labels of the lost items"
                                      if int(row["beyond_coverage_excludes_zero"]) else "sign changed, unresolved")
        assert int(row["in_criterion"]) == int(row["level"] == "leaf" and row["group"] in groups)
        assert row["variant"] == VARIANT and row["releases"] == "2018"
    for model in experiment["models"]:
        rows = [r for r in sensitivity if r["model"] == model]
        assert {int(r["robust"]) for r in rows} == {int(all(int(r["same_sign"]) for r in rows if int(r["in_criterion"])))}
    assert float(sensitivity[0]["variant_coverage_percent"]) < float(sensitivity[0]["main_coverage_percent"])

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


def test_placebo_removal_matches_cells():
    """The placebo removes, in every cell (level-2 group x popularity stratum), exactly as many labelled items as the
    variant lost there, only among items the main taxonomy labels."""
    level2 = np.array([0] * 6 + [1] * 6)
    degrees = np.array([2] * 6 + [20] * 6)
    valid_main = np.ones(12, dtype=bool)
    valid_main[11] = False                                   # not labelled by the main taxonomy: never removed
    valid_variant = valid_main.copy()
    valid_variant[[0, 1, 6]] = False                         # the variant lost two items in cell A and one in cell B
    chosen = [build_sensitivity_taxonomy.placebo_removal(valid_main, valid_variant, level2, degrees, seed)
              for seed in range(20)]
    for mask in chosen:
        assert mask[:6].sum() == 2 and mask[6:].sum() == 1 and not mask[11]
        assert not (mask & ~valid_main).any()
    assert len({tuple(np.flatnonzero(m)) for m in chosen}) > 1                          # it is random
    assert np.array_equal(chosen[3], build_sensitivity_taxonomy.placebo_removal(valid_main, valid_variant, level2,
                                                                                 degrees, 3))   # and reproducible
    assert build_sensitivity_taxonomy.strata_counts(chosen[0], degrees) == {"0": 0, "1-5": 2, "6-10": 0, ">=11": 1}


def test_sensitivity_taxonomy_build(tmp_path, monkeypatch):
    """The builder keeps to the releases of the variant, reports what the variant loses, builds placebos matched to that
    loss, reuses what exists, and a changed taxonomy file is detected when it is loaded."""
    import types
    from taxsem.data import metadata
    processed, num_items = tmp_path / "data" / "processed" / "toy", 60
    raw = tmp_path / "data" / "raw" / "toy"
    raw.mkdir(parents=True)
    old, new, newest = [], [], []
    for i in range(num_items):
        cat = "Cat0" if i < 30 else "Cat1"
        old.append(repr({"asin": "I{:02d}".format(i), "categories": [["Root", cat, "Old{}".format(i // 10)]]}))
        if i < 30 or 40 <= i < 50:                             # items 30-39 and 50-59 are described by 2014 only (and 2023)
            new.append(json.dumps({"asin": "I{:02d}".format(i), "category": ["Root", cat, "Sub{}".format(i // 10)],
                                   "main_cat": "Root"}))
        if i >= 50:
            newest.append(json.dumps({"parent_asin": "I{:02d}".format(i), "categories": ["Root", cat, "New"],
                                      "main_category": "Root"}))
    (raw / "meta_2014.json").write_text("\n".join(old) + "\n", encoding="utf-8")
    (raw / "meta_2018.json").write_text("\n".join(new) + "\n", encoding="utf-8")
    (raw / "meta_2023.jsonl").write_text("\n".join(newest) + "\n", encoding="utf-8")
    configs = tmp_path / "configs"
    configs.mkdir()
    datasets = {"taxonomy": {"merge_threshold": 3}, "datasets": {"toy": {
        "root_category": "Root", "metadata": {"2014": "data/raw/toy/meta_2014.json", "2018": "data/raw/toy/meta_2018.json",
                                              "2023": "data/raw/toy/meta_2023.jsonl"}}}}
    experiment = {"datasets": ["toy"], "taxonomy_sensitivity": {"variants": {"toy": {
        "name": "r2018", "releases": ["2018"], "policy": "first_informative", "coverage_placebo": {"seeds": [0, 1]}}}}}
    (configs / "datasets.json").write_text(json.dumps(datasets), encoding="utf-8")
    (configs / "experiment.json").write_text(json.dumps(experiment), encoding="utf-8")
    for attribute, path in (("ROOT", tmp_path), ("CONFIG_DIR", configs), ("PROCESSED_DIR", tmp_path / "data" / "processed")):
        monkeypatch.setattr(common, attribute, path)
    processed.mkdir(parents=True)
    org_ids = ["I{:02d}".format(i) for i in range(num_items)]
    interactions.write_id_list(processed / "item_list.txt", org_ids)
    common.save_npy(processed / "item_train_degree.npy", np.full(num_items, 3, dtype=np.int64))
    common.write_json(processed / "split_manifest.json", {"split_sha256": {"train": "x"}})
    # The main taxonomy, as `prepare` builds it: every release, the earliest informative one per item.
    sources = {v: raw / name for v, name in (("2014", "meta_2014.json"), ("2018", "meta_2018.json"),
                                              ("2023", "meta_2023.jsonl"))}
    paths, _, _ = metadata.merge(org_ids, sources, None, ("2014", "2018", "2023"), "first_informative")
    common.write_json(processed / "metadata" / "item_paths.json", {str(i): p for i, p in enumerate(paths)}, indent=None)
    main = taxonomy.build_taxonomy(paths, np.full(num_items, 3), "Root", 3)
    build_sensitivity_taxonomy.write_taxonomy(processed / "taxonomy", main, {
        "sources_sha256": {"item_paths.json": common.sha256_file(processed / "metadata" / "item_paths.json")}})
    assert int(main["valid"].sum()) == 60                       # the main taxonomy labels every item (from 2014)

    assert build_sensitivity_taxonomy.main(["--datasets", "toy"]) == 0
    variant = common.read_json(processed / "taxonomy_r2018" / "taxonomy_manifest.json")
    assert variant["releases"] == ["2018"] and variant["selected_from"] == {"2014": 0, "2018": 40, "2023": 0}
    assert variant["valid_items"] == 40 and variant["levels"]["leaf"] == 4 and variant["coverage_percent"] == 66.6667
    assert variant["main_taxonomy"]["items_valid_only_main"] == 20 and variant["main_taxonomy"]["items_valid_only_variant"] == 0
    valid_main, valid_variant = main["valid"], np.load(processed / "taxonomy_r2018" / "valid.npy")
    lost = valid_main & ~valid_variant
    assert set(np.flatnonzero(lost)) == set(range(30, 40)) | set(range(50, 60))
    for seed in (0, 1):
        placebo = common.read_json(processed / "taxonomy_r2018_placebo_s{}".format(seed) / "taxonomy_manifest.json")
        assert placebo["kind"] == "coverage_placebo" and placebo["source_variant"] == "r2018"
        assert placebo["removed_items"] == 20 == int(lost.sum())
        assert placebo["removed_by_popularity"] == placebo["lost_by_popularity_in_variant"]
        removed = valid_main & ~np.load(processed / "taxonomy_r2018_placebo_s{}".format(seed) / "valid.npy")
        assert removed.sum() == 20 and set(np.flatnonzero(removed)) <= set(range(30, 60))   # inside the cell of the loss
        assert placebo["coverage_percent"] == variant["coverage_percent"]
    seed0, seed1 = (np.load(processed / "taxonomy_r2018_placebo_s{}".format(s) / "valid.npy") for s in (0, 1))
    assert not np.array_equal(seed0, seed1)                      # the draws differ

    before = common.sha256_file(processed / "taxonomy_r2018" / "taxonomy_manifest.json")
    assert build_sensitivity_taxonomy.main(["--datasets", "toy"]) == 0          # reused, not rebuilt
    assert common.sha256_file(processed / "taxonomy_r2018" / "taxonomy_manifest.json") == before

    data = types.SimpleNamespace(directory=processed, num_items=num_items)
    assert context.load_taxonomy(data, "r2018")["valid"].sum() == 40
    common.save_npy(processed / "taxonomy_r2018" / "item_leaf.npy", np.zeros(num_items, dtype=np.int64))
    with pytest.raises(RuntimeError):                            # a changed file no longer matches its manifest
        context.load_taxonomy(data, "r2018")


@pytest.mark.parametrize("device", ["cpu", "auto"])
@pytest.mark.parametrize("model", ["LightGCN", "SimGCL"])
def test_resumed_run_continues_exactly_as_if_it_had_not_stopped(tmp_path, monkeypatch, caplog, model, device):
    """A run that was stopped and is started again must give the same result as one that was never stopped: the model, the
    optimiser, the negative sampler and the random generators (CPU and GPU) are restored from last_model.pt. SimGCL draws its
    noise from the generator of the device, so it checks that part too. "auto" is the GPU when there is one."""
    workspace(tmp_path, monkeypatch)
    freeze.do_freeze("base", "resume test")
    name, no_early_stop = DATASETS[0], "patience=100"
    straight = train.train(name, model, 42, "straight", ["max_epochs=6", no_early_stop], None, device)

    train.train(name, model, 42, "stopped", ["max_epochs=3", no_early_stop], None, device)
    run = train.run_directory(name, model, "stopped", 42)
    (run / "run_manifest.json").unlink()                      # the process was killed after epoch 3, before it finished
    with caplog.at_level("INFO", logger="taxsem"):
        resumed = train.train(name, model, 42, "stopped", ["max_epochs=6", no_early_stop], None, device)
    assert "Resuming Training: from epoch=3" in caplog.text

    def history(tag):
        return common.read_json(train.run_directory(name, model, tag, 42) / "validation_metrics.json")
    assert [e["epoch"] for e in history("stopped")] == [e["epoch"] for e in history("straight")] == [1, 2, 3, 4, 5, 6]
    np.testing.assert_allclose([e["loss"] for e in history("stopped")], [e["loss"] for e in history("straight")], rtol=1e-5)
    assert resumed["completed_epochs"] == straight["completed_epochs"] == 6
    a, b = (np.load(train.run_directory(name, model, tag, 42) / "vectors.npz") for tag in ("straight", "stopped"))
    for key in ("users", "items"):
        np.testing.assert_allclose(a[key], b[key], rtol=1e-4, atol=1e-6)


def test_device_choice(monkeypatch):
    assert runtime.resolve_device("cpu") == torch.device("cpu")
    assert runtime.resolve_device(None) == runtime.resolve_device("auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.resolve_device("auto") == torch.device("cpu")          # no GPU: auto falls back to the CPU
    with pytest.raises(RuntimeError):
        runtime.resolve_device("cuda")                                    # an explicit GPU request is not ignored

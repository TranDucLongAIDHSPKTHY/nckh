"""The path contract (config_path/) and the per-model configuration files (configs/_common.txt, configs/<Model>.txt).

The effective training parameters are pinned here (value and type), so that a change of the configuration files cannot
change a run without this test being changed too.
"""

import os
import re
import subprocess
import sys

import pytest

from config_path import config_path as paths
from taxsem import common
from taxsem.training import train
from taxsem.protocol import freeze

ROOT = paths.PROJECT_ROOT


def location(variable=None, value=None, expression="p.LOG_DIR"):
    """The value of `expression` in a fresh interpreter, with the environment variable set (or removed)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TAXSEM_")}
    if variable:
        env[variable] = value
    code = "from config_path import config_path as p; print({})".format(expression)
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def test_default_locations_are_derived_from_the_repository_root():
    assert location(expression="p.PROJECT_ROOT") == str(ROOT)
    for expression, name in (("p.LOG_DIR", "log"), ("p.RESULT_DIR", "results"), ("p.RAW_DIR", "data/raw")):
        assert location(expression=expression) == str(ROOT / name)


def test_log_result_and_raw_roots_can_be_moved_with_environment_variables(tmp_path):
    for variable, expression in (("TAXSEM_LOG_ROOT", "p.LOG_DIR"), ("TAXSEM_RESULT_ROOT", "p.RESULT_DIR"),
                                 ("TAXSEM_RAW_ROOT", "p.RAW_DIR")):
        target = tmp_path / variable.lower()
        assert location(variable, str(target), expression) == str(target.resolve())
    # The downloaded files follow the raw root; the built data (frozen manifests) stays in the repository.
    moved = tmp_path / "downloads"
    assert location("TAXSEM_RAW_ROOT", str(moved), "p.raw_dir('amazon-book')") == str((moved / "amazon-book").resolve())
    assert location("TAXSEM_RAW_ROOT", str(moved), "p.PROCESSED_DIR") == str(ROOT / "data" / "processed")


def test_no_absolute_path_is_stored_in_the_path_contract_or_the_configuration():
    drive_or_home = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|(?<![\w.])/(home|Users|mnt|tmp)/")
    for path in [ROOT / "config_path" / "config_path.py", *sorted((ROOT / "configs").glob("*.json")),
                 *sorted((ROOT / "configs").glob("*.txt")), ROOT / "scripts" / "run_all.sh"]:
        assert not drive_or_home.search(path.read_text(encoding="utf-8")), path
    script = (ROOT / "scripts" / "run_all.sh").read_text(encoding="utf-8")
    assert not re.search(r'["/ ](log|results)/\$', script)            # the log and result folders come from config_path


def test_every_dataset_has_its_raw_and_metadata_locations_in_config_path():
    config = common.load_config("datasets")
    for name, spec in config["datasets"].items():
        assert "raw" not in spec and "metadata" not in spec             # one place only
        _, merged = common.dataset_config(name)
        releases = spec["metadata_policy"]["releases"]
        assert list(merged["metadata"]) == releases == ["2014", "2018", "2023"]
        expected_raw = {"lightgcn_public": ["train", "test", "item_list", "user_list"],
                        "amazon_2018_5core": ["reviews"]}[spec["source"]]
        assert list(merged["raw"]) == expected_raw
        for path in [*merged["raw"].values(), *merged["metadata"].values()]:
            assert common.resolve_path(path).is_relative_to(paths.raw_dir(name)) or name == "video-games-10core"
        assert paths.metadata_dir(name) == paths.raw_dir(name) / "metadata"
    assert paths.raw_sources("a-dataset-that-is-not-listed") is None


SHARED_TRAINING = {"embedding_size": 64, "layers": 3, "learning_rate": 0.001, "reg_lambda": 0.0001, "batch_size": 2048,
                   "max_epochs": 1000, "eval_interval": 1, "patience": 20}


def test_effective_model_parameters():
    """The training budget is written once (configs/_common.txt, the conventions of the companion study's reference
    backbone) and is the same for every model and dataset; each model file adds only its own keys."""
    shared, lightgcn = train.model_config("LightGCN", [], "amazon-book")
    assert shared == {"selection": {"metric": "recall", "k": 20, "group": "overall"},
                      "negative_sampling": common.load_model_common()["negative_sampling"]}
    expected = dict(SHARED_TRAINING)
    assert lightgcn == expected and {k: type(v) for k, v in lightgcn.items()} == {k: type(v) for k, v in expected.items()}
    simgcl_expected = dict(SHARED_TRAINING, ssl_lambda=0.5, epsilon=0.05, temperature=0.2)
    for dataset in ("amazon-book", "video-games", "arts-crafts-and-sewing"):
        assert train.model_config("LightGCN", [], dataset)[1] == expected
        simgcl = train.model_config("SimGCL", [], dataset)[1]
        assert simgcl == simgcl_expected and {k: type(v) for k, v in simgcl.items()} == {
            k: type(v) for k, v in simgcl_expected.items()}
    assert common.load_model_config("SimGCL")["tuning"] == {"enabled": True, "seed": 42,
                                                            "grid": {"ssl_lambda": [0.1, 0.5, 2.0]}}
    assert "tuning" not in common.load_model_config("LightGCN")
    assert train.model_config("SimGCL", ["ssl_lambda=2.0"], "video-games")[1]["ssl_lambda"] == 2.0
    with pytest.raises(KeyError):
        train.model_config("SimGCL", ["not_a_parameter=1"], "video-games")


def test_no_model_file_overrides_the_shared_training_keys():
    """A model may override a shared key only on purpose; today none does, so every model trains with the same budget."""
    shared = set(common.load_model_common()) - set(train.SHARED_SETTINGS)
    assert shared == set(SHARED_TRAINING)
    for model in ("LightGCN", "SimGCL"):
        spec = common.load_model_config(model)
        assert not shared & set(spec), model
        assert not spec.get("dataset_overrides"), model


def test_settings_file_format(tmp_path):
    path = tmp_path / "Model.txt"
    path.write_text('# a comment\n\nalpha = 3\nbeta = 0.5\nname = "quoted text"\nplain = unquoted text\n'
                    'flag = true\nitems = [1, 2.5]\nnested = {"a": {"b": [1, 2]}}\n', encoding="utf-8")
    assert common.read_settings(path) == {"alpha": 3, "beta": 0.5, "name": "quoted text", "plain": "unquoted text",
                                          "flag": True, "items": [1, 2.5], "nested": {"a": {"b": [1, 2]}}}
    path.write_text("alpha = 1\nalpha = 2\n", encoding="utf-8")
    with pytest.raises(ValueError):                                   # a key given twice
        common.read_settings(path)
    path.write_text("alpha 1\n", encoding="utf-8")
    with pytest.raises(ValueError):                                   # not `key = value`
        common.read_settings(path)


def test_the_path_contract_and_the_model_files_are_part_of_the_base_freeze():
    names = {p.relative_to(ROOT).as_posix() for p in freeze.files("base")}
    assert {"config_path/config_path.py", "configs/LightGCN.txt", "configs/SimGCL.txt", "configs/_common.txt",
            "configs/datasets.json"} <= names
    assert "configs/models.json" not in names
    assert {p.relative_to(ROOT).as_posix() for p in freeze.files("full")} >= names


def test_every_code_file_is_hashed_by_the_freeze():
    """Every module of taxsem/ is in a frozen stage: the models, network parts and training code in stage base, the
    TaxPrior, statistics and experiment code in stage full. The freeze skips __init__.py, so those files must stay empty."""
    code = {p.relative_to(ROOT).as_posix() for p in (ROOT / "taxsem").rglob("*.py") if p.name != "__init__.py"}
    base = {p.relative_to(ROOT).as_posix() for p in freeze.files("base")}
    full = {p.relative_to(ROOT).as_posix() for p in freeze.files("full")}
    assert {c for c in code if c.split("/")[1] in ("models", "nn", "training", "data", "eval")} <= base
    assert code - {"taxsem/protocol/freeze.py"} <= full        # freeze.py is the tool that computes the hashes
    for init in (ROOT / "taxsem").rglob("__init__.py"):
        assert init.read_bytes() == b"", init
    models = {p.name for p in (ROOT / "taxsem" / "models").glob("*.py")}
    assert models == {"__init__.py", "lightgcn.py", "simgcl.py"}   # only models live in taxsem/models/

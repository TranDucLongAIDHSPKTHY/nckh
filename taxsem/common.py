"""Paths, configuration, atomic file writes and hashing shared by the whole codebase.

Locations are defined in config_path/config_path.py and re-exported here under the names the code uses (ROOT, LOG_DIR,
...); the code reads them from this module at call time, so a test can redirect one by assigning the attribute."""

import hashlib
import json
import os
import re
from pathlib import Path

from config_path import config_path as paths

ROOT = paths.PROJECT_ROOT
CONFIG_DIR = paths.CONFIG_DIR
DATA_DIR = paths.DATA_DIR
PROCESSED_DIR = paths.PROCESSED_DIR
LOG_DIR = paths.LOG_DIR
RESULT_DIR = paths.RESULT_DIR
PROTOCOL_DIR = paths.PROTOCOL_DIR
REPORT_DIR = paths.REPORT_DIR


def load_config(name):
    """Read configs/<name>.json."""
    return json.loads((CONFIG_DIR / "{}.json".format(name)).read_text(encoding="utf-8"))


def read_settings(path):
    """Read a `key = value` file (the format of ID-GRec's configure/*.txt): one setting per line; blank lines and lines
    starting with # are ignored. A value is a JSON literal (a number, a quoted string, a list, a one-line object,
    true/false); anything else is kept as a plain string. A key given twice is an error."""
    settings = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "=" not in text:
            raise ValueError("{}:{}: expected `key = value`".format(path, number))
        key, value = (part.strip() for part in text.split("=", 1))
        if key in settings:
            raise ValueError("{}:{}: {} is given twice".format(path, number, key))
        try:
            settings[key] = json.loads(value)
        except ValueError:
            settings[key] = value
    return settings


def model_config_path(model):
    """configs/<model>.txt (one file per model)."""
    return CONFIG_DIR / "{}{}".format(model, paths.MODEL_CONFIG_SUFFIX)


def load_model_config(model):
    """The settings of one model: parameters, tuning, per-dataset overrides (configs/<model>.txt)."""
    return read_settings(model_config_path(model))


def load_model_common():
    """What every model shares: the checkpoint selection rule, the negative sampling (configs/_common.txt)."""
    return read_settings(CONFIG_DIR / paths.MODEL_COMMON_FILE)


def resolve_path(value, config=None):
    """Relative paths are taken from the repository root; ${NAME} environment variables are expanded first.
    Returns an absolute Path."""
    path = Path(os.path.expandvars(str(value)))
    return path if path.is_absolute() else ROOT / path


def dataset_config(name):
    """(configs/datasets.json, the entry of `name`). The raw and metadata paths of the entry come from
    config_path/config_path.py; a dataset that is not listed there may declare its own in configs/datasets.json."""
    config = load_config("datasets")
    if name not in config["datasets"]:
        raise KeyError("Dataset {} is not declared in configs/datasets.json".format(name))
    spec = dict(config["datasets"][name])
    sources = paths.raw_sources(name)
    if sources is not None:
        spec.update(sources)
    return config, spec


def processed_dir(dataset):
    return PROCESSED_DIR / dataset


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _temporary(path):
    return path.with_name(path.name + ".tmp{}".format(os.getpid()))


def write_bytes_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    temporary.write_bytes(payload)
    os.replace(str(temporary), str(path))


def write_json(path, value, indent=2):
    text = json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=False)
    write_bytes_atomic(path, (text + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_npy(path, array):
    """Atomic .npy write (no half-written file if interrupted)."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary(path)
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(str(temporary), str(path))


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))

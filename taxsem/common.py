"""Paths, configuration, atomic file writes and hashing shared by the whole codebase."""

import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LOG_DIR = ROOT / "log"
RESULT_DIR = ROOT / "results"
PROTOCOL_DIR = ROOT / "protocol"
REPORT_DIR = ROOT / "report"


def load_config(name):
    """Read configs/<name>.json."""
    return json.loads((CONFIG_DIR / "{}.json".format(name)).read_text(encoding="utf-8"))


def resolve_path(value, config=None):
    """Relative paths are taken from the repository root; ${NAME} environment variables are expanded first.
    Returns an absolute Path."""
    path = Path(os.path.expandvars(str(value)))
    return path if path.is_absolute() else ROOT / path


def dataset_config(name):
    config = load_config("datasets")
    if name not in config["datasets"]:
        raise KeyError("Dataset {} is not declared in configs/datasets.json".format(name))
    return config, config["datasets"][name]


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

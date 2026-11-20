"""Run environment: device choice (GPU when available, otherwise CPU), logging (time | level | module | message, to
stdout and to a file), the environment record written next to every run (library versions, GPU, git commit, source-code
hash), and duration formatting.
"""

import hashlib
import logging
import os
import platform
import subprocess
import sys

import numpy as np
import torch

from taxsem import common

logger = logging.getLogger("taxsem")
FORMAT = "%(asctime)s | %(levelname)s | %(module)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEVICE_HELP = "auto (default: GPU if available, otherwise CPU), cpu, cuda or cuda:<index>"


def resolve_device(name=None):
    """None or "auto" → the first GPU when CUDA is available, otherwise the CPU. An explicit "cuda…" on a machine
    without CUDA is an error rather than a silent fall-back to the CPU."""
    if isinstance(name, torch.device):
        return name
    name = (name or "auto").strip().lower()
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Device {} was requested but CUDA is not available; use --device auto or cpu".format(name))
    return device


def _formatter():
    return logging.Formatter(FORMAT, datefmt=DATE_FORMAT)


def configure_logging(log_path=None):
    """Log to stdout and (optionally) append to `log_path`; earlier handlers are closed."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(_formatter())
    root.addHandler(stream)
    if log_path is not None:
        add_file_handler(log_path)


def add_file_handler(log_path):
    """Add one log file (appended) to the root logger; returns the handler so that it can be removed afterwards."""
    root = logging.getLogger()
    if not root.handlers:
        configure_logging()
    log_path = os.fspath(log_path)
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setFormatter(_formatter())
    root.addHandler(handler)
    return handler


def remove_handler(handler):
    logging.getLogger().removeHandler(handler)
    handler.close()


def git_state():
    """(HEAD commit, True if tracked files differ from it) or (None, None) outside a git checkout."""
    try:
        def run(*args):
            return subprocess.run(["git", *args], cwd=common.ROOT, check=True, capture_output=True,
                                  text=True).stdout.strip()
        return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def code_hash():
    """SHA-256 over all source code (taxsem/**/*.py, config_path/*.py) and configuration (configs/*.json, configs/*.txt),
    in path order."""
    digest = hashlib.sha256()
    files = sorted(list((common.ROOT / "taxsem").rglob("*.py")) + list((common.ROOT / "config_path").glob("*.py"))
                   + list((common.ROOT / "configs").glob("*.json")) + list((common.ROOT / "configs").glob("*.txt")))
    for path in files:
        digest.update(path.relative_to(common.ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment(device):
    commit, dirty = git_state()
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "numpy": np.__version__, "device": str(device), "git_commit": commit,
           "git_dirty": dirty, "code_sha256": code_hash(),
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    if torch.device(device).type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["gpu_memory_bytes"] = int(torch.cuda.get_device_properties(device).total_memory)
    return env


def format_duration(seconds):
    total = max(0, int(round(float(seconds))))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return "{:02d}:{:02d}:{:02d}".format(hours, minutes, secs)

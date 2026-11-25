"""Two-stage protocol freeze by SHA-256 hashes (every choice is fixed BEFORE any result is seen).

- Stage "base": data (configs/datasets.json, the built splits and taxonomies), base models (configs/<Model>.txt, configs/_common.txt), the path contract (config_path/), and
  the data, model, training, evaluation and runtime code. Required before official training (taxsem/training/train.py).
- Stage "full": base + protocol/PROTOCOL.md + configs/experiment.json + the prior, control, selection, statistics and
  experiment code. Required before the validation sweep (sweep) and the test opening (final_test).

    python -m taxsem.protocol.freeze --stage base --freeze
    python -m taxsem.protocol.freeze --stage full --freeze --note "approved on ..."
    python -m taxsem.protocol.freeze --check

Changing any file after the freeze makes `check` fail; record the reason in report/RESEARCH_LOG.md and freeze again
(--freeze --note "reason"); the history of freezes is kept in protocol/FROZEN_<stage>.json.
"""

import argparse
import datetime
import logging
import sys

from taxsem import common, runtime

logger = logging.getLogger("taxsem")
BASE_PATTERNS = ["configs/datasets.json", "configs/*.txt", "config_path/*.py", "taxsem/common.py", "taxsem/runtime.py",
                 "taxsem/data/*.py", "taxsem/eval/*.py", "taxsem/models/*.py", "taxsem/nn/*.py", "taxsem/training/*.py",
                 "taxsem/protocol/testlock.py",
                 "data/processed/*/split_manifest.json", "data/processed/*/taxonomy/taxonomy_manifest.json"]
FULL_PATTERNS = BASE_PATTERNS + ["protocol/PROTOCOL.md", "configs/experiment.json", "taxsem/taxprior/*.py",
                                 "taxsem/stats/*.py", "taxsem/experiments/*.py",
                                 "data/processed/*/taxonomy_*/taxonomy_manifest.json"]   # taxonomy sensitivity variants
STAGES = {"base": BASE_PATTERNS, "full": FULL_PATTERNS}


def frozen_path(stage):
    return common.PROTOCOL_DIR / "FROZEN_{}.json".format(stage)


def files(stage):
    found = set()
    for pattern in STAGES[stage]:
        found.update(p for p in common.ROOT.glob(pattern) if p.is_file() and p.name != "__init__.py")
    return sorted(found)


def snapshot(stage):
    return {p.relative_to(common.ROOT).as_posix(): common.sha256_file(p) for p in files(stage)}


def current_hash(stage):
    payload = "\n".join("{} {}".format(k, v) for k, v in sorted(snapshot(stage).items())).encode("utf-8")
    return common.sha256_bytes(payload)


def check(stage):
    """List of problems (empty = the protocol is frozen and unchanged)."""
    path = frozen_path(stage)
    if not path.is_file():
        return ["stage {} is not frozen".format(stage)]
    frozen = common.read_json(path)["files"]
    current = snapshot(stage)
    problems = ["modified {}".format(k) for k in sorted(frozen) if k in current and current[k] != frozen[k]]
    problems += ["deleted {}".format(k) for k in sorted(frozen) if k not in current]
    problems += ["new file {}".format(k) for k in sorted(current) if k not in frozen]
    return problems


def is_frozen(stage):
    return not check(stage)


def do_freeze(stage, note):
    if stage == "full" and not common.PROTOCOL_DIR.joinpath("PROTOCOL.md").is_file():
        raise SystemExit("protocol/PROTOCOL.md is missing")
    path = frozen_path(stage)
    history = common.read_json(path).get("history", []) if path.is_file() else []
    if path.is_file():
        old = common.read_json(path)
        history.append({k: old.get(k) for k in ("frozen_at", "hash", "note")})
    record = {"stage": stage, "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
              "hash": current_hash(stage), "note": note, "files": snapshot(stage), "history": history}
    common.write_json(path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES), default="full")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--note", default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    runtime.configure_logging()
    if args.freeze:
        runtime.add_file_handler(common.PROTOCOL_DIR / "freeze.log")
        record = do_freeze(args.stage, args.note)
        logger.info("Protocol Frozen: stage=%s files=%d hash=%s note=%s", args.stage, len(record["files"]),
                    record["hash"], args.note)
        return 0
    for stage in STAGES:
        problems = check(stage)
        logger.info("Protocol Check: stage=%s %s", stage, "OK" if not problems else "; ".join(problems[:10]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

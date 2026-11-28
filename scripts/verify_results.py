"""Checks the committed results against the hashes recorded when each test split was opened.

For every dataset in configs/experiment.json it checks, byte for byte:
  - results/<dataset>/selection.csv and each taxonomy sensitivity selection file against test_manifest.json and
    selection.sha256;
  - the digest of all selection files against results/test_registry.json (the hash recorded at the opening);
  - results/<dataset>/test_metrics.csv and each sensitivity test_metrics.csv against test_manifest.json;
  - the protocol hash recorded at the opening against protocol/FROZEN_full.json;
  - that the registry records one completed opening, with no reopening.

Standard library only. Run from the repository root:  python scripts/verify_results.py
The result files are committed byte for byte (.gitattributes: results/** -text), because these hashes were computed on
the bytes written by the workflow.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selection_digest(hashes):
    """As taxsem.experiments.final_test.selection_digest: one hash, or the hash of the hashes joined by newlines."""
    return hashes[0] if len(hashes) == 1 else hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def main():
    experiment = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
    registry = json.loads((RESULTS / "test_registry.json").read_text(encoding="utf-8"))
    protocol_hash = json.loads((ROOT / "protocol" / "FROZEN_full.json").read_text(encoding="utf-8"))["hash"]
    problems, checked = [], 0

    def expect(label, actual, expected):
        nonlocal checked
        checked += 1
        if actual != expected:
            problems.append("{}: {} != {}".format(label, actual, expected))

    for dataset in experiment["datasets"]:
        folder = RESULTS / dataset
        manifest = json.loads((folder / "test_manifest.json").read_text(encoding="utf-8"))
        entry = registry["test_" + dataset]
        expect(dataset + " registry status", entry["status"], "completed")
        expect(dataset + " registry reopenings", (entry["rerun_reason"], entry["history"]), (None, []))
        expect(dataset + " protocol hash at the opening", entry["protocol_hash"], protocol_hash)
        expect(dataset + " protocol hash in the manifest", manifest["protocol_full_hash"], protocol_hash)
        expect(dataset + " registry entry in the manifest", manifest["registry_entry"]["selection_sha256"],
               entry["selection_sha256"])
        main_selection = sha256_file(folder / "selection.csv")
        expect(dataset + " selection.csv", main_selection, manifest["selection_sha256_main"])
        expect(dataset + " selection.sha256", (folder / "selection.sha256").read_text(encoding="utf-8").split()[0],
               main_selection)
        expect(dataset + " test_metrics.csv", sha256_file(folder / "test_metrics.csv"), manifest["test_csv_sha256"])
        hashes = [main_selection]
        for view, recorded in manifest["taxonomy_sensitivity"].items():
            view_folder = folder / "sensitivity_{}".format(view)
            view_selection = sha256_file(view_folder / "selection.csv")
            hashes.append(view_selection)
            expect("{} {} selection.csv".format(dataset, view), view_selection, recorded["selection_sha256"])
            expect("{} {} test_metrics.csv".format(dataset, view), sha256_file(view_folder / "test_metrics.csv"),
                   recorded["test_csv_sha256"])
        expect(dataset + " digest of the selection files", selection_digest(hashes), entry["selection_sha256"])
        expect(dataset + " digest in the manifest", manifest["selection_sha256"], entry["selection_sha256"])

    if problems:
        print("FAILED ({} of {} checks):".format(len(problems), checked))
        for problem in problems:
            print("  " + problem)
        return 1
    print("OK: {} checks on {} datasets; every test split was opened once under the frozen protocol {}".format(
        checked, len(experiment["datasets"]), protocol_hash[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

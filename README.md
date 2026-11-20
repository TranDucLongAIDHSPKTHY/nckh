# The role of taxonomy semantics in representation learning for graph-based recommendation

A controlled evaluation codebase: a prior built from the product taxonomy is applied to the frozen item vectors of
LightGCN and SimGCL, and compared with shuffled taxonomies, K-means, a global prototype and the vector-norm control D11.

Principles built into the code:
- everything is chosen on validation;
- the test split is locked and opened once;
- the protocol is frozen by hashes;
- one dataset is kept "unseen".

Full protocol: `protocol/PROTOCOL.md`. Code and data sources: `NOTICE.md`. Decision log: `report/RESEARCH_LOG.md`.

## Layout

| Folder | Content |
|---|---|
| `configs/` | `datasets.json` (data, split, taxonomy), `models.json` (base models), `experiment.json` (prior, controls, selection rule, statistics) |
| `taxsem/data/` | Raw data reading, k-core filter, 70/10/20 split, 3-release metadata merge, taxonomy, readable tables |
| `taxsem/eval/` | Full-catalogue evaluator |
| `taxsem/models/` | `lightgcn.py`, `simgcl.py`, `losses.py`, `graph.py` (from ID-GRec); `backbones.py`; `train.py` (training, selection on validation); `tune.py` (parameter sweep) |
| `taxsem/prior/` | Prototypes, the 4 vector transforms, controls, the w selection rule |
| `taxsem/experiments/` | `build_sensitivity_taxonomy` (taxonomy sensitivity variants and coverage placebos), `build_controls` (controls), `sweep` + `select_configs` (sweep and selection on validation), `final_test` (test), `analyze` (statistics) |
| `taxsem/protocol/` | `freeze.py` (two-stage freeze), `testlock.py` (test lock) |
| `taxsem/stats/` | Sign-flip, bootstrap, Holm |
| `taxsem/runtime.py` | Logging (`time \| level \| module \| message`), environment record, git state |
| `tests/` | Tests (`python -m pytest`), including an end-to-end run of the whole workflow (freeze → training → controls → sweep → selection → test → statistics) on synthetic data, on the CPU and on the GPU |
| `data/raw/`, `data/processed/` | Raw data; built data with manifests and readable tables (`table/`) |
| `log/<Model>/<dataset>/<tag>/seed<k>/` | One run: `training.log`, `config_resolved.json`, `environment.json`, `validation_metrics.json`, `best_validation_model.pt`, `last_model.pt`, `vectors.npz`, `run_manifest.json`; K-means controls in `controls/` |
| `results/<dataset>/` | `validation_sweep.csv`, `selection.csv`, `test_metrics.csv`, `test_per_user/`, `test_manifest.json`, `statistics_contrasts.csv`, `statistics_secondary.csv`, `statistics_descriptive.csv`, `statistics_sensitivity.csv`, one `.log` per step; `sensitivity_<view>/` (the taxonomy sensitivity variant and its placebos); `results/statistics_replication.csv`; `results/test_registry.json`; `results/smoke/` holds trial runs and is never used |
| `scripts/run_all.sh` | Runs steps 3–8 below in order; resumable |
| `protocol/`, `report/` | Protocol, freeze files (`FROZEN_*.json`), research log |

## Running (Python 3.10, torch 2.1, numpy, scipy, scikit-learn)

Every step that uses PyTorch takes `--device auto` (default): the GPU when available, otherwise the CPU. `--device cpu`
forces the CPU; `--device cuda` fails if no GPU is available.

```bash
# 0. Tests
python -m pytest

# 1. Data (already built; rebuilding only reproduces files with the same hashes)
python -m taxsem.data.prepare --dataset amazon-book             # reads the Books metadata (~21 GB), about 3 minutes
python -m taxsem.data.prepare --dataset video-games             # 5-core
python -m taxsem.data.prepare --dataset arts-crafts-and-sewing  # 5-core, secondary replication
python -m taxsem.data.prepare --dataset video-games-10core      # 10-core, only to explain the 5-core choice
python -m taxsem.data.export --dataset amazon-book              # readable tables (prepare calls it)

# 1b. Taxonomy sensitivity: the variant taxonomies and their coverage placebos (before the full freeze; train degrees only)
python -m taxsem.experiments.build_sensitivity_taxonomy

# 2. Freeze stage base (after sections 2–5 of the protocol are approved)
python -m taxsem.protocol.freeze --stage base --freeze --note "approved on ..."

# 3. Base models (5 seeds × 2 models × 3 datasets); an interrupted run resumes when the command is run again
python -m taxsem.models.tune --dataset amazon-book --model SimGCL            # sweep ssl_lambda {0.1, 0.5, 2.0}, seed 42
python -m taxsem.models.train --dataset amazon-book --model LightGCN --seed 42
python -m taxsem.models.train --dataset amazon-book --model SimGCL --seed 0  # uses the chosen ssl_lambda; seed 42 reuses the tuning run

# 4. K-means controls (main taxonomy; then the sensitivity variants and their placebos)
python -m taxsem.experiments.build_controls
python -m taxsem.experiments.build_controls --sensitivity

# 5. Freeze stage full (after the whole protocol is approved)
python -m taxsem.protocol.freeze --stage full --freeze --note "approved on ..."

# 6. Sweep w on validation, then select the configurations
python -m taxsem.experiments.sweep
python -m taxsem.experiments.sweep --sensitivity
python -m taxsem.experiments.select_configs
python -m taxsem.experiments.select_configs --sensitivity

# 7. Open the test split once per dataset (the sensitivity views are scored in the same opening; it refuses to open without them)
python -m taxsem.experiments.final_test --dataset amazon-book

# 8. Statistics
python -m taxsem.experiments.analyze

# Steps 3–8 in one go, after both freezes (resumable; DRY_RUN=1 prints the commands only)
mkdir -p log && bash scripts/run_all.sh >> log/run_all.log 2>&1
```

Trial runs before the freeze (never used for results):

```bash
python -m taxsem.models.train ... --smoke 3
python -m taxsem.experiments.build_controls --smoke
python -m taxsem.experiments.sweep --smoke --weights 0.1 0.5
```

Note: never run a trial sweep on Video Games. It stays "unseen" until the full-stage freeze.

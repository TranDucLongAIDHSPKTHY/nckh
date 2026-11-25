# The role of taxonomy semantics in representation learning for graph-based recommendation

A pre-registered, controlled evaluation of whether the **semantics** of a product taxonomy carry information that a
graph-based recommender does not already encode in its item vectors. A prior built from the taxonomy (**TaxPrior**) is
applied to the frozen item vectors of LightGCN and SimGCL and compared with controls that remove, one at a time, each
alternative explanation of a gain.

**Status.** The protocol is frozen by SHA-256 hashes (`protocol/FROZEN_base.json`, `protocol/FROZEN_full.json`). The
repository ships no Amazon data (see [Data and licences](#data-and-licences)).

| Document | Content |
|---|---|
| [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md) | The full protocol: hypotheses, design, datasets, controls, selection rule, statistics, change log |
| [`report/RESEARCH_LOG.md`](report/RESEARCH_LOG.md) | Dated decision log: audits, problems found, how they were handled |
| [`NOTICE.md`](NOTICE.md) | Origin and licence of the code and the data |

## 1. Research questions

Items in the long tail have few interactions, so their vectors are poorly determined. A taxonomy gives such an item a
neighbourhood (its category) that does not depend on its interactions.

- **RQ1.** Used as a prior for the item vectors, do prototypes from the real taxonomy improve the ranking of long-tail
  (LT) items more than (a) a shuffled taxonomy that keeps the group sizes and (b) K-means clusters with the same number
  of groups?
- **RQ2.** How does the effect change with the taxonomy level: leaf, level 2, leaf + parent, root?
- **RQ3.** How does it change with the number of interactions of an item: near-cold (NC), long-tail (LT), warm (Wm)?

Three levels of conclusion are declared in advance, per taxonomy source; reaching none of them is also a valid result.

| Level | The taxonomy carries information if... |
|---|---|
| (a) direction | in the direction arm it beats both the shuffled taxonomies and the root |
| (b) beyond behaviour | it also beats K-means, which groups items by their own vectors |
| (c) beyond the vector norm | "direction + D11" beats D11 alone, where D11 changes only the norm of the vectors |

## 2. Method

**Frozen vectors.** LightGCN (mean of layers 0..L) and SimGCL (mean of layers 1..L) are trained once per seed, with
5 seeds; SimGCL's `ssl_lambda` is swept on validation. Nothing else is trained: the prior only edits the item vectors of
the best-validation checkpoint.

**TaxPrior.** For a group $g$ of items, the prototype $p_g$ is the mean vector of the items of $g$ with at least one train
interaction. The target of item $i$ is $t_i = m \cdot \mathrm{normalize}(p_{g(i)})$, where $m$ is the median vector norm
of the items with train interactions. With weight $w$ (every arm returns the base model exactly at $w = 0$):

| Arm | Update of the item vector $e$ | Items |
|---|---|---|
| additive (main) | $e' = (1-w)\,e + w\,t$ | items with a label |
| D11 (norm control) | $e' = e\,\bigl((1-w) + w\,m/\lVert e\rVert\bigr)$ | items with train interactions |
| direction | $e' = \lVert e\rVert\,\mathrm{normalize}\bigl((1-w)\,\hat e + w\,\hat t\bigr)$ | LT items with a label |
| direction + D11 | D11 with its own selected $w$, then the direction change | as above |

**Label sources and controls**, at the leaf, level-2 and leaf + parent levels: the real taxonomy; shuffled labels
(5 seeds; group sizes and the set of labelled items kept); K-means with the same number of groups (3 seeds, fitted on the
checkpoint's own vectors; it stands for the prototype idea of NCL (Lin et al., 2022), it is not NCL); and the root, one
group holding every labelled item.

**Selection of $w$ (validation only).** For every (dataset, model, seed, arm, level, source), $w$ is chosen from a
17-value grid as the one with the largest primary endpoint (below) among those that keep overall Recall@20 at or above
99.5% of the base model (sensitivity: 98% and 95%); ties go to the smaller $w$. Sources are compared at the same
threshold, never at the same $w$.

**Evaluation.** Recall@{10, 20} and NDCG@{10, 20}. Item groups are defined by the number of *train* interactions: NC
1–5, LT 1–10 (NC is a subset), Wm > 10; items with none are reported as `cold_0` only. Every group is scored over the
whole catalogue, and NC and LT also **within the group** (only the group's items are candidates). Primary metric:
**LT Recall@20 ranked within the long tail**; over the whole catalogue LT items almost never reach the top 20, so a 2%
difference could not be detected there (protocol section 9). The evaluator is checked against a pure-Python reference
implementation.

## 3. Data

Each dataset is filtered by iterative k-core and split 70/10/20 per user with the split of a companion study of the
group (seed 2026; one generator per user). Interactions are implicit. On Amazon-Book the two studies share the split: its
held-out 20% is the companion study's sealed test and is not used here; the validation users are split into a selection
half (validation: early stopping, choice of $w$) and an assessment half (the test split of this study). See protocol
sections 2 and 14.

| Dataset | Role | k-core | Users | Items | Train interactions | Leaves / level 2 | Labelled items |
|---|---|---|---|---|---|---|---|
| Amazon-Book | primary | 10 | 52,643 | 91,599 | 2,129,799 | 377 / 36 | 97.72% |
| Video Games | main replication, *unseen* | 5 | 50,626 | 16,882 | 319,634 | 242 / 20 | 99.57% |
| Arts-Crafts-Sewing | secondary replication | 5 | 45,346 | 21,050 | 277,124 | 429 / 22 | 97.53% |

**Taxonomy.** One label per item, from the earliest of the three Amazon metadata releases (2014 → 2018 → 2023) that gives
a path of depth 2 or more; leaves with fewer than 10 train items are merged into their nearest supported ancestor. Items
without a valid label are still ranked and evaluated; they only do not build prototypes.

## 4. Safeguards against leakage and post-hoc tuning

| Risk | Safeguard in the code |
|---|---|
| Opening the sealed test of the companion study (shared Amazon-Book split) | Its held-out rows are never written here; this study's Amazon-Book test is the assessment half of the validation users; the shared rows are checked by SHA-256 (protocol sections 2 and 14) |
| Choices made after seeing results | Two-stage freeze by SHA-256 (`taxsem/protocol/freeze.py`): stage *base* (data, base models) before training, stage *full* (the whole protocol) before the sweep and the test. Training, the sweep and the test check it. A later change is recorded with its reason and frozen again; the history is kept |
| Tuning on the test split | Everything is chosen on validation; the checkpoint is selected by overall Recall@20 on validation |
| Reading the test split more than once | The evaluator refuses the split unless a session is open; only `final_test` opens one, once per dataset, and records it in `results/test_registry.json`; a reopening needs a recorded reason |
| A replication dataset that is not independent | Video Games is *unseen*: no prior is run on it before the freeze |
| Silent data changes | Every split, id list and taxonomy file has a hash in its manifest; every run has a `run_manifest.json` |

## 5. Statistical analysis

- **Primary family** (Amazon-Book, LightGCN, additive arm, leaf level): {real − shuffle, real − K-means} × {LT, NC},
  Recall@20 ranked within the group. The unit is the user; a user's value is the mean over the 5 seeds. Paired per-user sign-flip test
  (10,000 permutations), Holm correction over the 4 comparisons, 95% bootstrap interval (10,000 resamples), practical
  threshold 2% relative.
- **Replication** (Video Games, Arts-Crafts-Sewing), outside the Holm family. A dataset replicates if both differences
  have the sign they have on Amazon-Book and D11 does at least as well as the taxonomy on LT.
- **Secondary analyses**: conclusions (a), (b), (c), the 2×2 design (direction × norm) and RQ2, reported with bootstrap
  intervals and no p-value.
- **Taxonomy sensitivity.** The three releases use different category trees. The comparison is repeated with a taxonomy
  built from fewer releases (Video Games, Arts-Crafts-Sewing: 2018 only; Amazon-Book: 2018 and 2023). Dropping a release
  also drops the items only it describes (on Amazon-Book 17,930 labelled items), so every variant has *coverage placebos*:
  the main taxonomy with the same number of labels removed at random, matched by level-2 group and popularity. The change
  is then split into an effect of coverage (placebo − main) and an effect beyond it (variant − placebo). See protocol
  section 3.

## 6. Repository layout

| Path | Content |
|---|---|
| `config_path/` | `config_path.py`: every location in one place, derived from the repository root (no absolute path); where the downloaded datasets and metadata go |
| `configs/` | `datasets.json` (data, split, taxonomy); `_common.txt`, the training keys every model inherits (written once), and one file per model with its own keys only, `LightGCN.txt` and `SimGCL.txt` (`key = value`, as in ID-GRec); `experiment.json` (TaxPrior, controls, selection rule, statistics, sensitivity) |
| `taxsem/data/` | Raw data reading, k-core filter, split, three-release metadata merge, taxonomy, readable tables |
| `taxsem/eval/` | Evaluator (whole catalogue and within a group) |
| `taxsem/models/` | The models only: LightGCN and SimGCL (from ID-GRec) |
| `taxsem/nn/` | What the models use: adjacency matrix (`graph.py`), losses (`losses.py`), building a model from the data and reading its vectors (`backbones.py`) |
| `taxsem/training/` | Training with selection on validation (`train.py`), parameter sweep (`tune.py`) |
| `taxsem/taxprior/` | The TaxPrior method: prototypes, the four vector transforms, controls, the selection rule |
| `taxsem/experiments/` | Controls, sensitivity taxonomies, validation sweep, selection, test, statistics, the optional companion confirmation |
| `taxsem/protocol/`, `taxsem/stats/` | Freeze and test lock; sign-flip, bootstrap, Holm |
| `tests/` | Unit tests and an end-to-end run of the whole workflow on synthetic data, on the CPU and the GPU |
| `scripts/run_all.sh` | The whole workflow in order; resumable |
| `protocol/`, `report/` | Protocol and freeze files; decision log |
| `data/`, `log/`, `results/` | Data (git-ignored, except manifests); training runs; outputs of each step |

## 7. Reproducing the study

**Requirements.** Python 3.10, PyTorch 2.1 (CUDA 12.1), numpy, scipy, scikit-learn (`requirements.txt`). Developed on one
16 GB GPU with 32 GB of RAM; every PyTorch step takes `--device auto` (the GPU if available, otherwise the CPU).

**Data.** Download the files listed in [`NOTICE.md`](NOTICE.md) into `data/raw/<dataset>/` (category metadata in
`data/raw/<dataset>/metadata/`); the expected file names are in `RAW_SOURCES` in `config_path/config_path.py`. Then
`python -m taxsem.data.prepare --dataset <dataset>` rebuilds the split and the taxonomy, and the hashes in the manifests
show whether the result is identical.

**Locations.** The raw, log and result folders can be moved with `TAXSEM_RAW_ROOT`, `TAXSEM_LOG_ROOT` and
`TAXSEM_RESULT_ROOT`. The built data stays in `data/processed/`, because its manifests are frozen files.

```bash
python -m pytest                                                  # tests, including the end-to-end run

python -m taxsem.data.prepare --dataset amazon-book               # likewise video-games, arts-crafts-and-sewing
python -m taxsem.experiments.build_sensitivity_taxonomy           # sensitivity taxonomies (before the full freeze)

python -m taxsem.protocol.freeze --stage base --freeze --note "..."   # before training
python -m taxsem.training.tune  --dataset amazon-book --model SimGCL    # sweep ssl_lambda on validation
python -m taxsem.training.train --dataset amazon-book --model LightGCN --seed 42   # 5 seeds x 2 models x 3 datasets
python -m taxsem.experiments.build_controls [--sensitivity]
python -m taxsem.protocol.freeze --stage full --freeze --note "..."   # before the sweep and the test
python -m taxsem.experiments.sweep [--sensitivity]
python -m taxsem.experiments.select_configs [--sensitivity]
python -m taxsem.experiments.final_test --dataset amazon-book         # opens the test split once
python -m taxsem.experiments.analyze

mkdir -p "${TAXSEM_LOG_ROOT:-log}" && bash scripts/run_all.sh >> "${TAXSEM_LOG_ROOT:-log}/run_all.log" 2>&1
```

`scripts/run_all.sh` runs the training, controls, sweep, selection, test and statistics steps in order for all three
datasets. It stops unless both stages are frozen, skips what is finished, and resumes an interrupted training run from its
last checkpoint; `DRY_RUN=1` prints the commands only. On the hardware above, training dominates (Amazon-Book: about 54 s
per LightGCN epoch and 166 s per SimGCL epoch, validation included); with patience 20 the total depends on when the runs
stop early (protocol section 12); the other steps take hours. The optional companion confirmation is not part of it.

Trial runs before the freeze (`--smoke`, written apart and never used for results): `train ... --smoke 3`,
`build_controls --smoke`, `sweep --smoke --weights 0.1 0.5`. Never run a trial sweep on Video Games.

**Outputs.** `log/<Model>/<dataset>/<tag>/seed<k>/` holds one run (`training.log`, `config_resolved.json`,
`environment.json`, `validation_metrics.json`, the checkpoints, `vectors.npz`, `run_manifest.json`, and the K-means
controls). `results/<dataset>/` holds `validation_sweep.csv`, `selection.csv`, `test_metrics.csv`, `test_per_user/`,
`statistics_*.csv`, one log per step, and `sensitivity_<view>/` for the taxonomy sensitivity analysis;
`results/statistics_replication.csv` holds the replication criteria.

## 8. Known limitations

- **Mixed category trees.** The three metadata releases use different trees, which splits some level-2 groups in two: on
  the Amazon-Book items present in both the 2014 and the 2023 release, the level-2 labels agree in only 55% of the cases.
  The leaf level is little affected; level-2 and leaf + parent results must be read with this in mind. The sensitivity
  analysis above addresses it.
- **Dependence between the primary dataset and the hypotheses.** The hypotheses about the vector norm (D11) were formed on
  the validation part of another Amazon-Book split; the test split of this study (the assessment half) has never been
  evaluated.
- **Smaller Amazon-Book test split.** Respecting the companion study's sealed test leaves the assessment half of the
  validation users as the test split (10,559 users with an LT target, 1,527 with an NC target). The optional companion
  confirmation (protocol section 10) can add the full held-out rows once the companion study has opened them.
- **Arts-Crafts-Sewing** was used, test included, in an earlier study by the same group with another split and method, so
  its replication is less independent than that of Video Games.
- **K-means is a stand-in**, not a reimplementation of NCL: it tests whether behaviour-based grouping of the same vectors
  explains a gain, not NCL as a training method.
- **One label per item.** Multi-label taxonomies are out of scope.
- **Implicit feedback only.** Ratings are not used.

## Data and licences

The Amazon data may not be redistributed and are not in this repository. The code of LightGCN and SimGCL is derived from
[ID-GRec](https://github.com/BlueGhostYi/ID-GRec) and is used with its authors' permission for non-commercial research,
with attribution; details, references and the exact changes are in [`NOTICE.md`](NOTICE.md).

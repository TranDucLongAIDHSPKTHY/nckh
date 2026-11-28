# The role of taxonomy semantics in representation learning for graph-based recommendation

A pre-registered, controlled study of whether the **semantics** of a product taxonomy carry information that a graph
recommender does not already hold in its item vectors. A prior built from the taxonomy, **TaxPrior**, is applied to the
frozen item vectors of LightGCN and SimGCL and compared with controls that each remove one alternative explanation of a
gain: shuffled labels, K-means clusters of the same vectors, a single root group, and D11, a change of the vector norm
only.

**Status: completed.** The protocol was frozen by SHA-256 before training and before the test. The whole workflow ran
once, from 25/11/2026 to 28/11/2026, and each test split was opened once. `python scripts/verify_results.py` checks the
committed results against the hashes recorded at each opening.

| Document | Content |
|---|---|
| [`report/RESULTS.md`](report/RESULTS.md) | Results and their reading, exploratory analyses, limitations |
| [`report/tables/tables.md`](report/tables/tables.md) | Every result table, generated from `results/` |
| [`protocol/PROTOCOL.md`](protocol/PROTOCOL.md) | The frozen protocol: design, datasets, controls, selection rule, statistics, change log |
| [`report/RESEARCH_LOG.md`](report/RESEARCH_LOG.md) | Dated decision log |
| [`NOTICE.md`](NOTICE.md) | Origin and licence of the code and the data |

## Key results

Recall@20 of long-tail (LT) items, ranked within the long tail (the primary endpoint), on the test split. Mean over 5
seeds and, for the controls, over their replicates; leaf level; TaxPrior additive arm unless stated; $w$ selected on
validation with overall Recall@20 kept at or above 99.5% of the base model. **Bold**: best in the column; *italics*:
best of the three prototype sources of the additive arm (taxonomy, shuffled taxonomy, K-means).

| Configuration | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|
| Base model | 0.1133 | 0.1262 | 0.1035 | 0.1135 | 0.0709 | 0.0866 |
| + TaxPrior (taxonomy) | 0.1142 | 0.1276 | *0.1099* | *0.1205* | *0.0742* | *0.0923* |
| + TaxPrior (shuffled taxonomy) | 0.1133 | 0.1261 | 0.1034 | 0.1135 | 0.0707 | 0.0866 |
| + TaxPrior (K-means) | *0.1176* | *0.1297* | 0.1085 | 0.1172 | 0.0739 | 0.0903 |
| + D11 (norm only) | 0.1209 | 0.1481 | 0.1044 | 0.1250 | 0.0713 | 0.0930 |
| + D11 + TaxPrior, direction arm (taxonomy) | 0.1230 | **0.1496** | **0.1106** | **0.1312** | **0.0760** | **0.0986** |
| + D11 + TaxPrior, direction arm (shuffled taxonomy) | 0.1209 | 0.1480 | 0.1042 | 0.1250 | 0.0711 | 0.0929 |
| + D11 + TaxPrior, direction arm (K-means) | **0.1242** | 0.1485 | 0.1070 | 0.1266 | 0.0722 | 0.0941 |

Tests declared in advance (LightGCN + TaxPrior, additive arm, leaf level; relative difference, 95% bootstrap interval):

| | Amazon-Book (primary) | Video Games (replication) | Arts-Crafts-Sewing (replication) |
|---|---|---|---|
| Taxonomy − shuffled, LT | +0.8% [+0.4%, +1.2%], p (Holm) 0.0004 | +6.2% [+4.7%, +7.8%] | +5.0% [+3.9%, +6.1%] |
| Taxonomy − shuffled, near-cold (NC) | +2.0% [+1.6%, +2.5%], p (Holm) 0.0004 | +11.2% [+8.7%, +13.7%] | +9.2% [+7.5%, +11.0%] |
| Taxonomy − K-means, LT | −2.9% [−3.6%, −2.2%], p (Holm) 0.0004 | +1.3% [−0.2%, +2.8%] | +0.5% [−0.7%, +1.7%] |
| Taxonomy − K-means, NC | −5.3% [−6.1%, −4.5%], p (Holm) 0.0004 | +1.4% [−0.9%, +3.7%] | +2.0% [+0.3%, +3.8%] |
| Replicated (all criteria met) | – | no (2 of 5) | no (2 of 5) |

Levels of conclusion (secondary analyses; "yes" when every 95% interval of the level is above zero on LT and NC; T6 in
[`report/tables/tables.md`](report/tables/tables.md)), LightGCN / SimGCL:

| Level: the taxonomy carries information... | Amazon-Book | Video Games | Arts-Crafts-Sewing |
|---|---|---|---|
| (a) in its direction (beats the shuffles and the root, direction arm) | yes / partly | yes / yes | yes / yes |
| (b) beyond the behavioural signal (beats K-means, direction arm) | no / no | yes / yes | yes / yes |
| (c) beyond the vector norm (D11 + TaxPrior beats D11 alone) | yes / yes | yes / yes | yes / yes |

The 2×2 design, direction × norm (secondary, declared in advance; leaf level, taxonomy labels; relative difference on
LT; ▲: the 95% interval is above zero; T10 in [`report/tables/tables.md`](report/tables/tables.md) gives the cells and
NC):

| Contrast | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|
| TaxPrior direction − base | +1.2% ▲ | +0.3% ▲ | +5.7% ▲ | +3.2% ▲ | +6.1% ▲ | +3.3% ▲ |
| D11 − base | +6.7% ▲ | +17.4% ▲ | +0.8% ▲ | +10.1% ▲ | +0.5% ▲ | +7.3% ▲ |
| TaxPrior direction, given D11 | +1.8% ▲ | +1.0% ▲ | +5.9% ▲ | +5.0% ▲ | +6.6% ▲ | +6.1% ▲ |
| D11, given TaxPrior direction | +7.4% ▲ | +18.2% ▲ | +1.1% ▲ | +12.0% ▲ | +1.0% ▲ | +10.2% ▲ |

Exploratory analyses made after the test (Amazon-Book has denser behaviour data and a much coarser taxonomy relative to
its catalogue) and the limitations are in [`report/RESULTS.md`](report/RESULTS.md).

## Contributions

1. **A controlled, pre-registered test of taxonomy semantics.** Each of the four alternative explanations considered
   for a gain has its own control: chance grouping (shuffled labels), the behavioural signal (K-means clusters of the
   behaviour vectors), smoothing (a single root group) and the vector norm (D11). The protocol was frozen before
   training and before the test, and each test split was opened once.
2. **Taxonomy semantics carry information.** The real taxonomy beats a shuffled taxonomy on all three datasets and with
   both models, most at the leaf (or leaf + parent) level and for near-cold items, and the sign holds under a taxonomy
   built from fewer metadata releases. On Amazon-Book the gain on LT is small (+0.8%, below the practical threshold of
   2%).
3. **This information is distinct from the vector norm.** In the 2×2 design the taxonomy direction and the norm
   correction (D11) each help in every dataset and model, alone and on top of each other (all 48 intervals of T10
   above zero, LT and NC). Combining them gives the best LT ranking in five of the six columns; with LightGCN on
   Amazon-Book the K-means direction is slightly higher (0.1242 against 0.1230).
4. **Whether it goes beyond the behavioural signal depends on the dataset.** On Amazon-Book, K-means clusters of the
   behaviour vectors do better than the taxonomy; on the two sparser datasets the taxonomy is level with or above
   K-means. By the rule declared in advance the primary result is therefore **not replicated**, and it fails in the
   direction that favours the taxonomy. Two explanations (density of the behaviour data, granularity of the taxonomy)
   are identified for a follow-up study.
5. **A caution for semantic priors.** On Amazon-Book a change of the vector norm alone raises LT by +6.7% (LightGCN)
   and +17.4% (SimGCL), more than TaxPrior without D11 with any prototype source: a gain attributed to semantics needs
   a norm control.

## Research questions

- **RQ1.** Do prototypes from the real taxonomy, used as a prior for the item vectors, improve the ranking of LT items
  more than (a) a shuffled taxonomy with the same group sizes and (b) K-means clusters with the same number of groups?
- **RQ2.** How does the effect change with the taxonomy level (leaf, level 2, leaf + parent, root)?
- **RQ3.** How does it change with the number of interactions of an item: near-cold (NC, 1–5 train interactions), LT
  (1–10), warm (Wm, more than 10)?

## Method

**Base models.** LightGCN and SimGCL (code from ID-GRec), 5 seeds each, one training budget for both (64 dimensions,
3 layers, batch 2048, Adam 0.001, patience 20, at most 1,000 epochs; `configs/_common.txt`); the checkpoint is selected
by overall Recall@20 on validation. SimGCL's `ssl_lambda` is tuned on validation.

**TaxPrior.** The prototype $p_g$ of a group $g$ is the mean vector of its items with train interactions; the target of
item $i$ is $t_i = m \cdot \mathrm{normalize}(p_{g(i)})$, with $m$ the median vector norm. Every arm returns the base
model at $w = 0$:

| Arm | Update of the item vector $e$ |
|---|---|
| additive (main) | $e' = (1-w)\,e + w\,t$ |
| direction | $e' = \lVert e\rVert\,\mathrm{normalize}\bigl((1-w)\,\hat e + w\,\hat t\bigr)$ (LT items) |
| D11 (norm control) | $e' = e\,\bigl((1-w) + w\,m/\lVert e\rVert\bigr)$ |
| D11 + direction | D11 with its own $w$, then the direction change |

**Selection and statistics.** $w$ is chosen on validation from a 17-value grid, per dataset, model, seed, arm, level
and source. The primary family (Amazon-Book, LightGCN, additive arm, leaf) is tested per user with a paired sign-flip
test and a Holm correction over 4 comparisons; Video Games (unseen before the freeze) and Arts-Crafts-Sewing are
replications with criteria declared in advance. Details: protocol sections 5–11.

## Data

| Dataset | Role | Users | Items | Train / validation / test | Leaves / level 2 | Labelled items |
|---|---|---|---|---|---|---|
| Amazon-Book | primary | 52,643 | 91,599 | 2,129,799 / 277,332 / 576,977 | 377 / 36 | 97.7% |
| Video Games | replication, unseen | 50,626 | 16,882 | 319,634 / 56,560 / 77,687 | 242 / 20 | 99.6% |
| Arts-Crafts-Sewing | replication | 45,346 | 21,050 | 277,124 / 49,108 / 66,703 | 429 / 22 | 97.5% |

Iterative k-core filter, then a 70/10/20 split per user (seed 42). The taxonomy comes from the Amazon metadata releases
2014, 2018 and 2023 (protocol section 3). The Amazon data may not be redistributed and are not in this repository.

## Reproducing

Python 3.10, PyTorch 2.1 (CUDA 12.1), numpy, scipy, scikit-learn (`requirements.txt`); one 16 GB GPU.

**Data.** `python scripts/download_data.py` downloads the interaction files and the category metadata of the 2014, 2018
and 2023 releases of every dataset from their sources (the LightGCN release and McAuley Lab, UCSD;
[`NOTICE.md`](NOTICE.md)), into `data/raw/` in the layout of `config_path/config_path.py`, and checks each file against
the SHA-256 of the file used in the study. About 8.1 GB to download and 24.8 GB on disk, mostly the Amazon-Book
metadata; an interrupted download resumes. `--list` shows the plan, `--check` verifies the files already present,
`--dataset` and `--releases` narrow the download.

```bash
python -m pytest                                               # unit tests, an end-to-end run, checks of the results
python scripts/download_data.py                                # the raw data and metadata (8.1 GB), checked by SHA-256
python -m taxsem.data.prepare --dataset amazon-book            # likewise video-games, arts-crafts-and-sewing
mkdir -p log && bash scripts/run_all.sh >> log/run_all.log 2>&1  # the whole frozen workflow (about 66 hours here)
python scripts/verify_results.py                               # results against the hashes recorded at the test opening
python scripts/make_tables.py                                  # report/tables/
python scripts/exploratory_after_test.py                       # report/tables/exploratory.md
```

`scripts/run_all.sh` checks that both protocol stages are frozen, runs training, controls, validation sweep, selection,
test and statistics in order, and resumes after an interruption. The hashes in the data manifests show whether a rebuilt
split is identical. The step-by-step commands are in protocol section 12.

## Repository layout

| Path | Content |
|---|---|
| `taxsem/models/` | The models: LightGCN, SimGCL |
| `taxsem/nn/`, `taxsem/training/` | Graph, losses, model building; training and tuning |
| `taxsem/taxprior/` | TaxPrior: prototypes, the four arms, controls, selection rule |
| `taxsem/data/`, `taxsem/eval/` | Data preparation, split, taxonomy; evaluator (whole catalogue and within a group) |
| `taxsem/experiments/`, `taxsem/stats/`, `taxsem/protocol/` | Workflow steps; sign-flip, bootstrap, Holm; freeze and test lock |
| `configs/`, `config_path/` | Datasets, training keys, experiment; locations |
| `scripts/` | Data download, workflow, result check, tables, exploratory analyses |
| `results/` | Result files of every step (per-user arrays and step logs stay local) |
| `protocol/`, `report/`, `tests/` | Protocol and freeze files; results, tables and decision log; tests |

## Safeguards

- Everything is chosen on validation; the evaluator refuses the test split unless the test step opens it, once per
  dataset, and records it in `results/test_registry.json`.
- A two-stage SHA-256 freeze (data and base models before training; the whole protocol before the sweep and the test);
  every later change is recorded with its reason and frozen again.
- Every split, taxonomy and run has a manifest with hashes.

## Data and licences

The Amazon data may not be redistributed. The code of LightGCN and SimGCL is derived from
[ID-GRec](https://github.com/BlueGhostYi/ID-GRec) and is used with its authors' permission for non-commercial research,
with attribution; details and the exact changes are in [`NOTICE.md`](NOTICE.md).

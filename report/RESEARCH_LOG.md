# Research log

## 20/11/2026 – Codebase built

- Scope:
  - datasets Amazon-Book and Video Games (Arts-Crafts-Sewing added later);
  - 70/10/20 split rebuilt from scratch;
  - metadata 2014/2018/2023;
  - LightGCN, SimGCL;
  - Recall and NDCG @10, @20;
  - controls: shuffled labels, K-means, root, D11, the 2×2 design.
- Principles: everything is chosen on validation; the test split is locked and opened once; the protocol is frozen by
  hashes; one dataset is kept "unseen".
- Data downloaded on 20/11/2026; hashes are recorded in `data/processed/*/split_manifest.json`.
  - Amazon-Book: the public LightGCN release, with the hashes of train.txt and test.txt.
- The public Amazon-Book is already 10-core: smallest item degree 10, smallest user degree 16.
- LightGCN and SimGCL are copied from ID-GRec with the authors' permission. The original ID-GRec trainer is not used,
  because it selects the epoch on the test split.
- The evaluator is checked against a pure-Python reference implementation on synthetic data, including ties at the
  top-K boundary: differences ≤ 1e-12. Speed: about 1.1–1.3 s per evaluation on Amazon-Book validation.
- Found and fixed: the 2018 Video Games metadata contains path segments `</span></span></span>`. They made paths one
  level "deeper" and led 2,356 of 3,793 items (10-core copy) to pick the 2018 release by mistake.
  - New rule: HTML tags are stripped from every segment before the release is chosen. Amazon-Book has no such segment.
- Trial (smoke) runs, never used for results, only to check the pipeline; their numbers mean nothing:
  - LightGCN on Amazon-Book, 2 epochs;
  - LightGCN and SimGCL on Video Games, 3 epochs, checkpoint selection on validation only, no prior run;
  - controls and sweep steps with a reduced grid (w ∈ {0.1, 0.5}) on the 2-epoch LightGCN Amazon-Book vectors.

## 20/11/2026 – Data and model decisions

- k-core level: Amazon-Book 10-core; Video Games 5-core.
  - At 10-core, Video Games keeps only 5,942 users, 3,793 items, 103,778 interactions and an NC group of 111 items
    (474 test targets). This copy is kept in `data/processed/video-games-10core` (role explanation_only) to explain the
    5-core choice.
- Video Games 5-core: 50,626 users, 16,882 items, 453,881 interactions; 7 cold items. 15,963 users have exactly 5
  interactions and therefore no validation target.
- SimGCL: ssl_lambda swept over {0.1, 0.5, 2.0} on validation with seed 42 (`taxsem.models.tune`). The main seed-42 run
  reuses the tuning run of the chosen value.
- K-means `n_init`: the main K-means uses n_init = 3. Values 1 and 2 are a sensitivity analysis in the additive arm;
  n_init is not chosen by ranking results.
  - Checked on the trial run: inertia does not increase with n_init in 6/6 combinations; 11 of the 18 sensitivity
    sources have exactly the same labels as the main K-means.
- Seeds: **5 (42, 0, 1, 2, 3)**. The proposal lists 3 seeds (42, 0, 1); these are kept.
- Readable tables by user id, item id, interaction and taxonomy (`taxsem/data/export.py`, in
  `data/processed/<dataset>/table/`). Row counts match split_manifest. Interactions are implicit feedback (1); ratings are
  not used.

## 20/11/2026 – Audit of the three metadata releases

- Each metadata release uses a different category tree. The "deepest path wins" rule mixes these trees across items.
  - Video Games: the 2023 release moves older consoles under "Legacy Systems", putting 5,332 items into one level-2
    group that mixes many platforms.
  - Amazon-Book: about 20% of the items have labels only from the 2014 tree. On items present in both releases, the 2014
    level 2 agrees with 2023 in only 55.4% of the cases. "Literature & Fiction" of 2014 splits in 2023 into 50%
    "Literature & Fiction" and 44% "Mystery". An automatic translation from the 2014 tree to the 2023 tree would recover
    only 3–18% of these items.
  - The 2018 and 2023 releases of Amazon-Book agree on 88.9% of level 2.
  - Arts-Crafts-Sewing, Musical Instruments and Office Products were also audited:
    - Arts-Crafts-Sewing: level 2 agrees between 2014 and 2018 in only 21% of the cases;
    - Musical Instruments: the three releases agree, 86–95%;
    - Office Products: level 2 has only 3 groups.

    In all four Amazon datasets, the 2018 release alone covers ≥ 95% of the items.
- Decision: the release is chosen by the `first_informative` policy, i.e. the earliest release with a path of depth 2 or
  more. `main_cat` is used only when an item has no path. One label per item, merge_t10 and three levels are kept.
  - Amazon-Book: items taken from 2014 / 2018 / 2023 are 21,528 / 54,583 / 15,488, identical to an independent
    implementation of the same rule. The taxonomy has 377 leaves and 36 level-2 groups, coverage 97.72%.

## 20/11/2026 – Third dataset added: Arts-Crafts-Sewing

- Three options were considered: Arts-Crafts-Sewing, Musical Instruments, or a new dataset not used in the group's
  earlier studies. Arts-Crafts-Sewing was chosen.
- Role: secondary replication. It was already used, test included, in an earlier study of the group, so it is less
  independent than Video Games, which remains the main, unseen replication dataset.
- Data: the 2018 5-core file (sha256 1b5fb8c7…), iterative 5-core (10 rounds), 70/10/20 split with seed 42.
  - 45,346 users, 21,050 items, 392,935 interactions remain; 11 cold items; 13,943 users without validation targets.
  - Item groups: NC 8,005, LT 14,352, Wm 6,687.
- Run order: Amazon-Book → Video Games → Arts-Crafts-Sewing. 36 training runs in total.

## 21/11/2026 – All three metadata releases used for every dataset

- Three options were compared for Video Games and Arts-Crafts-Sewing. Each cell gives leaves / level-2 groups / coverage:

  | | 2018 release only | 2014 → 2018 → 2023 | 2018 → 2023 |
  |---|---|---|---|
  | Video Games | 210 / 17 / 99.03% | 242 / 20 / 99.57% | 214 / 19 / 99.31% |
  | Arts-Crafts-Sewing | 318 / 11 / 95.34% | 429 / 22 / 97.53% | 320 / 12 / 96.67% |

- **Decision: all three releases (2014 → 2018 → 2023, first_informative) for every dataset**, so that a single rule
  applies everywhere. The 2018-only option, which gives a single tree, was not chosen.
- Result:
  - Video Games: 242 leaves, 20 level-2 groups, coverage 99.57%. Items taken from 2014 / 2018 / 2023: 12,483 / 4,366 / 33.
  - Arts-Crafts-Sewing: 429 leaves, 22 level-2 groups, coverage 97.53%. Items per release: 9,319 / 11,517 / 199.
  - Video Games 10-core: 96 leaves, 17 level-2 groups.
- Limitation (section 3 of the protocol): mixing the 2014 and 2018 trees splits some level-2 groups in two, e.g.
  - "Beading & Jewelry Making" and "Beading & Jewelry-Making";
  - "More Systems" and "Retro Gaming & Microconsoles".
- Proposed sensitivity analysis (awaiting approval): Video Games and Arts-Crafts-Sewing with the 2018 taxonomy only;
  Amazon-Book with the 2023 + 2018 trees only.

## 21/11/2026 – Codebase reorganised

- The codebase was moved to its own folder; the Python package is named `taxsem`.
- The models live directly in `taxsem/models/` (`lightgcn.py`, `simgcl.py`, `losses.py`, `graph.py`); the ID-GRec
  attribution is kept in every file.
- Training logs are stored in `log/<Model>/<dataset>/<tag>/seed<k>/`:
  - `training.log`, `config_resolved.json`, `environment.json`, `validation_metrics.json`, `best_validation_model.pt`,
    `last_model.pt`, `vectors.npz`, `run_manifest.json`;
  - the K-means controls in the run's own `controls/` folder.
  - Every log line has the form `time | level | module | message`, with fixed message names (`Start Training`,
    `Start Epoch`, `Train Loss`, `End Epoch`, `Best Validation Updated`, `Saving Checkpoint`, `Validation Metrics`,
    `Validation Groups`, `Epoch Progress … ETA`, `Early stopping condition reached`, `Training Finished`).
- Results are stored in `results/<dataset>/` under step names: `validation_sweep.csv`, `selection.csv`,
  `test_metrics.csv`, `test_per_user/`, `test_manifest.json`, `statistics_contrasts.csv`, `statistics_descriptive.csv`,
  with one `.log` per step.
- The Books and Arts-Crafts-Sewing metadata are placed in `data/raw/<dataset>/metadata/` as hard links (no extra disk
  space). The configuration uses relative paths only.
- The whole codebase (code, configuration, tests, documents) is in English.
- Old trial runs and results were deleted.
- No stage is frozen yet. The test split has never been opened.

## 21/11/2026 – Protocol approved; the whole workflow tested end to end

- `protocol/PROTOCOL.md` approved. No stage is frozen yet.
- New test `tests/test_pipeline.py`: the whole workflow (freeze → training with the SimGCL parameter sweep → controls →
  validation sweep → selection → test → statistics) on two small synthetic datasets in a temporary folder, on the CPU
  and on the GPU. It calls the same `main()` functions as the command line. It checks, among others:
  - training, the sweep and the test step refuse to run before the freeze;
  - the test split cannot be evaluated outside the test step, and a second opening is refused, logged ("Test Refused")
    and leaves the results and the registry unchanged;
  - every selected configuration is scored on test exactly once per checkpoint, and the stored per-user values average
    to the reported metrics;
  - the contrasts of the primary family are recomputed independently from `test_metrics.csv` and `selection.csv`;
  - the replication criteria follow their definitions.
- Bug found by this test and fixed: when w = 0 won in the D11 arm, `select_configs` wrote the row with arm `base` instead
  of `d11`, so the D11 cell (criterion "D11 ≥ taxonomy" and conclusion (c)) would have been missing in the analysis. No
  result had been produced, so nothing was affected.
- The statistics step now also computes what section 11 already declared, so nothing is computed by hand after the
  results are seen: `results/statistics_replication.csv` (replication criteria) and
  `results/<dataset>/statistics_secondary.csv` (conclusions (a), (b), (c), the 2×2 design and RQ2; bootstrap intervals,
  no p-values). The analysis method is unchanged.
- Device: every step takes `--device auto` (GPU when available, otherwise CPU); an explicit `--device cuda` on a machine
  without a GPU is an error.
- `scripts/run_all.sh` runs every step in order; it reads datasets, models and seeds from the configuration and stops
  unless both stages are frozen. `DRY_RUN=1` prints the 42 commands without running them.
- Checks on the real data (the test split was not opened; no prior was run on Video Games):
  - the hashes of every split, id list and taxonomy file of the four built datasets match their manifests;
  - trial (smoke) training of both models on the three datasets, on the GPU: seconds per epoch in section 12 of the
    protocol; trial outputs deleted afterwards;
  - the test step was timed with its own function on the Amazon-Book validation split: about 0.85 s per configuration.

## 21/11/2026 – Protocol frozen (stages base and full)

- Both stages frozen before any training run, on the code of commit e263a4a; the only other change is the STATUS line of
  `protocol/PROTOCOL.md`.
  - base: 27 files, hash c58fff1ab50b8133ba8ae1bfc902353e037bae3846acee8f10879f20e3dd823a;
  - full: 40 files, hash 6036ace7849f690fe76fe48d2f47a169f4cff23136e726151dbc783c79c73b57.
- The first freeze, a few minutes earlier, hashed working copies with Windows (CRLF) line endings, written by the
  editing scripts, while git stores LF; a fresh clone would therefore have failed the check. The files were normalised
  to LF (byte-identical to the commit) and both stages were frozen again; the first freeze is kept in the history of
  `protocol/FROZEN_<stage>.json`. No run had started. A fresh clone with `core.autocrlf=true` passes the check
  (`.gitattributes` forces LF).

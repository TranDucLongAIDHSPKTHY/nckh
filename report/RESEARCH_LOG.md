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

## 21/11/2026 – Taxonomy sensitivity analysis: the Amazon-Book variant removed items instead of changing the tree

Before any training run or result. Stage base is unchanged (hash c58fff1a…); stage full was frozen again on 21/11/2026: 53 files, hash 69772e2c… (the previous freeze, 6036ace7…, is kept in the history of `protocol/FROZEN_full.json`).

- **Question.** The three metadata releases use different category trees, which splits some level-2 groups. Does the
  conclusion survive a taxonomy built from fewer, more consistent releases? The variants proposed in section 3 (Video Games and
  Arts-Crafts-Sewing: 2018 only; Amazon-Book: 2018 + 2023) were built with the same rule as the main taxonomy
  (`python -m taxsem.experiments.build_sensitivity_taxonomy`; train degrees only).
- **Problem found.** On Amazon-Book the variant labels 78.15% of the items, against 97.72% for the main taxonomy: 17,930
  labelled items lose their label. The comparison with the main taxonomy would therefore have measured the removal of those
  items, not a different tree.
- **Cause** (measured; the numbers are in section 3 of the protocol):
  - not a parsing or id-matching problem: the ids are read as for the main taxonomy, and the pipeline's reader finds no
    record in the 2018 Books file for any of them and a record for one of them in the 2023 Books file;
  - all 17,930 have Kindle-style ASINs (`B0…`; 2.2% of the kept items do) and were labelled from the 2014 release, the
    only Books release that lists them; 14,607 are not mentioned in the 2018 or 2023 file at all;
  - the loss is concentrated: 14,135 are in "Literature & Fiction" (36.6% of that group), "Gay & Lesbian" loses 668 of 671,
    and the loss is 24.4% of the labelled LT items and 25.4% of the labelled NC items against 17.7% of the Warm items;
  - on the 71,584 items labelled by both, 97.8% of leaf names and 99.0% of level-2 names agree, so on this dataset the
    variant is almost the main taxonomy with those items removed;
  - the labels cannot be recovered under the protocol: the Kindle Store files are not part of the data, and a path outside
    "Books" would be rejected by the root rule.
  - Video Games (91 items lost, 0.5%) and Arts-Crafts-Sewing (466, 2.3%) do not have this problem: their trees differ
    (57–66% of the names agree) and little is lost.
- **Fix.** Every variant gets three coverage placebos: the main taxonomy with the same number of labels removed at random,
  matched cell by cell (level-2 group × popularity stratum of the train degree) to what the variant lost, then rebuilt with
  the same rule. placebo − main is the effect of the lost coverage alone; variant − placebo is the effect beyond it (which
  items, and the change of tree). The reading rule is declared before any result (section 3 of the protocol,
  `taxonomy_sensitivity.criterion`) and computed by `analyze` (column `reading`), so nothing is interpreted by hand later.
  Alternatives considered and not taken: keeping the variant without a control (the result could not be interpreted);
  evaluating only the items labelled by both (the lost items would still change the ranking, so it does not remove the
  confound); mapping the 2014 labels onto the later trees by name (a new modelling choice, and the 2014 and 2023 level-2
  names agree on only 55% of the items).
- **Implementation.** The variant and its placebos are "views" of the same checkpoints, each with its own taxonomy folder,
  controls, sweep and selection, restricted to the additive arm, the leaf and level-2 levels and the main selection
  threshold. All views are scored in the same single opening of the test split; `final_test` refuses to open it, and
  records nothing, if the selection of one view is missing. Only files of stage full change (experiments, configuration,
  protocol and the new manifests); `freeze.py` adds the manifests of the views to the full-stage patterns.
- **Tests.** `tests/test_pipeline.py` now also runs a dataset with a variant and two placebos through the whole workflow
  (controls, sweep, selection, one test opening, statistics), recomputes the statistics independently from the test
  metrics, checks that the opening is refused when a view has no selection, and tests the placebo matching and the builder
  on a toy dataset with metadata in the three release formats (reuse, and detection of a modified taxonomy file).
  35 tests pass.
- **Cost.** 1,156 evaluations per checkpoint (about 4.2 hours on Amazon-Book for 10 checkpoints at 1.3 s) and 24 K-means fits
  per checkpoint (main controls: 18). `scripts/run_all.sh` now prints 47 commands (was 42).
- **Not done.** No training, sweep, selection or test was run on any view; the test split was not opened.

## 21/11/2026 – Trial run of the taxonomy sensitivity path on real data

After the freeze, before any official run. Video Games, one trial (smoke) checkpoint per model (3 epochs, seed 42), on the
GPU; the test split was not opened, and the trial outputs were deleted afterwards (`log/` and `results/` are empty again;
both freeze stages still pass).

- Controls, sweep and selection ran on the variant and its three placebos (`--sensitivity`) and on the main taxonomy:
  33 control checks per view and checkpoint passed; 18 sources per view (37 sweep rows per checkpoint with 3 weights);
  selection at the main threshold only on the views and at the 3 thresholds on the main taxonomy (618 rows, 4 arms).
- The test-step function (`final_test.evaluate_checkpoint`) and the sensitivity statistics (`analyze.sensitivity`) were run
  on the VALIDATION split, into the trial folder, so that the code is exercised on real taxonomies without opening the
  test split. Per checkpoint, the per-user arrays are about 2.4 MB per configuration (a main taxonomy with every
  configuration, up to about 310, is therefore about 0.75 GB; a view with its 19 configurations about 46 MB), and they are
  released after each checkpoint and view. The number of users of Video Games (50,626) is close to Amazon-Book (52,643).
- Timing on Video Games: the sensitivity statistics took about 136 s (24 rows, 10,000 bootstrap resamples); for the three
  datasets, about 7 minutes on top of the 20 minutes of section 12 of the protocol.
- The coverage effect plus the effect beyond coverage equals the total change (largest error 9e-19), and the three
  readings of the rule declared in advance all occurred, so each branch was exercised. The numbers come from 3-epoch trial
  checkpoints and validation data: they say nothing about the research question.

## 21/11/2026 – Locations in `config_path/`, one configuration file per model; first run restarted

- **Change.** Every location is now defined in `config_path/config_path.py` (derived from the repository root, no absolute
  path): the folders of the downloaded datasets and metadata (`RAW_SOURCES`, moved out of `configs/datasets.json`), `log/`
  and `results/`; `TAXSEM_RAW_ROOT`, `TAXSEM_LOG_ROOT` and `TAXSEM_RESULT_ROOT` relocate the raw, log and result folders
  (the built data stays in `data/processed/`, because its manifests are frozen files). `configs/models.json` was split into
  `configs/LightGCN.txt` and `configs/SimGCL.txt` (`key = value`, the format of ID-GRec's `configure/*.txt`) and
  `configs/_common.txt` (the selection rule). `scripts/run_all.sh` no longer writes `log/` and `results/` in the script.
  The unused `seeds` and `seeds_note` entries of the old models file were dropped (the seeds are in `experiment.json`).
- **No value changed.** The parameters of both models (values and types), the per-dataset override of LightGCN, the SimGCL
  sweep, and the raw and metadata files that `datasets.json` pointed at were compared with the old files, one by one; a test
  pins the effective parameters. No built file was regenerated.
- **Why it concerns the freeze.** The files are in stage base, so both stages were frozen again: base 30 files, hash
  3ee171d7…; full 56 files, hash 69772e2c… replaced by 3a031c07…. The freeze was made after the first 10 epochs of one run
  (LightGCN, Amazon-Book, seed 42; started with the previous base hash, stopped at epoch 11 on purpose). That run was
  deleted after the freeze and started again from scratch, so that every run kept for the study is trained under the final
  stage base. Its log was set aside as `log/run_all.discarded.log`, which was later found missing (nothing in the code
  removes files); it is not part of any result. Check that nothing changed in training: the training loss of epoch 11
  is identical in the discarded run and in the restarted run, 0.121628 = 0.120039 + 0.00158923, although the first was
  trained with the previous files and stage base hash and the second with the new ones.
- **Tests.** 42 pass (new: `tests/test_config_path.py`).
- **README** rewritten as a scientific overview (questions, method, data, safeguards, statistics, reproduction, limitations).

## 23/11/2026 – Resume bug in the training code; first run repeated

- **What happened.** The full run was paused on purpose at epoch 460 of the second run (LightGCN, Amazon-Book, seed 0) to free
  the GPU, and started again two days later. The restart failed at once, before any epoch: `torch.load(..., map_location=device)`
  in `taxsem/models/train.py` moves every tensor of `last_model.pt` to the GPU, including the saved generator states, and
  `torch.set_rng_state` / `torch.cuda.set_rng_state` accept only CPU byte tensors (`TypeError: RNG state must be a
  torch.ByteTensor`). Nothing was lost: `last_model.pt` (epoch 460) was untouched, and no run was affected, because only the
  branch that restores a checkpoint was wrong. An uninterrupted run never executes it; the log of the first run (seed 42)
  has no "Resuming Training" line.
- **Why it was not seen before.** Resuming was documented and was believed to work, but no test covered it: the end-to-end test
  never interrupts a run, and the check that two runs give the same epoch-11 loss (21/11/2026) compares two fresh runs, not a
  resumed one. The statement that resuming restores the generators was therefore untested.
- **Change.** `.cpu()` on the two generator states in the restore branch of `taxsem/models/train.py` (two lines; the training
  loop, the data, the models and every parameter are unchanged). New test
  `test_resumed_run_continues_exactly_as_if_it_had_not_stopped` (LightGCN and SimGCL, on the CPU and on the GPU): it stops a run
  after epoch 3, resumes it and compares the per-epoch losses and the final vectors with a run that never stopped. Before the
  change the two GPU cases failed with the error above and the two CPU cases passed; after it all four pass (46 tests pass).
  The test is in `tests/`, which is not part of any freeze.
- **Why it concerns the freeze.** `taxsem/models/train.py` is in stage base, so both stages were frozen again (base hash
  3ee171d7… replaced; the new hashes are in `protocol/FROZEN_base.json` and `protocol/FROZEN_full.json`).
- **Decision on the runs that existed.** Two runs had started before the change: LightGCN, Amazon-Book, seed 42 (finished
  under the previous base hash: 970 epochs, best epoch 870, validation Recall@20 0.09534251393556457, `vectors.npz` sha256
  72b1b4f765a58122469ad1f7a49bee65a30e302293ab6d5026bcbd1f27ce7bc0) and seed 0 (460 epochs under the previous base hash, then
  continued from its checkpoint to epoch 495 under the new one). The supervisor decided on 23/11/2026 to delete every result
  (the whole `log/` folder) and to start the whole workflow again from scratch, so that every run is trained from its first
  epoch under one base hash and none is resumed. Both stages were frozen again for this restart; stage base is unchanged by
  that last freeze (hash 81de9c7f…, the one of the fix), stage full carries the corrected protocol text.
- **Kept for a later check.** The values of the deleted seed 42 are written above. The repeated run of seed 42 should give the
  same best epoch and validation value; it gives the same `vectors.npz` hash only if the GPU computation is deterministic.
  Outcome (24/11/2026; the repeated run stopped after 970 epochs, 12.8 h, under base hash 81de9c7f…): the same number of
  epochs (970), the same best epoch (870), the same validation Recall@20 at the best epoch (0.09534251393556457, equal to the
  last digit), and the same validation Recall@20 at the 17 other epochs for which the first run was noted (epochs 10 to 970,
  equal to 8 digits). The `vectors.npz` sha256 is different (ee010437… against 72b1b4f7…). The first run was deleted, so the
  two arrays could not be compared; a check shows that the hash of a `.npz` file does not depend on the time of saving, so
  some float32 values differ. The GPU computation is therefore not bit-for-bit deterministic, but it reproduces every
  ranking result that was compared. The study claims reproducibility to the precision of the metrics, not bit for bit.
- **Effect on the schedule.** The whole workflow starts again on the evening of 23/11/2026.
- **Not changed.** Configuration, parameters, models, data, prior, controls, selection, statistics and protocol rules.

## 25/11/2026 – Alignment with a companion study; new split, endpoint and budget; workflow restarted

- **Why.** The results of this study may be referred to by a companion study of the group (taxonomy-based fusion inside
  the graph model), and may refer to it, if the study is written up. That needs the same Amazon-Book split and the same
  primary endpoint, and the companion study's sealed test must stay sealed. Decided by the supervisor on 25/11/2026,
  before any sweep or test result of this study; the companion study had no Amazon-Book run yet. The study stays
  independent: its questions, design and conclusions do not depend on the other study (protocol section 14).
- **State before the change.** Two LightGCN Amazon-Book runs had finished on the previous split (seed 42: 970 epochs,
  stopped early, best epoch 870, validation Recall@20 0.09534; seed 0: 1,000 epochs, hit the cap, best epoch 930,
  validation Recall@20 0.09573) and seed 1 was at epoch 147. The run was stopped and every run was deleted (the whole
  `log/` folder); none is used. A note on the cap kept from those runs: on seeds 42 and 0 the best validation value up to
  epoch 800 was 0.29% and 0.84% below the final best, and the last 100 epochs added less than 0.4%.
- **Split.** The companion study's split for every dataset: users with fewer than 3 interactions dropped, ids by original
  id (string sort), one generator `numpy.random.default_rng([2026, user])` per user, test = max(1, ⌊0.2 n⌋), validation =
  max(1, ⌊0.1 n⌋), the rest train (`taxsem/data/interactions.py`). Checked on Amazon-Book: the train and validation rows
  rebuilt here from the public LightGCN files are byte-identical to the companion contract (sha256 9a9ff19f…, 2,407,131
  rows), with identical user and item numbering; the build stops if they differ (pinned in `configs/datasets.json`).
  NumPy is 1.26.4 in both studies.
- **Amazon-Book test split.** The held-out 20% (576,977 rows; the companion study's sealed test, sha256 bf38d832… pinned
  for the optional confirmation) is not written: it is neither trained on nor evaluated. The validation users are split
  with the rule and seed of the companion study's pilot: selection half 26,321 users (`validation.txt`), assessment half
  26,322 users (`test.txt`, the test split of this study, opened once). Users with a target there: 10,559 (LT), 1,527 (NC).
  The companion study will judge its pilot on the same half; its pass rule is fixed in numbers in advance.
- **Primary endpoint.** LT Recall@20 ranked within the long tail (only LT items are candidates), and NC within the
  near-cold group, for the primary family, the selection objective, the replication criterion and the sensitivity
  criterion; the whole-catalogue metrics stay as secondary outcomes (protocol section 9). The reason of this study's own:
  a blind power check on the two finished checkpoints of the previous split (validation only; a null contrast, shuffled
  labels seed 101 against the mean of seeds 102 and 103, additive arm, w = 0.1 and 0.3; no real-taxonomy arm was scored).
  Over the whole catalogue the base LT Recall@20 is 0.0052 and NC 0.00056; the minimum detectable effect (80% power, the
  worst Holm level, 5 seeds extrapolated from 2) is 7–15% relative for LT and 57–274% for NC on 10,559 / 1,527 users,
  against the 2% practical threshold. Within the group the base values are 0.109 (LT) and 0.382 (NC) and the minimum
  detectable effect is 1.5–3.1% (LT) and 1.5–3.6% (NC). On the full held-out rows of the companion study (30,705 / 5,752
  users) it would be 0.9–1.8% and 0.8–1.9%. The scripts were kept outside the repository; they are summarised here.
- **Labels.** The taxonomy rule is unchanged (one label per item, first_informative, merge_t10). Compared with the
  companion study's labels on the 91,599 Amazon-Book items: the same single leaf for 78.6%, our leaf among its several
  labels for 17.3% (it keeps several labels per item), 2.3% invalid here (root only), 1.8% deeper there (we merge small
  leaves), 1 item on another branch. The Amazon-Book taxonomy built on the new split is identical in size to the previous
  one (377 leaves, 36 level-2 groups, 97.72%), because every item has at least 2 train interactions.
- **Training budget.** Written once in `configs/_common.txt` and inherited by both models (as in the companion study's
  configuration): lr 0.001, L2 1e-4, batch 2048, 64 dimensions, 3 layers, validation every epoch, patience 20, cap 1000.
  Before: LightGCN batch 1024 except on Amazon-Book, validation every 10 epochs, patience 10 evaluations (100 epochs);
  SimGCL cap 200. A test pins the effective parameters and checks that no model file overrides a shared key. On the
  previous runs, patience 20 would have stopped LightGCN Amazon-Book near epochs 400–450 with a validation value about 3%
  below the value reached later; the companion study accepts the same for its reference backbone, and this study now
  matches it. The number of runs that hit the cap is reported.
- **Code layout.** Only models in `taxsem/models/` (`lightgcn.py`, `simgcl.py`); `taxsem/nn/` (`graph.py`, `losses.py`,
  `backbones.py`); `taxsem/training/` (`train.py`, `tune.py`); the method is named TaxPrior and lives in
  `taxsem/taxprior/` (before `taxsem/prior/`). TaxPrior trains nothing, so it is treated as a method applied to a model,
  not as a model. The freeze patterns cover the new folders; a test checks that every code file is hashed and that every
  `__init__.py` stays empty (the freeze skips them).
- **Optional companion confirmation.** `taxsem/experiments/companion_confirmation.py`, declared now (protocol section 10):
  only after the companion study has opened its own sealed test, and after this study's Amazon-Book test, the
  configurations already selected and tested here are scored once on its held-out rows (pinned hash and row count), and
  the primary family is reported apart. It changes nothing in this study and is not in `scripts/run_all.sh`.
- **Checks.** 55 tests pass on the CPU and the GPU (new: the companion split rule, the validation halves, the companion
  hash, the companion parts of the build, the within-group ranking against the reference implementation, the inherited
  configuration, the freeze coverage, and the confirmation step in the end-to-end test). Trial runs on the real data
  (written apart and deleted): LightGCN 3 epochs and SimGCL 1 epoch on Amazon-Book, 2 epochs of each on Video Games and
  Arts-Crafts-Sewing; controls, sweep (207 evaluations, 0.66 s each) and selection on the Amazon-Book trial checkpoint, the
  selection checked to maximise the within-group LT endpoint on all 74 rows (threshold 99.5%). No trial sweep on Video
  Games.
- **Not changed.** Research questions, levels of conclusion, item groups, arms, label sources and controls, weight grid,
  thresholds, seeds, statistical tests, the taxonomy rule and the sensitivity analysis design.

## 25/11/2026 (later) – Split made independent of the companion study; workflow restarted again

- **Why.** The study is its own: it may never be written up, and nothing says it will be referred to by the companion
  study. Sharing the split had one cost that does not depend on any later reference: this study's Amazon-Book test split
  could not be the usual 20%, because those rows are the companion study's sealed test, so the entry above used the
  assessment half of the validation users (10,559 users with an LT target). A test opened here on the shared 20% would
  show the taxonomy-against-controls contrasts on the companion study's own test rows before that study is frozen. The
  supervisor chose on 25/11/2026 to keep only the conventions and to give this study its own split.
- **Change.** The same split algorithm with this study's own seed, 42, for every dataset; the usual roles everywhere
  (validation 10%, test 20%, the test opened normally, once); removed: the byte check against the companion contract,
  the validation halves, the companion confirmation step and their tests and configuration. Kept from the entry above:
  the within-group primary endpoint, the training budget written once, the code layout and the name TaxPrior.
- **The 70/10/20 ratios were kept** (80/10/10 and 70/15/15 were considered): the primary contrasts are tested on the test
  split, so the largest test split gives the most power (on Amazon-Book about 30,900 users with an LT target at 20%,
  about 26,000 at 15%, about 21,000 at 10%); 10% validation is enough to stop and choose w; 80% train would move many
  items out of the LT group, which is defined by train interactions; and 70/10/20 is the ratio of the proposal.
- **Data rebuilt** with seed 42. Amazon-Book: 2,129,799 / 277,332 / 576,977 rows (train / validation / test), the same
  sizes as the companion split (the sizes depend on the algorithm only) but other rows: the train and validation rows
  written in the companion format hash to a5c52d18…, not 9a9ff19f…. Of this study's 576,977 test rows, 111,619 (19.3%)
  are in the companion study's held-out part, close to the 20% expected by chance for two splits of the same data;
  this was measured once from the companion study's train and validation file only (its sealed test file was not read).
  Users with a target on the Amazon-Book test split: 30,881 (LT), 5,783 (NC). Item groups: NC 1,785, LT 30,352, Wm
  61,247. The taxonomies have the same size as before (377 / 36 on Amazon-Book) and the sensitivity variants lose the
  same items.
- **The run started under the entry above** (LightGCN, Amazon-Book, seed 42; 78 epochs) was stopped and deleted. The
  stopped process list was checked first; only the five processes of the workflow were stopped.
- **A question on speed** (DataLoader `num_workers`): not used. The training loop has no DataLoader; one epoch on
  Amazon-Book is about 2 s of negative sampling on the CPU and about 51 s of graph propagation on the GPU, so parallel
  workers could save at most about 2 s per epoch and would change the random stream of the sampler.
- **Checks.** 52 tests pass on the CPU and the GPU; data rebuilt; both stages re-frozen (protocol section 13).

## 28/11/2026 – Workflow finished; test splits opened; pre-registered outcomes

This entry records the outcomes declared in advance (protocol section 11) as the workflow computed them; it gives no
reading of them. The readings, the secondary analyses and any analysis made after the test splits were opened
(labelled as such) are written separately.

- **Run.** `scripts/run_all.sh` ran once from 25/11/2026 11:21 to 28/11/2026 05:06, without interruption, under the
  frozen stages (base 6374a635…, full f7e3051a…).
  - Training: 36 runs (per dataset 5 LightGCN and 7 SimGCL: 3 tuning runs, the chosen one reused as seed 42, and 4
    other seeds); none hit the cap of 1,000 epochs. Completed epochs: LightGCN 320–489 (Amazon-Book), 228–294
    (Video Games), 234–283 (Arts-Crafts-Sewing); SimGCL 46–51 for the five seeds of every dataset and 21–92 for the
    tuning runs.
  - SimGCL `ssl_lambda` chosen on validation: Amazon-Book 0.5, Video Games 0.1, Arts-Crafts-Sewing 0.1.
  - Each test split was opened once, under protocol hash f7e3051a…, with no reopening (`results/test_registry.json`):
    Amazon-Book 28/11/2026 03:19, Video Games 03:59, Arts-Crafts-Sewing 04:13. `python scripts/verify_results.py`
    checks the committed result files against the hashes recorded at each opening.
- **Primary family** (Amazon-Book, LightGCN, additive arm, leaf level, threshold 99.5%, Recall@20 ranked within the
  group; paired per-user sign-flip test, 10,000 permutations, Holm correction over the 4 comparisons; 95% bootstrap
  interval; values are means over the 5 seeds):

  | Contrast | Group | Users | TaxPrior (real) | Control | Difference | Relative | 95% CI | p (Holm) | ≥ 2% |
  |---|---|---|---|---|---|---|---|---|---|
  | real − shuffle | LT | 30,881 | 0.1142 | 0.1133 | +0.00090 | +0.80% | [+0.00044, +0.00136] | 0.0004 | no |
  | real − shuffle | NC | 5,783 | 0.4153 | 0.4071 | +0.00819 | +2.01% | [+0.00639, +0.01005] | 0.0004 | yes |
  | real − K-means | LT | 30,881 | 0.1142 | 0.1176 | -0.00340 | -2.89% | [-0.00422, -0.00259] | 0.0004 | yes |
  | real − K-means | NC | 5,783 | 0.4153 | 0.4386 | -0.02330 | -5.31% | [-0.02696, -0.01967] | 0.0004 | yes |

  The four differences are different from zero after the Holm correction. The taxonomy is above the shuffles and
  below K-means on both groups; the practical threshold of 2% is reached by real − shuffle on NC and by both
  real − K-means differences (negative), not by real − shuffle on LT.
- **Replication** (criteria of section 11, declared in advance):

  | Dataset | Criterion | Group | Amazon-Book | This dataset | Met |
  |---|---|---|---|---|---|
  | Video Games | same sign, real − shuffle | LT | +0.00090 | +0.00644 | yes |
  | Video Games | same sign, real − shuffle | NC | +0.00819 | +0.01217 | yes |
  | Video Games | same sign, real − K-means | LT | -0.00340 | +0.00139 | no |
  | Video Games | same sign, real − K-means | NC | -0.02330 | +0.00164 | no |
  | Video Games | D11 ≥ taxonomy (additive, leaf) | LT | – | D11 0.1044, taxonomy 0.1099 | no |
  | Arts-Crafts-Sewing | same sign, real − shuffle | LT | +0.00090 | +0.00352 | yes |
  | Arts-Crafts-Sewing | same sign, real − shuffle | NC | +0.00819 | +0.00665 | yes |
  | Arts-Crafts-Sewing | same sign, real − K-means | LT | -0.00340 | +0.00037 | no |
  | Arts-Crafts-Sewing | same sign, real − K-means | NC | -0.02330 | +0.00156 | no |
  | Arts-Crafts-Sewing | D11 ≥ taxonomy (additive, leaf) | LT | – | D11 0.0713, taxonomy 0.0742 | no |

  Neither dataset meets every criterion: replicated = 0 on both (2 of 5 criteria met on each). The real − shuffle
  differences have the sign of Amazon-Book; the real − K-means differences have the opposite sign (positive; three of
  these four 95% intervals contain zero, see `results/<dataset>/statistics_contrasts.csv`), and D11 is below the
  taxonomy on LT. The D11 row of `results/statistics_replication.csv` holds the taxonomy value in `reference_value` and
  the D11 value in `value`.
- **Taxonomy sensitivity:** robust = 1 for every dataset and model (the sign of real − shuffle and real − K-means is
  kept under the variant taxonomy in every criterion row; `results/<dataset>/statistics_sensitivity.csv`).
- **Files.** The CSV, JSON and `.sha256` files of `results/` are committed byte for byte (`.gitattributes`), because
  the hashes recorded at the test openings were computed on those bytes (the CSV writer ends rows with CRLF). The
  per-user arrays (`*.npz`, about 1.2 GB) and the step logs (they hold local paths) stay local, as `log/` does.

## 28/11/2026 (later) – Results report and tables

- **Written:** `report/RESULTS.md` (the reading of the outcomes recorded in the entry above, the levels of conclusion,
  RQ2, RQ3, limitations), `report/tables/` (every table, generated by `scripts/make_tables.py` from `results/`; nothing
  typed by hand), and `scripts/check_report_numbers.py`, which checks that every number quoted in the report appears in
  the generated tables, this log or the protocol. The README was shortened and now shows the main results.
- **Exploratory analyses after the test opening** (`scripts/exploratory_after_test.py`, `report/tables/exploratory.md`):
  dataset properties, agreement between the taxonomy leaves and the K-means clusters, and the share of nearest items with
  the same leaf. They were decided after the test splits were opened, use only data built from the train split (no
  validation or test interaction), score nothing and test no hypothesis; the report labels them as such.
- **The 2×2 design (direction × norm)** is now shown in full (table T10, at the supervisor's request): its four contrasts
  are the secondary analyses declared in protocol section 11 and were computed by the statistics step; the table only
  reads them. Its "difference of differences" column is arithmetic on two of those contrasts, descriptive, with no
  interval, and was not declared in advance.
- **Three reporting items of the protocol were added to the tables** after a check of the protocol against them: the
  number of runs that hit the epoch cap, at the head of `report/tables/tables.md` (section 5: 0 of 36); the K-means
  n_init sensitivity, table A3 (section 6, descriptive); NDCG@20 of the main configurations, table A4, with a pointer to
  the CSV that holds every metric (section 9). They read the result files; no result was computed again.
- **Final review against the protocol** (28/11/2026): every item the protocol asks to report is in the tables or the
  report; `tests/test_results.py` now checks, with the other tests, that the committed results match the hashes of the
  test openings, that every number of the report and the README is in the generated tables, and that the README's main
  table and its marks match table T5. The README and the report list five contributions, each with its limits.
- No configuration, code under `taxsem/` or protocol file was changed; stages base and full still check OK, and no test
  split was opened again.

## 28/11/2026 (later) – Script to download the raw data and metadata

- **Why.** The repository named the sources (`NOTICE.md`) and the layout (`config_path/config_path.py`) but had no code
  to download the data: a reader had to find 15 files, rename them (the 2014 `meta_Books.json.gz` becomes
  `meta_Books_2014.json`) and decompress six of them by hand.
- **What.** `scripts/download_data.py` (standard library only) downloads the interaction files and the 2014, 2018 and
  2023 metadata of the three datasets into `data/raw/` (the layout of `config_path/config_path.py`; `TAXSEM_RAW_ROOT` is
  respected): 8.1 GB to download, 24.8 GB on disk. It resumes an interrupted download, checks every stored file by size
  and SHA-256 against the file used in the study, and never installs an unverified file. The interaction hashes are
  those of the split manifests; the metadata hashes were computed on 28/11/2026 from the files used in the study, and
  `--check` verifies the 15 local files against them. `tests/test_download_data.py` tests the script offline with a
  local server (fresh, resumed, decompressed, wrong and damaged downloads; the file list against `config_path` and the
  split manifests).
- **Sources checked on 28/11/2026.**
  - Nine files have exactly the size of the files used: the four Amazon-Book files (LightGCN-PyTorch, pinned to commit
    ae21737), the two 5-core files and the three Video Games metadata files.
  - The six files stored decompressed (the Amazon-Book and Arts-Crafts-Sewing metadata of 2014, 2018 and 2023): the
    first 12–27 MB after decompression are identical to the files used, and the gzip trailer gives the same size.
  - Real downloads checked by SHA-256: the four Amazon-Book files, and the 2018 Video Games metadata, interrupted after
    25 s and resumed (the server serves byte ranges).
  - Completed after the commit of the script, into a temporary raw folder: ten files downloaded from the real sources
    and installed with a matching SHA-256, namely the four Amazon-Book files, the four Video Games files (interactions,
    metadata 2014, 2018, 2023) and the Arts-Crafts-Sewing interactions and 2014 metadata (downloaded as .gz and
    decompressed to the 154,116,783-byte file used). A second run skipped the files present, `--check` verified them,
    and no `.part`, `.tmp` or `.unverified` file was left. Not downloaded in full, for their size (about 7.6 GB at about
    0.45 MB/s): the Amazon-Book metadata and the 2018 and 2023 Arts-Crafts-Sewing metadata, checked by their first
    decompressed bytes and gzip trailer (above).
  - The 2014 files of the SNAP mirror (snap.stanford.edu) are another version (Video Games: 23,557,720 bytes against
    23,227,730) and are not used; the datarepo.eng.ucsd.edu mirror answers 404.
- No frozen file was changed.

## 28/11/2026 (later) – Commit messages rewritten; old and new commit hashes

- **What.** Every commit message ended with a `Co-Authored-By` trailer line, added automatically by a tool. The 15
  commits were rebuilt without that line and replaced on the remote. Each new commit object is the old one byte for
  byte (tree, author, committer, dates and time zones), except the parent line, which names the rebuilt parent, and the
  removed line. The trees, and so every file of every commit, are unchanged: checked commit by commit before the push.
- **Hashes cited elsewhere.** The frozen records (`protocol/FROZEN_base.json`, `protocol/FROZEN_full.json`,
  `protocol/freeze.log`) and the entry of 21/11/2026 cite commit e263a4a: it is now commit 8590a8c, with the same tree.
  The frozen records are left as they are.
- The old history is kept by the research group as a git bundle. In the table, the dates are the commit dates (UTC+7),
  unchanged, and `git rev-parse <new>^{tree}` gives the tree column.

| Old | New | Tree (same for both) | Commit date |
|---|---|---|---|
| e263a4a | 8590a8c | 82b57de209f9b593d5511b87a86c7eecc7eb8e84 | 21/11/2026 01:41 |
| ac27ecc | aba8ba9 | a29626821404301c599651271a4d00222a510bec | 21/11/2026 01:45 |
| 011a4e0 | bf10d9c | c70a61f55f81c924c723f6857adf696cc9f9f00a | 21/11/2026 02:25 |
| 46248ca | 539cf1e | 8c22159e03aa780541d17ad2c501faf33b711511 | 21/11/2026 03:06 |
| 22031f1 | f4cb7c0 | 5aa6cafd247cc784c302ce0abf658611d8d79c8d | 21/11/2026 11:20 |
| 3e59584 | 60264ba | 91141ed001100e0e23ef690b87cd7b21df6e32e3 | 23/11/2026 22:43 |
| d3b1bb0 | 9f1f3cf | c31a6762c5747132ea1c5b6d8c49bd000d359906 | 25/11/2026 10:00 |
| 5156877 | 6575fcd | 9e08e5846a836289237875ce3874396628dae899 | 25/11/2026 11:21 |
| cb89a45 | 2789139 | df252efc2f31b033f1e897a2010891f93546aa7f | 28/11/2026 07:41 |
| ba81f0e | b41f2fe | dcbae96cd04e6140248f83cf9cae2dc647e519ed | 28/11/2026 07:56 |
| 790fab2 | 6bb2752 | 23e988f56a7ffcf3bb387f78987ac8dd3f1b63ef | 28/11/2026 08:08 |
| cd87369 | fcd94ab | 6bfc785cc74213deffb73e17618388c7ff254155 | 28/11/2026 08:14 |
| 2beb1b3 | 25e9e1a | 05aeeb6cbba3d18eaeaf912e79793cea3cbbd2e5 | 28/11/2026 08:25 |
| 030a5f6 | 8c314cc | 6ecbf31a39047996e1ddd19ed2ddfc3e14e2dfc4 | 28/11/2026 09:25 |
| f1bf7dd | b07ee06 | 7c02ba0681ad83e954ee30be43b2a6b1a9b2056a | 28/11/2026 09:34 |

- No frozen file was changed.

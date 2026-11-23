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
  The outcome of that comparison will be recorded here.
- **Effect on the schedule.** The whole workflow starts again on the evening of 23/11/2026.
- **Not changed.** Configuration, parameters, models, data, prior, controls, selection, statistics and protocol rules.

# Protocol – The role of taxonomy semantics in representation learning for graph-based recommendation

STATUS: APPROVED and FROZEN (21/11/2026; 3 datasets). Both stages were frozen on 21/11/2026, before any training run;
stage full was frozen again on 21/11/2026, still before any training run, to add the taxonomy sensitivity analysis. After
the first 10 epochs of one run (LightGCN, Amazon-Book, seed 42) both stages were frozen again for a change of file layout
that changes no value (the locations in `config_path/`, one configuration file per model); that run was deleted and started
again from scratch after the freeze, so every run kept for the study was trained under the final stage base. Both changes
are in section 13. Stage base was frozen a third time on 23/11/2026, after one run had finished and another had trained 460
epochs, to fix the code that restores an interrupted run (section 13). Every result that existed was then deleted and
the whole workflow was started again from scratch (both stages frozen again; stage base unchanged by this last freeze), so
every run kept for the study was trained from the first epoch under the final stage base. The hashes are in
`protocol/FROZEN_base.json` and `protocol/FROZEN_full.json`.
The freeze commands:

- Stage base (data and base models, required before training):
  `python -m taxsem.protocol.freeze --stage base --freeze --note "..."`
- Stage full (the whole protocol, required before the validation sweep and the test opening):
  `python -m taxsem.protocol.freeze --stage full --freeze --note "..."`

After a freeze, every change is recorded with its reason in `report/RESEARCH_LOG.md`, then frozen again. The history of
freezes is kept in `protocol/FROZEN_<stage>.json`.

## 0. Principles against leakage and against tuning after seeing results

| Principle | Implementation |
|---|---|
| Parameters and configurations are chosen on validation only | The checkpoint is selected by overall Recall@20 on validation. The weight w is chosen by the rule in section 8. The evaluator refuses the test split unless it is unlocked (`taxsem/protocol/testlock.py`) |
| The test split is opened once | Only `taxsem.experiments.final_test` can open it, and only after the full-stage freeze. Every opening is recorded in `results/test_registry.json`; reopening requires a recorded reason |
| The protocol is fixed before any result | Two-stage freeze with SHA-256 hashes. Training, sweep and test check it before running |
| One "unseen" dataset for replication | No prior is explored on Video Games before the freeze |
| Base models do not use the same default parameters on every dataset | SimGCL sweeps ssl_lambda on validation (section 5) |
| Every file has a hash, every step has a manifest | `split_manifest.json`, `taxonomy_manifest.json`, `table_manifest.json`, `run_manifest.json`, `controls_manifest.json`, `test_manifest.json` |

## 1. Research questions (from the proposal) and levels of conclusion

- **RQ1.** Used as a prior for the item vectors, do prototypes from the real taxonomy improve the ranking of LT items more
  than (a) a shuffled taxonomy that keeps the group sizes and (b) K-means clusters with the same number of groups?
- **RQ2.** How does the effect change with the taxonomy level: leaf, level 2, the combined leaf + parent source, root?
- **RQ3.** How does the effect change with the number of interactions of an item (NC, LT, Wm)?
- **Three levels of conclusion** (declared in advance, applied to each taxonomy source separately; reaching none of them
  is also a valid result):
  - (a) The taxonomy direction carries information if, in the direction arm, the taxonomy beats both the shuffles and the
    root.
  - (b) The taxonomy carries information beyond the behavioural signal if it also beats K-means.
  - (c) The taxonomy helps ranking after the vector norm is controlled if the "direction + D11" cell beats D11 alone.

## 2. Data and split (fixed after the first build)

- Each dataset is filtered by iterative k-core at its own level: **Amazon-Book 10-core; Video Games and Arts-Crafts-Sewing
  5-core**. It is then split **70/10/20 per user**, seed 42.
  - Split algorithm: users in ascending order, each user's items sorted ascending, then shuffled with one
    `random.Random(42)`.
  - Counts: train = round(0.7n), validation = round(0.1n), test = the remainder.
  - Implementation: `taxsem/data/interactions.py`.
- Interactions are implicit feedback: an interaction is a positive (1). Amazon ratings are not used.
- Readable tables are in `data/processed/<dataset>/table/` (`taxsem/data/export.py`):
  - `interactions.csv.gz`: user_id, item_id, interaction, split, leaf_id, leaf, level2_id, level2;
  - `items.csv`: ASIN, train degree, item group, taxonomy status, chosen metadata release;
  - `users.csv`: number of interactions of each user in each split.

  The tables only present the data again. The experiments read the hashed split and taxonomy files directly.
- **Amazon-Book**: the public LightGCN release, train and test merged. It is already 10-core (smallest item degree 10,
  smallest user degree 16), so the filter drops no pair and item ids are unchanged.
- **Video Games**: the 2018 5-core file of Amazon Review Data (`Video_Games_5.json.gz`), re-filtered by iterative 5-core.
  - After duplicate pairs are removed, some users and items fall below 5 interactions. The filter runs 9 rounds and keeps
    453,881 of 473,427 pairs.
  - 15,963 users have exactly 5 interactions and therefore no validation target (round(0.1 × 5) = 0). They are still
    evaluated on test.
  - 7 items have no train interaction. They are out of scope and still ranked; the cold_0 group is only reported.
- **Video Games 10-core** (`data/processed/video-games-10core`, role `explanation_only`): kept to explain the 5-core
  choice. At 10-core only 5,942 users, 3,793 items and 103,778 interactions remain, and the NC group has only 111 items
  (474 test targets). This copy is not used in experiments.
- **Arts-Crafts-Sewing**: the 2018 5-core file of Amazon Review Data (`Arts_Crafts_and_Sewing_5.json.gz`), re-filtered by
  iterative 5-core. The filter runs 10 rounds and keeps 392,935 of 440,318 pairs.
  - 13,943 users have no validation target, for the same reason as in Video Games.
  - 11 items have no train interaction; they are out of scope.

| | Users | Items | Interactions | Train / Validation / Test | Items with 0 train |
|---|---|---|---|---|---|
| Amazon-Book (10-core) | 52,643 | 91,599 | 2,984,108 | 2,088,732 / 296,550 / 598,826 | 0 |
| Video Games (5-core) | 50,626 | 16,882 | 453,881 | 324,979 / 43,730 / 85,172 | 7 |
| Arts-Crafts-Sewing (5-core) | 45,346 | 21,050 | 392,935 | 281,258 / 38,006 / 73,671 | 11 |
| *Video Games 10-core (explanation only)* | *5,942* | *3,793* | *103,778* | *72,510 / 10,164 / 21,104* | *0* |

Roles of the three datasets:
- **Amazon-Book is the primary dataset.** The primary test family of section 11 is on this dataset.
  - The split is rebuilt from scratch, so its test part has never been seen.
  - However, the hypotheses about the vector norm (D11) were formed during an earlier exploration on the validation part
    of another Amazon-Book split. Reports must say so.
  - Its taxonomy is by book genre.
- **Video Games is the main replication dataset, unseen.** No prior has been run and no test has been opened on it.
  Its taxonomy is by platform.
- **Arts-Crafts-Sewing is the secondary replication dataset.** It was already used, test included, in an earlier study of
  the group, with another split and another method, so its results are less independent than those of Video Games. Its
  taxonomy is by craft type.

## 3. Metadata and taxonomy

- Amazon category metadata has three releases: 2014, 2018 and 2023. Implementation: `taxsem/data/metadata.py`.
  - **Each item takes ONE release** by the `first_informative` policy: the earliest release (in the order 2014 → 2018 →
    2023) with a path of depth 2 or more; if there is none, the earliest release with any path.
  - All three datasets use this rule. Items taken from 2014 / 2018 / 2023:
    - Amazon-Book: 21,528 / 54,583 / 15,488. Checked on 20/11/2026: identical to an independent implementation of the
      same rule.
    - Video Games: 12,483 / 4,366 / 33.
    - Arts-Crafts-Sewing: 9,319 / 11,517 / 199.
  - `main_cat` / `main_category` are used only when an item has no path at all, so that no false root is created.
  - HTML tags are stripped from every path segment before the release is chosen. The 2018 Video Games metadata contains
    segments such as `</span></span></span>`.
- One label per item, since multi-label taxonomies are out of scope in the proposal.
  - Within the chosen release, the path is the first one that starts with the root category. If there is none, the first
    path that contains the root category further down is cut from there. Otherwise the item is invalid.
  - As a result, when an item has both a "Kindle Store" path and a "Books" path, the Kindle path is dropped.
- The taxonomy uses the merge_t10 rule on the train split:
  - A leaf with fewer than 10 items with train interactions is merged into its nearest ancestor of depth 2 or more that
    has at least 10 train items. If there is none, the item is invalid.
  - Items with only the root label are invalid.
  - Invalid items are still ranked and evaluated; they only do not build prototypes.
  - Level 2 is the first two segments of the leaf path; the root is the first segment.

| | Leaves | Level 2 | Item coverage | Retained / Merged / Root only / No supported ancestor |
|---|---|---|---|---|
| Amazon-Book | 377 | 36 | 97.72% | 87,701 / 1,813 / 2,021 / 64 |
| Video Games (5-core) | 242 | 20 (by platform, with groups duplicated across releases) | 99.57% | 15,293 / 1,516 / 62 / 11 |
| Arts-Crafts-Sewing (5-core) | 429 | 22 (11 craft types, most of them under two names) | 97.53% | 19,342 / 1,188 / 490 / 15 (15 items without metadata) |
| *Video Games 10-core* | *96* | *17* | *99.60%* | *3,234 / 544 / 4 / 11* |

- **Known limitation: the releases use different category trees.** The audit is in `report/RESEARCH_LOG.md`.
  - Amazon-Book: about 21% of the items carry labels from the 2014 tree. On items present in both releases, the 2014
    level 2 agrees with 2023 in only 55% of the cases. For example, "Literature & Fiction" of 2014 splits in 2023 into
    "Literature & Fiction" and "Mystery".
  - Arts-Crafts-Sewing: 44% of the items carry labels from the 2014 tree. The 2014 and 2018 level 2 agree in only 21% of
    the cases, so the same category appears under two names. The result is 22 level-2 groups, against 11 with the 2018
    release only. Examples:
    - "Beading & Jewelry Making" (1,841 items) and "Beading & Jewelry-Making" (1,504);
    - "Scrapbooking & Stamping" (1,587) and "Scrapbooking" (1,596);
    - "Painting, Drawing & Art Supplies" (1,983) and "Art Supplies" (1,280);
    - "Crafting" (2,266) and "Craft Supplies" (1,872).
  - Video Games: 74% of the items carry labels from the 2014 tree; the 2014 and 2018 level 2 agree in 54% of the cases.
    Examples:
    - older consoles sit either in "More Systems" (2014 release, 3,161 items) or in "Retro Gaming & Microconsoles" (2018
      release, 208 items);
    - "Nintendo 3DS" (252 items) is separate from "Nintendo 3DS & 2DS" (246);
    - 18 items fall into "Legacy Systems" of the 2023 release.
  - Consequence: the leaf level is little affected, since each leaf still groups items of one category. Level 2 and the
    leaf + parent source are split in two, so the semantic signal at these levels may be underestimated. Conclusions for
    RQ2 must state this limitation.
  - **Taxonomy sensitivity analysis** (declared before any training or result; statistics in section 11), at the leaf and
    level-2 levels, additive arm. The same rule as the main taxonomy, applied to fewer releases:
    - Video Games and Arts-Crafts-Sewing: the 2018 release only (a single tree);
    - Amazon-Book: the 2018 and 2023 releases only.
  - **What the variants change, measured on the built taxonomies** (`data/processed/<dataset>/taxonomy_<variant>/
    taxonomy_manifest.json`). Dropping a release also drops the items that only that release describes, so a variant
    differs from the main taxonomy in its labels and in the items it labels:

    | | Leaves | Level 2 | Item coverage | Items labelled by the main taxonomy but not by the variant | Same leaf / level-2 name, among the items labelled by both |
    |---|---|---|---|---|---|
    | Amazon-Book, 2018 + 2023 | 258 | 35 | 78.15% (main 97.72%) | 17,930 | 97.8% / 99.0% |
    | Video Games, 2018 | 210 | 17 | 99.03% (main 99.57%) | 91 | 60.3% / 66.1% |
    | Arts-Crafts-Sewing, 2018 | 318 | 11 | 95.34% (main 97.53%) | 466 | 57.7% / 64.6% |

  - **Why Amazon-Book loses 17,930 labelled items** (checked on 21/11/2026; not an id-matching or parsing problem):
    - All of them have Kindle-style ASINs (`B0…`; 2.2% of the items that keep their label do), and all were labelled from
      the 2014 release. The 2018 Books file has no record of its own for them and the 2023 Books file has one (for a single
      item). Of the 17,929 without a record, 14,607 are not mentioned anywhere in either file; the others appear only in
      the text of other records (3,303 in the 2018 file, 62 in the 2023 file).
    - The ids are read exactly as for the main taxonomy (`asin` in 2014 and 2018, `parent_asin` in 2023), so this is not a
      parsing error. These e-books are presumably listed under the separate Kindle Store category of the later releases;
      those files are not part of this study's data, so this was not checked. A path under "Kindle Store" does not start
      with the root category "Books", so the rule of this section would most likely reject it (`invalid_foreign_root`) even
      if those files were added. The labels are therefore not recoverable under this protocol, and the variant keeps them
      removed.
    - The loss is not random: 14,135 of the 17,930 are in "Literature & Fiction" (36.6% of that group) and "Gay & Lesbian"
      loses 668 of 671. It is also larger exactly where the primary metric is: 24.4% of the labelled LT items (7,507 of
      30,762) and 25.4% of the labelled NC items (507 of 2,000) lose their label, against 17.7% of the Warm items.
    - On the 71,584 items labelled by both taxonomies, 97.8% of the leaf names and 99.0% of the level-2 names are the same.
      On Amazon-Book the variant is therefore mostly **the main taxonomy with those items removed**, not a different tree;
      a difference between the two cannot be read as an effect of the tree without a control for the lost coverage. On
      Video Games and Arts-Crafts-Sewing the trees do differ (a little over half of the leaf names agree) and the loss is
      small (91 and 466 items).
  - **Coverage placebos** are that control. A placebo is the main taxonomy with the same number of labels removed at random,
    matched cell by cell to the labels the variant lost (cell = level-2 group of the main taxonomy × popularity stratum of
    the train degree: 0, 1–5, 6–10, ≥ 11), then rebuilt with the same rule (`taxsem/experiments/
    build_sensitivity_taxonomy.py`). Three placebos per dataset (seeds 0, 1, 2), each with its own controls, sweep and
    selection. Then:
    - placebo − main is the effect of the lost coverage alone (same trees, fewer labels);
    - variant − placebo is the effect beyond it: which items lost their labels, and the change of tree.
  - Reading rule, declared in advance (`configs/experiment.json` → `taxonomy_sensitivity.criterion`): the conclusion is
    robust to the taxonomy releases if, for the leaf level and the groups LT and NC, (real − shuffle) and (real − K-means)
    keep the sign they have under the main taxonomy. If a sign changes: when the placebo changes it too, the change is a
    coverage effect; when it does not and the interval of (variant − placebo) excludes zero, it is due to the labels of the
    items the variant lost; otherwise it is unresolved. The level-2 results are reported next to the leaf results.

## 4. Item groups (by number of TRAIN interactions)

- NC (Near-Cold): 1–5 interactions; LT (Long-Tail): 1–10 interactions, so NC is a subset of LT; Wm (Warm): more than 10.
- Amazon-Book has no item with 0 train interactions. Video Games has 7 such items and Arts-Crafts-Sewing 11 (group
  cold_0, out of scope, only reported).

| | NC | LT | Wm |
|---|---|---|---|
| Amazon-Book | 2,042 | 31,535 | 60,064 |
| Video Games (5-core) | 4,872 | 9,512 | 7,363 |
| Arts-Crafts-Sewing (5-core) | 8,005 | 14,352 | 6,687 |
| *Video Games 10-core* | *111* | *1,413* | *2,380* |

## 5. Base models

- LightGCN and SimGCL are copied from ID-GRec (`taxsem/models/lightgcn.py`, `simgcl.py`) with the authors' permission.
  - The parameters of each model are in its own file, `configs/LightGCN.txt` and `configs/SimGCL.txt` (`key = value`, the
    format of ID-GRec's `configure/*.txt`, with the per-dataset overrides and the SimGCL sweep); what the models share
    (the checkpoint selection rule) is in `configs/_common.txt`.
  - Training is done by `taxsem/models/train.py`. The original ID-GRec trainer is not used, because it selects the epoch
    on the test split.
- **5 seeds: 42, 0, 1, 2, 3.** The proposal lists 3 seeds (42, 0, 1); these are kept.
- Common configuration:
  - Adam, learning rate 0.001, reg 1e-4, 64 dimensions, 3 layers;
  - negatives sampled uniformly over the whole catalogue, train positives excluded;
  - checkpoint selected by overall Recall@20 on validation.
- LightGCN:
  - batch size 1024; on Amazon-Book 2048, as in the original paper ("we increase the mini-batch size to 2048 for speed");
  - at most 1000 epochs, evaluated every 10 epochs, stopped after 10 evaluations without improvement.
- SimGCL:
  - batch size 2048, ε 0.05, τ 0.2;
  - at most 200 epochs, evaluated every epoch, stopped after 20 evaluations without improvement.
  - ssl_lambda: swept over {0.1, 0.5, 2.0} on validation with seed 42 (`python -m taxsem.models.tune`).
    - Selected by overall Recall@20; ties go to the smaller value. Then 5 seeds are run with the chosen value.
    - The main seed-42 run reuses the tuning run of the chosen value.
    - The result is written to `log/SimGCL/<dataset>/tuning.json`.
- Frozen vectors:
  - LightGCN: mean of layers 0..L;
  - SimGCL: mean of layers 1..L.

## 6. Prototype sources and controls (28 main sources per checkpoint, plus 18 n_init sensitivity sources in the additive arm)

- Prototype of a group = mean vector of the items with that label and with ≥ 1 train interaction.
- Target vector: t_i = m · normalize(p_g(i)), where m is the median norm of the vectors of items with train interactions
  in the base checkpoint.
- Sources:
  - Leaf and level 2: real (1), shuffled labels (5 seeds, group sizes and the set of valid items kept), K-means with the
    same number of groups (3 seeds).
  - Leaf + parent source: t = m · normalize(t̂_leaf + t̂_parent), i.e. renormalised to exactly norm m.
    - Shuffle control: shuffle the leaf labels, then derive the parents from the real tree.
    - K-means control: K-means with k_leaf and K-means with k_parent, same seed.
  - Root: one group containing every valid item, the smoothing control. In the additive arm it barely changes the ranking
    among valid items; its main role is in the direction arm.
- K-means:
  - fitted on the frozen vectors of the checkpoint itself, using only valid items with train interactions, then every
    valid item is assigned to its nearest cluster;
  - max_iter = 300;
  - **the main K-means uses n_init = 3**; it is the control of the primary test family.
  - **Sensitivity to n_init ∈ {1, 2}**: 18 extra sources (3 levels × 3 seeds × 2 values), additive arm only, reported
    descriptively.
  - n_init is **not** chosen by ranking results, because that would give the control a tuning dimension the taxonomy does
    not have.
  - Choosing n_init by inertia is meaningless too. With the same random_state, scikit-learn runs the initialisations in
    sequence, so inertia(3) ≤ inertia(2) ≤ inertia(1). The controls step checks this automatically; in the trial run of
    20/11/2026 several combinations gave exactly the same clustering.
  - A source with the same labels as another source reuses its result instead of being scored again.
- K-means is a control that stands for the prototype idea of NCL; it is not NCL.
- Taxonomy sensitivity views (the variant and its coverage placebos, section 3) use the same sources at the leaf and
  level-2 levels only (real, 5 shuffles, 3 K-means with n_init = 3); they have no root, no leaf + parent source and no
  n_init sensitivity. Their K-means controls are fitted on their own labels and stored in `controls_<view>/`.

## 7. Arms (every arm: w = 0 returns exactly the base model)

| Arm | Formula | Items |
|---|---|---|
| additive (main, as in the proposal) | e′ = (1 − w)·e + w·t | Items with a target (valid label) |
| d11 (norm control) | e′ = e·((1 − w) + w·m/‖e‖) | Items with train interactions |
| direction (norm kept) | e′ = ‖e‖·normalize((1 − w)·ê + w·t̂) | LT items with a target |
| direction_d11 | D11 with w_D11 (chosen by the rule in the d11 arm, per seed), then the direction change | As in the two rows above |

Prototypes are always computed on the vectors of the base checkpoint.

## 8. Weight grid and selection rule (validation only)

- Weight grid (17 values): w ∈ {0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1}.
- Main rule: choose the w with the largest LT Recall@20 among the w whose overall Recall@20 is ≥ 99.5% of the base model.
  - Sensitivity: thresholds 98% and 95%.
  - Candidates include w = 0. Ties go to the smaller w.
  - The choice is made separately for every (dataset, model, seed, arm, level, source).
  - In the direction_d11 arm, w = 0 corresponds to D11 alone.
- Sources are always compared at the same threshold, never at the same w.
- Taxonomy sensitivity views: the base model and the additive arm only, and the main threshold (99.5%) only.

## 9. Metrics and evaluation

- Recall@K and NDCG@K with K ∈ {10, 20}, overall and for NC, LT and Wm.
- **Primary metric: LT Recall@20.**
- Full-catalogue ranking. Validation removes train positives; test removes train and validation positives.
- Ties are broken by a fixed permutation (seed 12345).
- Users without a target in a group do not enter that group's mean. NDCG uses the IDCG of the group's own number of
  targets.
- The evaluator is checked against a pure-Python reference implementation (`tests/test_evaluator.py`).

## 10. Test opening

- Opened once per dataset, scoring the base models and every selected configuration at every threshold.
- Command: `python -m taxsem.experiments.final_test --dataset <dataset>`.
- Before the test is opened for a dataset, its sweep and selection steps must be finished.
- The taxonomy sensitivity variant and its placebos (section 3) are scored in the same single opening, from their own
  selection files. The test step refuses to open the split, and records nothing, if one of those selections is missing:
  they could not be added to a split that is opened once. The hash recorded in `results/test_registry.json` is then the
  hash of the hashes of all the selection files.

## 11. Statistical analysis

- Primary test family: {real − shuffle, real − K-means} × {LT, NC}, Recall@20, additive arm, leaf level, LightGCN,
  Amazon-Book, threshold 99.5%.
  - The value of each user is the mean over the 5 seeds; the control is the mean over the replicates (5 shuffles or
    3 K-means) and the 5 seeds.
  - Paired per-user sign-flip test, 10,000 permutations; Holm correction over the 4 comparisons.
  - 95% bootstrap confidence interval (10,000 resamples).
  - Practical threshold: 2% relative.
- Replication on Video Games (main replication) and Arts-Crafts-Sewing (secondary replication): the same comparisons,
  reported per dataset, outside the Holm family. "Replicated" criteria, declared in advance:
  - the difference (real − shuffle) has the same sign as on Amazon-Book;
  - the difference (real − K-means) has the same sign as on Amazon-Book;
  - D11 ≥ taxonomy on LT.
- The 2×2 design and RQ2 (comparison of levels and sources): secondary analyses, reported descriptively with confidence
  intervals.
- Taxonomy sensitivity (`results/<dataset>/statistics_sensitivity.csv`): descriptive, outside the Holm family, main
  threshold, additive arm, leaf and level 2, {real − shuffle, real − K-means}, every model, groups LT, NC and overall. Per
  row: the paired per-user difference under the main taxonomy, under the variant and under the placebos (their mean), each
  with a 95% bootstrap interval; the total change (variant − main); the coverage effect (placebo − main); the effect beyond
  coverage (variant − placebo); whether the sign is kept; and the reading of section 3. `robust` is 1 for a model if the
  sign is kept in every row of the criterion (leaf level, groups LT and NC). The users are the same under every taxonomy, so
  all differences between taxonomies are paired per user.
- How these are computed (`taxsem.experiments.analyze`; main threshold, paired per-user differences, mean over the
  seeds, 95% bootstrap interval):
  - Replication (`results/statistics_replication.csv`): one row per criterion and replication dataset, with `met` and
    `replicated` (1 only if every criterion is met). "Same sign" is checked for every contrast × group of the primary
    family; "D11 ≥ taxonomy on LT" compares LT Recall@20 of D11 alone and of the taxonomy (additive, leaf, real labels),
    LightGCN.
  - Secondary analyses (`results/<dataset>/statistics_secondary.csv`; every model; LT, NC and overall; no p-value):
    conclusion (a) real − shuffle and real − root, (b) real − K-means, in the additive and direction arms, for the leaf,
    level 2 and leaf + parent levels (RQ2); (c) direction_d11 − D11; the 2×2 design: direction − base, D11 − base,
    direction_d11 − direction.

## 12. Workflow, outputs and budget

| Step | Command | Output |
|---|---|---|
| 1. Data | `python -m taxsem.data.prepare --dataset <dataset>` | `data/processed/<dataset>/` (+ `prepare.log`) |
| 1b. Taxonomy sensitivity (before the freeze) | `python -m taxsem.experiments.build_sensitivity_taxonomy` | `data/processed/<dataset>/taxonomy_<view>/` for the variant and each placebo (+ `build.log`) |
| 2. Training | `python -m taxsem.models.tune …`, `python -m taxsem.models.train …` | `log/<Model>/<dataset>/<tag>/seed<k>/`: `training.log`, `config_resolved.json`, `environment.json`, `validation_metrics.json`, `best_validation_model.pt`, `last_model.pt`, `vectors.npz`, `run_manifest.json` |
| 3. Controls | `python -m taxsem.experiments.build_controls` (+ `--sensitivity`) | `log/<Model>/<dataset>/main/seed<k>/controls/` (+ `controls.log`); `controls_<view>/` with `--sensitivity` |
| 4. Validation sweep | `python -m taxsem.experiments.sweep` (+ `--sensitivity`) | `results/<dataset>/validation_sweep.csv` (+ `.log`); `results/<dataset>/sensitivity_<view>/` with `--sensitivity` |
| 5. Selection | `python -m taxsem.experiments.select_configs` (+ `--sensitivity`) | `results/<dataset>/selection.csv` (+ `.sha256`, `.log`); the same in `sensitivity_<view>/` |
| 6. Test | `python -m taxsem.experiments.final_test --dataset <dataset>` | `results/<dataset>/test_metrics.csv`, `test_per_user/`, `test_manifest.json`, `test.log`; `results/test_registry.json`; `test_metrics.csv` and `test_per_user/` also in `sensitivity_<view>/` (same opening) |
| 7. Statistics | `python -m taxsem.experiments.analyze` | `results/<dataset>/statistics_contrasts.csv`, `statistics_secondary.csv`, `statistics_descriptive.csv`, `statistics_sensitivity.csv`, `statistics.log`; `sensitivity_<view>/statistics_descriptive.csv`; `results/statistics_replication.csv` |

All steps can be chained with `bash scripts/run_all.sh` (it stops unless both stages are frozen; `DRY_RUN=1` prints the
commands only). Every step that uses PyTorch takes `--device auto` by default: the GPU when available, otherwise the CPU.
The taxonomy sensitivity taxonomies (step 1b) are built before the freeze, because their manifests are frozen files; they
need only the train degrees, so the base models are not retrained and the base stage of the freeze is unchanged.

Every log line has the form `time | level | module | message`.

Locations: every path is defined in `config_path/config_path.py`, derived from the repository root (no absolute path is
stored). `TAXSEM_RAW_ROOT`, `TAXSEM_LOG_ROOT` and `TAXSEM_RESULT_ROOT` move the folders of the downloaded datasets and
metadata (default `data/raw/<dataset>/` and `data/raw/<dataset>/metadata/`), of the runs (`log/`) and of the results
(`results/`). The built data stays in `data/processed/`, because its manifests are frozen files.

- Sweep: per checkpoint 1 + 46 × 16 (additive, including the 18 n_init sensitivity sources) + 16 (d11) + 28 × 16
  (direction) + 28 × 16 (direction_d11) = 1,649 evaluations. Fewer in practice when sensitivity sources share labels.
  - Measured on an RTX 4060 Ti while the GPU was running another job: about 1.3 s per evaluation on Amazon-Book, i.e.
    about 36 minutes per checkpoint and about 6 hours for 10 checkpoints (2 models × 5 seeds).
  - Video Games and Arts-Crafts-Sewing are much faster, since they have fewer items (16,882 and 21,050, against 91,599).
- Taxonomy sensitivity (4 views per dataset: the variant and 3 placebos; additive arm, leaf and level 2, 9 sources per
  level, main threshold): 1 + 9 × 2 × 16 = 289 evaluations per view and checkpoint, 1,156 per checkpoint. On
  Amazon-Book, at the measured 1.3 s per evaluation, about 25 minutes per checkpoint and about 4.2 hours for the 10
  checkpoints, on top of the main sweep. K-means: 24 fits per checkpoint (6 per view), against 18 for the main controls.
  Test: 19 configurations per view and checkpoint, about 16 s on Amazon-Book. The other two datasets are much cheaper.
- Training is the most expensive part. Each dataset needs 5 LightGCN runs and 7 SimGCL runs (3 tuning runs, the one of
  the chosen value reused as seed 42, plus 4 other seeds); 36 runs for the three datasets.
  - LightGCN on Amazon-Book takes about 55 seconds per epoch while the GPU runs another job (measured 20/11/2026).
  - Measured on 21/11/2026 on a free RTX 4060 Ti (seconds per epoch): Amazon-Book LightGCN 49, SimGCL 153; Video Games
    LightGCN 2.7, SimGCL 5.1; Arts-Crafts-Sewing LightGCN 2.3, SimGCL 4.3. Upper bounds on Amazon-Book (no early stop):
    LightGCN 1,000 epochs ≈ 13.6 h per seed; SimGCL 200 epochs ≈ 8.5 h per run, 7 runs.
  - Test step on Amazon-Book: about 0.85 s per configuration, at most about 4.5 minutes and 1.2 GB of memory per
    checkpoint. Statistics step: about 20 minutes for the three datasets.
  - The other two datasets have only about 15% of the Amazon-Book train interactions.
- Priority order: Amazon-Book → Video Games → Arts-Crafts-Sewing; LightGCN before SimGCL; seeds 42, 0, 1, 2, 3; arms
  additive → d11 → direction → direction_d11.

## 13. Change log after the freeze

| Date | Change | Reason | Approved by |
|---|---|---|---|
| 21/11/2026 | Taxonomy sensitivity analysis added to stage full (sections 3, 6, 8, 10, 11, 12; configuration, code, and the manifests of the variant and placebo taxonomies). Stage base unchanged | The question about the mixture of category trees (section 3) was left as a proposal. Its Amazon-Book variant turned out to remove 17,930 labelled items, 24% of the labelled LT items, so it could not be read as a different tree; coverage placebos were added to separate the two. Declared before any training run or result | Project supervisor (21/11/2026) |
| 21/11/2026 | Locations of every file moved to `config_path/config_path.py` (raw datasets and metadata, log, results; environment variables to relocate them) and removed from `configs/datasets.json`; `configs/models.json` split into one file per model, `configs/LightGCN.txt`, `configs/SimGCL.txt`, plus `configs/_common.txt`; `scripts/run_all.sh` no longer writes `log/` and `results/` in the script. Stages base and full re-frozen. No value changes: the parameters of both models, the raw and metadata files and every built file are identical (checked), and a test pins the effective parameters | The configuration had one fixed layout; the locations are needed in one place so that the data, logs and results can live elsewhere without editing code. Made after the first 10 epochs of one run (LightGCN, Amazon-Book, seed 42), which was stopped, deleted and started again from scratch after the freeze | Project supervisor (21/11/2026) |
| 23/11/2026 | `taxsem/models/train.py`: the two generator states read from `last_model.pt` are moved to the CPU before they are restored (two lines, restore branch only; a test of the resume path added). Stages base and full re-frozen. No parameter, model, data or rule changed | The restart of an interrupted run failed with `TypeError: RNG state must be a torch.ByteTensor`, before any epoch: the checkpoint is loaded onto the GPU and the generator setters need CPU tensors. No result was affected. Every result that existed (one finished run and one run at epoch 495, both started before this change) was deleted and the whole workflow was started again from scratch, so that every run has one base hash and none is resumed | Project supervisor (23/11/2026) |

# Protocol – The role of taxonomy semantics in representation learning for graph-based recommendation

STATUS: APPROVED and FROZEN (21/11/2026; 3 datasets). Both stages were frozen on 21/11/2026, before any training run;
stage full was frozen again on 21/11/2026, still before any training run, to add the taxonomy sensitivity analysis. After
the first 10 epochs of one run (LightGCN, Amazon-Book, seed 42) both stages were frozen again for a change of file layout
that changes no value (the locations in `config_path/`, one configuration file per model); that run was deleted and started
again from scratch after the freeze, so every run kept for the study was trained under the final stage base. Both changes
are in section 13. Stage base was frozen a third time on 23/11/2026, after one run had finished and another had trained 460
epochs, to fix the code that restores an interrupted run (section 13). Every result that existed was then deleted and
the whole workflow was started again from scratch (both stages frozen again; stage base unchanged by this last freeze), so
every run kept for the study was trained from the first epoch under the final stage base. On 25/11/2026 the study was
aligned with a companion study (section 14), before any result of the sweep or the test: the split of every dataset,
the Amazon-Book test split (the assessment half of the validation users, so that the companion study's sealed test is
never used), the primary endpoint (LT Recall@20 ranked within the long tail), the training budget (the same for every
model), the code layout (only models in `taxsem/models/`; the method is TaxPrior, `taxsem/taxprior/`) and an optional
confirmation step (section 10). Every run was deleted and the whole workflow started again from scratch under the new
freeze (section 13). The hashes are in `protocol/FROZEN_base.json` and `protocol/FROZEN_full.json`.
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
| The sealed test of the companion study stays sealed | On Amazon-Book the held-out 20% of the shared split is never written, trained on or evaluated; this study's test split is the assessment half of the validation users (sections 2, 10, 14) |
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
  5-core**. It is then split **70/10/20 per user**, seed 2026, with the split of the companion study (section 14), so
  that both studies share the same Amazon-Book split.
  - Users with fewer than 3 interactions are dropped (none after the k-core filter); users and items are then numbered in
    ascending order of their original ids (string sort).
  - Each user has its own generator `numpy.random.default_rng([2026, user])`, which permutes the user's items (ascending
    ids): the first max(1, ⌊0.2 n⌋) positions are test, the next max(1, ⌊0.1 n⌋) validation, the rest train. A change of
    one user never moves the split of another, and every user has at least one validation and one test interaction.
  - Implementation: `taxsem/data/interactions.py`; NumPy 1.26.4 (NumPy does not promise the same generator streams across
    versions, so the split manifests record the hashes).
- **Amazon-Book: the held-out part and the validation halves.**
  - The train and validation rows built here are checked against the companion contract: they must be byte-identical to
    its `interactions.csv` (pinned SHA-256 `9a9ff19f…` in `configs/datasets.json`; the build stops otherwise). Checked on
    25/11/2026: identical, and the user and item numbering is identical too.
  - The held-out 20% (576,977 rows) is the sealed test of the companion study. It is **not written** here: it is neither
    trained on nor evaluated. Its rows stay ordinary unseen candidates, as in the companion study's own validation.
  - The validation users are split once, with the rule and seed of the companion study's pilot (sorted users permuted by
    `numpy.random.default_rng(2026)`, first half = selection): the **selection half** (26,321 users) is `validation.txt`
    here (early stopping, checkpoint, choice of w); the **assessment half** (26,322 users) is `test.txt`, the test split of
    this study, opened once (section 10).
  - So, on Amazon-Book, "validation" means the selection half and "test" the assessment half. The candidates of the test
    split exclude the user's train rows only (the user has no row in the selection half), as in the companion study's
    validation.
- **Video Games and Arts-Crafts-Sewing** are not used by the companion study. They are split with the same algorithm and
  keep the usual roles (validation 10%, test 20%).
- Interactions are implicit feedback: an interaction is a positive (1). Amazon ratings are not used.
- Readable tables are in `data/processed/<dataset>/table/` (`taxsem/data/export.py`):
  - `interactions.csv.gz`: user_id, item_id, interaction, split, leaf_id, leaf, level2_id, level2;
  - `items.csv`: ASIN, train degree, item group, taxonomy status, chosen metadata release;
  - `users.csv`: number of interactions of each user in each split.

  The tables only present the data again. The experiments read the hashed split and taxonomy files directly.
- **Amazon-Book**: the public LightGCN release, train and test merged. It is already 10-core (smallest item degree 10,
  smallest user degree 16), so the filter drops no pair. Items are numbered by ASIN (string sort), not in the order of the
  LightGCN release.
- **Video Games**: the 2018 5-core file of Amazon Review Data (`Video_Games_5.json.gz`), re-filtered by iterative 5-core.
  - After duplicate pairs are removed, some users and items fall below 5 interactions. The filter runs 9 rounds and keeps
    453,881 of 473,427 pairs.
  - Every user has at least one validation and one test interaction.
  - 2 items have no train interaction. They are out of scope and still ranked; the cold_0 group is only reported.
- **Video Games 10-core** (`data/processed/video-games-10core`, role `explanation_only`): kept to explain the 5-core
  choice. At 10-core only 5,942 users, 3,793 items and 103,778 interactions remain, and the NC group has only 66 items.
  This copy is not used in experiments.
- **Arts-Crafts-Sewing**: the 2018 5-core file of Amazon Review Data (`Arts_Crafts_and_Sewing_5.json.gz`), re-filtered by
  iterative 5-core. The filter runs 10 rounds and keeps 392,935 of 440,318 pairs.
  - Every user has at least one validation and one test interaction.
  - 17 items have no train interaction; they are out of scope.

| | Users | Items | Interactions | Train / Validation / Test (rows used here) | Items with 0 train |
|---|---|---|---|---|---|
| Amazon-Book (10-core) | 52,643 | 91,599 | 2,984,108 | 2,129,799 / 139,313 (selection half) / 138,019 (assessment half); 576,977 held-out rows not used | 0 |
| Video Games (5-core) | 50,626 | 16,882 | 453,881 | 319,634 / 56,560 / 77,687 | 2 |
| Arts-Crafts-Sewing (5-core) | 45,346 | 21,050 | 392,935 | 277,124 / 49,108 / 66,703 | 17 |
| *Video Games 10-core (explanation only)* | *5,942* | *3,793* | *103,778* | *76,253 / 8,635 / 18,890* | *0* |

Roles of the three datasets:
- **Amazon-Book is the primary dataset.** The primary test family of section 11 is on this dataset.
  - Its test split (the assessment half) has never been evaluated, here or in the companion study (whose Amazon-Book runs
    had not started on 25/11/2026). The companion study will use the same half to judge its pilot; its decision rule is
    fixed in numbers in advance, so results seen here cannot move it.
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
| Video Games (5-core) | 242 | 20 (by platform, with groups duplicated across releases) | 99.57% | 15,294 / 1,515 / 62 / 11 |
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
      loses 668 of 671. It is also larger exactly where the primary metric is: 24.4% of the labelled LT items (7,218 of
      29,629) and 23.8% of the labelled NC items (415 of 1,746) lose their label, against 17.9% of the Warm items (counts
      with the train degrees of the split of 25/11/2026).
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
- Amazon-Book has no item with 0 train interactions. Video Games has 2 such items and Arts-Crafts-Sewing 17 (group
  cold_0, out of scope, only reported).
- On Amazon-Book the groups are those of the companion study (its near-cold group = NC; its near-cold and mid-tail groups
  together = LT; its warm group = Wm).

| | NC | LT | Wm |
|---|---|---|---|
| Amazon-Book | 1,793 | 30,360 | 61,239 |
| Video Games (5-core) | 4,989 | 9,594 | 7,286 |
| Arts-Crafts-Sewing (5-core) | 8,121 | 14,437 | 6,596 |
| *Video Games 10-core* | *66* | *1,269* | *2,524* |

- Users with a target on the Amazon-Book test split (assessment half): 10,559 with an LT target and 1,527 with an NC
  target (counted from train degrees and the validation rows only).

## 5. Base models

- LightGCN and SimGCL are copied from ID-GRec (`taxsem/models/lightgcn.py`, `simgcl.py`) with the authors' permission.
  Only models live in `taxsem/models/`; the parts they use are in `taxsem/nn/` (`graph.py`, `losses.py`, and
  `backbones.py`, which builds a model from the data), the training code in `taxsem/training/` (`train.py`, `tune.py`).
  - The configuration is inherited: the training keys every model shares are written once, in `configs/_common.txt`
    (with the checkpoint selection rule and the negative sampling); `configs/LightGCN.txt` and `configs/SimGCL.txt` hold
    only the keys of each model (`key = value`, the format of ID-GRec's `configure/*.txt`) and the SimGCL sweep. A model
    may override a shared key only on purpose; none does (`tests/test_config_path.py` pins the effective parameters).
  - Training is done by `taxsem/training/train.py`. The original ID-GRec trainer is not used, because it selects the epoch
    on the test split.
- **5 seeds: 42, 0, 1, 2, 3.** The proposal lists 3 seeds (42, 0, 1); these are kept.
- Common configuration, the same for both models and every dataset (the conventions of the reference backbone of the
  companion study, section 14):
  - Adam, learning rate 0.001, reg 1e-4, 64 dimensions, 3 layers, batch size 2048;
  - negatives sampled uniformly over the whole catalogue, train positives excluded;
  - validation after every epoch; checkpoint selected by overall Recall@20 on validation (on Amazon-Book: the selection
    half of the validation users, section 2);
  - at most 1000 epochs; stopped after 20 epochs without improvement.
  - The number of runs that hit the epoch cap is reported with every table.
- SimGCL: ε 0.05, τ 0.2.
  - ssl_lambda: swept over {0.1, 0.5, 2.0} on validation with seed 42 (`python -m taxsem.training.tune`).
    - Selected by overall Recall@20; ties go to the smaller value. Then 5 seeds are run with the chosen value.
    - The main seed-42 run reuses the tuning run of the chosen value.
    - The result is written to `log/SimGCL/<dataset>/tuning.json`.
- Frozen vectors:
  - LightGCN: mean of layers 0..L;
  - SimGCL: mean of layers 1..L.

## 6. Prototype sources and controls (28 main sources per checkpoint, plus 18 n_init sensitivity sources in the additive arm)

- The method studied here is called **TaxPrior** (code in `taxsem/taxprior/`): a prior from the taxonomy applied to the
  frozen item vectors (this section and sections 7–8). It trains nothing, so it is a method applied to a model, not a
  model.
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
- Main rule: choose the w with the largest LT Recall@20 ranked within the long tail (the primary endpoint, section 9) among
  the w whose overall Recall@20 is ≥ 99.5% of the base model.
  - Sensitivity: thresholds 98% and 95%.
  - Candidates include w = 0. Ties go to the smaller w.
  - The choice is made separately for every (dataset, model, seed, arm, level, source).
  - In the direction_d11 arm, w = 0 corresponds to D11 alone.
- Sources are always compared at the same threshold, never at the same w.
- Taxonomy sensitivity views: the base model and the additive arm only, and the main threshold (99.5%) only.

## 9. Metrics and evaluation

- Recall@K and NDCG@K with K ∈ {10, 20}, overall and for NC, LT and Wm, ranked over the whole catalogue.
- The same for NC and LT **ranked within the group** (`near_cold_1_5_within`, `long_tail_1_10_within`): the candidates are
  only the items of the group; the targets are the user's targets in the group.
- **Primary metric: LT Recall@20 ranked within the long tail** (`long_tail_1_10_within`; the primary endpoint of the
  companion study). NC is read the same way (`near_cold_1_5_within`). The whole-catalogue LT and NC metrics are secondary
  outcomes, reported in full.
  - Why (decided on 25/11/2026, before any run of the restarted workflow, from a blind check only): over the whole
    catalogue, LT Recall@20 of LightGCN on Amazon-Book is about 0.005 and NC Recall@20 about 0.0006, because LT items
    almost never reach the top 20 of 91,599 items. The minimum detectable effect, estimated from a null contrast (one
    shuffled taxonomy against the mean of two others, so no real-taxonomy arm was scored) on the validation part of the
    two finished checkpoints of the previous split, was 6–15% relative for LT and 50–270% for NC on the evaluation sizes
    of section 2, against the practical threshold of 2%. Within the group the base values are about 0.11 (LT) and 0.38
    (NC) and the same check gives 1.5–3.6%. The research questions, the groups and the contrasts are unchanged; only the
    measurement of "the ranking of LT items" (RQ1) is.
- Full-catalogue removals: validation removes train positives; test removes train and validation positives. The same
  removals apply within a group.
- Ties are broken by a fixed permutation (seed 12345); within a group, by the same permutation restricted to the group.
- Users without a target in a group do not enter that group's mean. NDCG uses the IDCG of the group's own number of
  targets.
- The evaluator, including the within-group ranking, is checked against a pure-Python reference implementation
  (`tests/test_evaluator.py`).

## 10. Test opening

- Opened once per dataset, scoring the base models and every selected configuration at every threshold.
- On Amazon-Book the test split of this study is the assessment half of the validation users of the shared split
  (section 2). The held-out part of the shared split (the sealed test of the companion study) is not part of it.
- Command: `python -m taxsem.experiments.final_test --dataset <dataset>`.
- Before the test is opened for a dataset, its sweep and selection steps must be finished.
- The taxonomy sensitivity variant and its placebos (section 3) are scored in the same single opening, from their own
  selection files. The test step refuses to open the split, and records nothing, if one of those selections is missing:
  they could not be added to a split that is opened once. The hash recorded in `results/test_registry.json` is then the
  hash of the hashes of all the selection files.
- **Companion confirmation (optional, declared in advance).** Only if the companion study has opened its own sealed test
  under its own protocol, and only after this study's Amazon-Book test: the configurations already selected and tested
  here (main taxonomy, every threshold, base models) are scored once more on the companion study's held-out rows
  (`python -m taxsem.experiments.companion_confirmation`; the file must match the pinned SHA-256 and row count). The
  candidates exclude the train rows and both validation halves (the companion study's train and validation). The primary
  family is computed on it with its own Holm correction and reported apart, as a confirmation on the shared test rows; it
  changes no selection, no test result and no conclusion level of this study. It is not part of `scripts/run_all.sh`.

## 11. Statistical analysis

- Primary test family: {real − shuffle, real − K-means} × {LT, NC}, Recall@20 ranked within the group (LT:
  `long_tail_1_10_within`, NC: `near_cold_1_5_within`), additive arm, leaf level, LightGCN, Amazon-Book, threshold 99.5%.
  - The value of each user is the mean over the 5 seeds; the control is the mean over the replicates (5 shuffles or
    3 K-means) and the 5 seeds.
  - Paired per-user sign-flip test, 10,000 permutations; Holm correction over the 4 comparisons.
  - 95% bootstrap confidence interval (10,000 resamples).
  - Practical threshold: 2% relative.
- Replication on Video Games (main replication) and Arts-Crafts-Sewing (secondary replication): the same comparisons,
  reported per dataset, outside the Holm family. "Replicated" criteria, declared in advance:
  - the difference (real − shuffle) has the same sign as on Amazon-Book;
  - the difference (real − K-means) has the same sign as on Amazon-Book;
  - D11 ≥ taxonomy on LT (the primary endpoint).
- The 2×2 design and RQ2 (comparison of levels and sources): secondary analyses, reported descriptively with confidence
  intervals.
- Taxonomy sensitivity (`results/<dataset>/statistics_sensitivity.csv`): descriptive, outside the Holm family, main
  threshold, additive arm, leaf and level 2, {real − shuffle, real − K-means}, every model, groups LT and NC (within-group
  ranking) and overall. Per
  row: the paired per-user difference under the main taxonomy, under the variant and under the placebos (their mean), each
  with a 95% bootstrap interval; the total change (variant − main); the coverage effect (placebo − main); the effect beyond
  coverage (variant − placebo); whether the sign is kept; and the reading of section 3. `robust` is 1 for a model if the
  sign is kept in every row of the criterion (leaf level, the two groups of the primary family). The users are the same
  under every taxonomy, so
  all differences between taxonomies are paired per user.
- How these are computed (`taxsem.experiments.analyze`; main threshold, paired per-user differences, mean over the
  seeds, 95% bootstrap interval):
  - Replication (`results/statistics_replication.csv`): one row per criterion and replication dataset, with `met` and
    `replicated` (1 only if every criterion is met). "Same sign" is checked for every contrast × group of the primary
    family; "D11 ≥ taxonomy on LT" compares the primary endpoint of D11 alone and of the taxonomy (additive, leaf, real
    labels), LightGCN.
  - Secondary analyses (`results/<dataset>/statistics_secondary.csv`; every model; LT and NC within the group and over the
    whole catalogue, Wm and overall (`statistics.secondary_groups`); no p-value):
    conclusion (a) real − shuffle and real − root, (b) real − K-means, in the additive and direction arms, for the leaf,
    level 2 and leaf + parent levels (RQ2); (c) direction_d11 − D11; the 2×2 design: direction − base, D11 − base,
    direction_d11 − direction.

## 12. Workflow, outputs and budget

| Step | Command | Output |
|---|---|---|
| 1. Data | `python -m taxsem.data.prepare --dataset <dataset>` | `data/processed/<dataset>/` (+ `prepare.log`) |
| 1b. Taxonomy sensitivity (before the freeze) | `python -m taxsem.experiments.build_sensitivity_taxonomy` | `data/processed/<dataset>/taxonomy_<view>/` for the variant and each placebo (+ `build.log`) |
| 2. Training | `python -m taxsem.training.tune …`, `python -m taxsem.training.train …` | `log/<Model>/<dataset>/<tag>/seed<k>/`: `training.log`, `config_resolved.json`, `environment.json`, `validation_metrics.json`, `best_validation_model.pt`, `last_model.pt`, `vectors.npz`, `run_manifest.json` |
| 3. Controls | `python -m taxsem.experiments.build_controls` (+ `--sensitivity`) | `log/<Model>/<dataset>/main/seed<k>/controls/` (+ `controls.log`); `controls_<view>/` with `--sensitivity` |
| 4. Validation sweep | `python -m taxsem.experiments.sweep` (+ `--sensitivity`) | `results/<dataset>/validation_sweep.csv` (+ `.log`); `results/<dataset>/sensitivity_<view>/` with `--sensitivity` |
| 5. Selection | `python -m taxsem.experiments.select_configs` (+ `--sensitivity`) | `results/<dataset>/selection.csv` (+ `.sha256`, `.log`); the same in `sensitivity_<view>/` |
| 6. Test | `python -m taxsem.experiments.final_test --dataset <dataset>` | `results/<dataset>/test_metrics.csv`, `test_per_user/`, `test_manifest.json`, `test.log`; `results/test_registry.json`; `test_metrics.csv` and `test_per_user/` also in `sensitivity_<view>/` (same opening) |
| 7. Statistics | `python -m taxsem.experiments.analyze` | `results/<dataset>/statistics_contrasts.csv`, `statistics_secondary.csv`, `statistics_descriptive.csv`, `statistics_sensitivity.csv`, `statistics.log`; `sensitivity_<view>/statistics_descriptive.csv`; `results/statistics_replication.csv` |
| 8. Companion confirmation (optional, section 10) | `python -m taxsem.experiments.companion_confirmation --held-out … --companion-opening …` | `results/amazon-book/companion_confirmation/`: `test_metrics.csv`, `test_per_user/`, `statistics_contrasts.csv`, `manifest.json`, `confirmation.log` |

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
  - Measured on a free RTX 4060 Ti on 25/11/2026 (trial sweep, the within-group ranking included): about 0.66 s per
    evaluation on Amazon-Book, i.e. about 18 minutes per checkpoint and about 3 hours for 10 checkpoints (2 models ×
    5 seeds). An earlier measurement while the GPU ran another job gave about 1.3 s.
  - Video Games and Arts-Crafts-Sewing are much faster, since they have fewer items (16,882 and 21,050, against 91,599).
- Taxonomy sensitivity (4 views per dataset: the variant and 3 placebos; additive arm, leaf and level 2, 9 sources per
  level, main threshold): 1 + 9 × 2 × 16 = 289 evaluations per view and checkpoint, 1,156 per checkpoint. On
  Amazon-Book, at the measured 0.66 s per evaluation, about 13 minutes per checkpoint and about 2.1 hours for the 10
  checkpoints, on top of the main sweep. K-means: 24 fits per checkpoint (6 per view), against 18 for the main controls.
  Test: 19 configurations per view and checkpoint, about 16 s on Amazon-Book. The other two datasets are much cheaper.
- Training is the most expensive part. Each dataset needs 5 LightGCN runs and 7 SimGCL runs (3 tuning runs, the one of
  the chosen value reused as seed 42, plus 4 other seeds); 36 runs for the three datasets.
  - Measured on 25/11/2026 on a free RTX 4060 Ti, with the split, batch size and validation of this version (seconds per
    epoch, validation included): Amazon-Book LightGCN 54, SimGCL 166; Video Games LightGCN 1.4, SimGCL 4.9;
    Arts-Crafts-Sewing LightGCN 1.1, SimGCL 4.0. Validation after every epoch costs about 1 s on Amazon-Book.
  - Upper bounds on Amazon-Book if no run stops early: LightGCN 1,000 epochs ≈ 15 h per seed; SimGCL 1,000 epochs ≈ 46 h
    per run, 7 runs. With patience 20 most runs are expected to stop much earlier (in the companion study's pilot,
    LightGCN with the same conventions stopped between epochs 205 and 435 on another dataset), but this is not known in
    advance.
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
| 23/11/2026 | `taxsem/training/train.py` (then `taxsem/models/train.py`): the two generator states read from `last_model.pt` are moved to the CPU before they are restored (two lines, restore branch only; a test of the resume path added). Stages base and full re-frozen. No parameter, model, data or rule changed | The restart of an interrupted run failed with `TypeError: RNG state must be a torch.ByteTensor`, before any epoch: the checkpoint is loaded onto the GPU and the generator setters need CPU tensors. No result was affected. Every result that existed (one finished run and one run at epoch 495, both started before this change) was deleted and the whole workflow was started again from scratch, so that every run has one base hash and none is resumed | Project supervisor (23/11/2026) |
| 25/11/2026 | Alignment with a companion study (section 14). (1) Split: the split of the companion study for every dataset (seed 2026, one generator per user, held-out parts floored, ids by original id), rebuilt from the same raw files; on Amazon-Book the train and validation rows are checked byte for byte against the companion contract. (2) Amazon-Book test split: the held-out 20% (the companion study's sealed test) is not written; the validation users are split into a selection half (validation) and an assessment half (the test split of this study). (3) Primary endpoint: LT Recall@20 ranked within the long tail (and NC within the near-cold group) for the primary family, the selection objective, the replication criterion and the sensitivity criterion; the whole-catalogue metrics become secondary outcomes (section 9). (4) Training budget written once (`configs/_common.txt`) and the same for both models and every dataset: batch 2048, validation every epoch, patience 20, cap 1000 (before: LightGCN batch 1024 except Amazon-Book, validation every 10 epochs, patience 10 evaluations; SimGCL cap 200). (5) Code layout: only models in `taxsem/models/`; `taxsem/nn/` (graph, losses, model building), `taxsem/training/` (train, tune); the method is named TaxPrior (`taxsem/taxprior/`, before `taxsem/prior/`); the freeze covers the new folders. (6) Optional companion confirmation (section 10, `taxsem/experiments/companion_confirmation.py`). The research questions, groups, arms, sources, controls, weight grid, thresholds and statistical tests are unchanged. Stages base and full re-frozen | The results may be referred to by the companion study, and refer to it, if the study is written up; this needs the same split and endpoint, and the companion study's sealed test must stay sealed. The endpoint change also has a reason of its own: a blind check (null contrasts between shuffled taxonomies only, no real-taxonomy arm scored) showed that a 2% difference cannot be detected with the whole-catalogue metric (section 9). Decided before any sweep or test result. Every run that existed (two finished LightGCN Amazon-Book runs and one at epoch 147, all on the previous split) was deleted and the whole workflow was started again from scratch | Project supervisor (25/11/2026) |

## 14. Relation to the companion study

This study stands on its own: its questions (section 1), design and conclusions do not depend on another study. It shares
some conventions with a companion study of the same group (on taxonomy-based fusion inside the graph model), so that,
if the results are written up, each study can refer to the other on the same data. Nothing here reads the companion
study's code or files at run time; the shared parts are reproduced and checked by hash.

| Shared | How it is checked |
|---|---|
| The Amazon-Book split: same raw files, same algorithm, seed 2026, same user and item numbering (section 2) | The train and validation rows built here are byte-identical to the companion contract (`configs/datasets.json` → `amazon-book.companion.interactions_sha256`; recorded in `split_manifest.json`) |
| The validation halves of its pilot (selection half, assessment half; seed 2026) | Same rule and seed (`taxsem/data/interactions.py`), tested |
| The primary endpoint: LT Recall@20 ranked within the long tail | Same definition (section 9), checked against a reference implementation |
| The training conventions of its reference backbone (lr 0.001, L2 1e-4, batch 2048, 64 dimensions, 3 layers, validation every epoch, patience 20, cap 1000) | `configs/_common.txt`, pinned by a test |

What is not shared: the models and the method (here TaxPrior on frozen vectors; there a gate inside training), the
tuning of the base model (here fixed lr and L2; there a grid), the label rule (here one label per item; there several),
Video Games and Arts-Crafts-Sewing (not used there), and the statistics.

The companion study's sealed test is respected: its rows are never written, trained on or evaluated here (section 2), and
this study's own test split on Amazon-Book is the assessment half of the validation users. Opening it does not open the
companion study's test. The only use of the companion test rows is the optional confirmation of section 10, after the
companion study has opened them itself.

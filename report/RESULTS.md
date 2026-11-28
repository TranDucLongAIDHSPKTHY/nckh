# Results

The whole workflow ran once, from 25/11/2026 to 28/11/2026, under the frozen protocol (stage full f7e3051a…). Each test
split was opened once, with no reopening (`results/test_registry.json`). `python scripts/verify_results.py` checks the
committed result files against the hashes recorded at each opening. Every number below is taken from the generated
tables (`report/tables/tables.md`, built by `python scripts/make_tables.py`) or from the decision log entry of
28/11/2026 (`report/RESEARCH_LOG.md`); `python scripts/check_report_numbers.py report/RESULTS.md --allow 0.0020` checks
this. Table numbers (T1, T2, ...) refer to `report/tables/tables.md`. Recall@20 throughout; "within" means ranked among
the items of the group only (the primary endpoint for LT, protocol section 9).

Sections 1 to 6 report what the protocol declared in advance. Section 7 reports exploratory analyses made after the
test splits were opened; they test nothing and are labelled as such.

**Contributions** (each is detailed below; the README lists the same five):

1. A controlled, pre-registered test of taxonomy semantics, with one control for each of the four alternative
   explanations considered for a gain: chance grouping (shuffled labels), the behavioural signal (K-means clusters of
   the behaviour vectors), smoothing (a root group) and the vector norm (D11); each test split was opened once.
2. Taxonomy semantics carry information: the taxonomy beats a shuffled taxonomy on all three datasets and with both
   models (sections 3 and 4 for LightGCN, T8 for both models), most at the leaf or leaf + parent level and for
   near-cold items (section 6), with the same sign under a taxonomy built from fewer releases (T9). On Amazon-Book the
   gain on LT is small (+0.8%).
3. This information is distinct from the vector norm: the taxonomy direction and D11 each help, alone and on top of
   each other, in every dataset and model (the 2×2 design, section 5).
4. Whether it goes beyond the behavioural signal depends on the dataset: not on Amazon-Book, level or better on the two
   sparser datasets; the primary result is not replicated (section 4), and section 7 gives two explanations to test.
5. A norm control is needed before a gain is attributed to semantics: on Amazon-Book D11 alone raises LT by +6.7% and
   +17.4% (section 5).

## 1. Summary

- **RQ1, against the shuffled taxonomy.** Applied to the frozen item vectors, the real taxonomy ranks LT items better
  than a shuffled taxonomy with the same group sizes, on all three datasets and with both models. On Amazon-Book, the
  primary dataset, the gain is small: +0.8% on LT (below the practical threshold of 2%) and +2.0% on NC, both different
  from zero after the Holm correction. On Video Games and Arts-Crafts-Sewing it is larger: +6.2% and +5.0% on LT,
  +11.2% and +9.2% on NC (LightGCN + TaxPrior, additive arm, leaf level).
- **RQ1, against K-means.** On Amazon-Book, K-means clusters of the same vectors do better than the taxonomy: −2.9% on
  LT and −5.3% on NC (taxonomy − K-means, both different from zero after the Holm correction and beyond the 2%
  threshold). On the two replication datasets the taxonomy is level with or above K-means.
- **Replication, by the rule declared in advance: not replicated** on either dataset (2 of 5 criteria met on each).
  The sign of taxonomy − shuffled replicates; the sign of taxonomy − K-means does not, and D11 alone is below the
  taxonomy on LT, while the criterion asked for D11 at least as good. Both failures go in the direction that favours
  the taxonomy.
- **Levels of conclusion** (secondary, descriptive): (a) the taxonomy direction carries information in every dataset and
  model, with one exception on LT (Amazon-Book, SimGCL, taxonomy − root); (b) beyond the behavioural signal: not on
  Amazon-Book, yes on Video Games and Arts-Crafts-Sewing in the direction arm; (c) beyond the vector norm: yes in every
  dataset and model, by +1.0% to +6.6% on LT.
- **The vector norm matters more than the taxonomy on Amazon-Book.** D11 alone, which changes only the norm of the item
  vectors, raises LT by +6.7% (LightGCN) and +17.4% (SimGCL) there, more than TaxPrior without D11 with any prototype
  source, K-means included (T5).
- **The 2×2 design (direction × norm; secondary, declared in advance):** the taxonomy direction and D11 each improve LT
  and NC in every dataset and model, alone and on top of each other (all 48 intervals above zero, T10). The two add up
  rather than overlap (descriptively), and their combination is the best of the four cells everywhere.
- **Taxonomy sensitivity:** the sign of the primary contrasts is kept under a taxonomy built from fewer metadata
  releases, for every dataset and model (robust = 1).

## 2. Runs and base models

- 36 training runs (per dataset 5 LightGCN and 7 SimGCL runs: 3 tuning runs, the chosen one reused as seed 42, and 4
  other seeds); none hit the cap of 1,000 epochs (also stated at the head of `report/tables/tables.md`, as protocol
  section 5 asks). SimGCL `ssl_lambda` chosen on validation: 0.5 on Amazon-Book, 0.1 on Video Games and
  Arts-Crafts-Sewing (decision log, 28/11/2026).
- Base models on the test split (T2): SimGCL is above LightGCN on overall Recall@20 on every dataset (Amazon-Book 0.1113
  against 0.0935) and on LT within the group (0.1262 against 0.1133); on NC within the group it is below LightGCN on
  Amazon-Book (0.3823 against 0.4069) and above it on the other two datasets. The contrasts below are paired per user
  within each seed, so the spread of the base models across seeds is not their uncertainty (that is the bootstrap
  interval).
- Over the whole catalogue, LT items rarely reach the top 20: LT Recall@20 of LightGCN on Amazon-Book is 0.0041 (T2),
  which is why the primary endpoint ranks LT items within the long tail (protocol section 9).

## 3. Primary test family (Amazon-Book, LightGCN + TaxPrior, additive arm, leaf level)

| Contrast | Group | Users | Relative difference [95% CI] | p (Holm) | Size ≥ 2% |
|---|---|---|---|---|---|
| taxonomy − shuffled | LT (within) | 30,881 | +0.8% [+0.4%, +1.2%] | 0.0004 | no |
| taxonomy − shuffled | NC (within) | 5,783 | +2.0% [+1.6%, +2.5%] | 0.0004 | yes |
| taxonomy − K-means | LT (within) | 30,881 | −2.9% [−3.6%, −2.2%] | 0.0004 | yes |
| taxonomy − K-means | NC (within) | 5,783 | −5.3% [−6.1%, −4.5%] | 0.0004 | yes |

The full table, with the values of each arm and the unadjusted p-values, is T3. The four differences are different from
zero after the Holm correction. The taxonomy is above the shuffled taxonomies and below K-means. Answer to RQ1 on the
primary dataset: the taxonomy carries some information (it beats the shuffles), but less than the clusters of the
behaviour vectors, so conclusion (b) is not reached on Amazon-Book.

The selected weights agree (T5): on Amazon-Book the selection on validation gives the taxonomy a small weight (LightGCN,
additive arm: median w 0.05) and K-means a larger one (0.25).

## 4. Replication (Video Games, Arts-Crafts-Sewing)

| Criterion (declared in advance) | Video Games | Arts-Crafts-Sewing |
|---|---|---|
| taxonomy − shuffled has the sign of Amazon-Book, LT and NC | met (+6.2%, +11.2%) | met (+5.0%, +9.2%) |
| taxonomy − K-means has the sign of Amazon-Book (negative), LT and NC | not met (+1.3%, +1.4%) | not met (+0.5%, +2.0%) |
| D11 alone ≥ taxonomy on LT | not met (0.1044 against 0.1099) | not met (0.0713 against 0.0742) |
| Replicated | 0 | 0 |

Details are in T4. By the rule declared in advance (protocol section 11), neither dataset replicates the primary result.
What fails to replicate is the advantage of K-means and of D11 over the taxonomy: on the two smaller datasets the
taxonomy − K-means differences are positive (three of the four 95% intervals contain zero; Arts-Crafts-Sewing NC
+2.0% [+0.3%, +3.8%]), and the taxonomy is above D11 alone. The taxonomy − shuffled gain is replicated and is larger
than on Amazon-Book. The result of the study is therefore that the comparison of the taxonomy with behaviour-based
groups depends on the dataset; it is not a replicated finding in either direction.

## 5. Levels of conclusion (secondary analyses, leaf level)

Relative difference on LT within the group, with ▲ / ▼ when the 95% bootstrap interval is above / below zero and · when
it contains zero (T6 for LT and NC, with intervals).

| Level | Comparison | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|---|
| (a) | taxonomy − shuffled, direction arm | +1.2% ▲ | +0.4% ▲ | +5.8% ▲ | +3.1% ▲ | +6.3% ▲ | +3.3% ▲ |
| (a) | taxonomy − root, direction arm | +1.1% ▲ | +0.0% · | +6.0% ▲ | +3.0% ▲ | +4.8% ▲ | +3.5% ▲ |
| (b) | taxonomy − K-means, direction arm | +0.1% · | −0.0% · | +2.8% ▲ | +2.4% ▲ | +4.9% ▲ | +2.4% ▲ |
| (b) | taxonomy − K-means, additive arm | −2.9% ▼ | −1.7% ▼ | +1.3% · | +2.9% ▲ | +0.5% · | +2.2% ▲ |
| (c) | D11 + TaxPrior (taxonomy) − D11 alone | +1.8% ▲ | +1.0% ▲ | +5.9% ▲ | +5.0% ▲ | +6.6% ▲ | +6.1% ▲ |
| – | D11 alone − base | +6.7% ▲ | +17.4% ▲ | +0.8% ▲ | +10.1% ▲ | +0.5% ▲ | +7.3% ▲ |

- **(a) The taxonomy direction carries information** in every dataset and model; the only interval that contains zero is
  taxonomy − root on LT for Amazon-Book with SimGCL. On NC every interval of (a) is above zero (T6).
- **(b) Beyond the behavioural signal:** not on Amazon-Book (LT: the intervals contain zero in the direction arm and are
  below zero in the additive arm; NC: below zero in both arms), yes on Video Games and Arts-Crafts-Sewing in the
  direction arm (every interval above zero, LT and NC).
- **(c) Beyond the vector norm:** the taxonomy direction adds to D11 in every dataset and model. With the shuffled
  taxonomy the same cell is no better than D11 alone (T5: on Amazon-Book with LightGCN 0.1209 for both), so the gain
  comes from the labels, not from the change of direction itself.
- **D11 alone** is the largest single change on Amazon-Book and with SimGCL; with LightGCN on the two smaller datasets
  it is small (+0.8% and +0.5%).

### The 2×2 design: direction × norm (T10)

The protocol declares a 2×2 design as a secondary analysis (protocol section 11): the TaxPrior direction change with the
taxonomy labels (factor 1) crossed with D11, a change of the vector norm only (factor 2), at the leaf level. Relative
difference on LT within the group (T10 gives the four cells, the intervals and the same table for NC):

| Contrast | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|
| Direction − base | +1.2% ▲ | +0.3% ▲ | +5.7% ▲ | +3.2% ▲ | +6.1% ▲ | +3.3% ▲ |
| D11 − base | +6.7% ▲ | +17.4% ▲ | +0.8% ▲ | +10.1% ▲ | +0.5% ▲ | +7.3% ▲ |
| Direction, given D11: (D11 + direction) − D11 | +1.8% ▲ | +1.0% ▲ | +5.9% ▲ | +5.0% ▲ | +6.6% ▲ | +6.1% ▲ |
| D11, given direction: (D11 + direction) − direction | +7.4% ▲ | +18.2% ▲ | +1.1% ▲ | +12.0% ▲ | +1.0% ▲ | +10.2% ▲ |

- **Both factors help in every dataset and model, alone and on top of each other:** the 48 intervals of T10 (4
  contrasts, 6 dataset-model cells, LT and NC within the group) all lie above zero.
- **They do not cancel each other.** The direction change adds at least as much Recall@20 on top of D11 as on the base
  model in all 12 rows of T10 (difference of differences from +0.00022 to +0.00597; descriptive only, with no interval
  and no test, and not declared in advance). The combined cell is therefore the best of the four cells in every row.
- **Their sizes differ by dataset and model:** D11 gives most with SimGCL and on Amazon-Book; the direction change gives
  most with LightGCN on the two smaller datasets.
- **Limits.** With K-means labels in place of the taxonomy, the combined cell is higher on Amazon-Book with LightGCN
  (0.1242 against 0.1230, T5), so on that dataset the gain of the direction change is not specific to the taxonomy
  (level (b) above).

## 6. Taxonomy level (RQ2), item groups (RQ3) and sensitivity

- **RQ2 (T7, A1).** In the additive arm the taxonomy − shuffled gain is smallest at level 2 in every dataset, model and
  group (LT and NC within the group), and largest at the leaf or the leaf + parent source; for example on Video Games
  with LightGCN, on LT: +6.2% (leaf), +1.0% (level 2), +3.4% (leaf + parent). The root source leaves the ranking almost
  unchanged (A1: Amazon-Book, LightGCN, additive arm 0.1132 against 0.1133 for the base model). Level-2 results must be
  read with the limitation on mixed category trees (section 8).
- **RQ3 (T8).** The taxonomy − shuffled gain is larger on NC than on LT (within the group) in every dataset and model,
  e.g. +2.0% against +0.8% on Amazon-Book and +11.2% against +6.2% on Video Games (LightGCN). On Wm items and overall
  the taxonomy − shuffled differences lie between −0.3% and +1.7%: by the selection rule, a weight is a candidate only
  if it keeps overall Recall@20 at or above 99.5% of the base model on validation. Over the whole catalogue, K-means is
  far above the taxonomy on LT in five of the six cells (for example −25.0% on Amazon-Book and −20.4% on Video Games
  with LightGCN; the interval of Arts-Crafts-Sewing with SimGCL contains zero), so on that secondary outcome K-means is
  better on every dataset with LightGCN.
- **Taxonomy sensitivity (T9).** Under a taxonomy built from fewer metadata releases, the sign of taxonomy − shuffled
  and taxonomy − K-means is kept in all four criterion rows for every dataset and model (robust = 1). The few rows whose
  sign changes are outside the criterion (level 2 or overall) and are listed with their reading in T9.
- **Selection threshold (A2).** With thresholds 98% and 95% instead of 99.5%, the taxonomy, shuffled and K-means values
  are unchanged on Amazon-Book and change by at most 0.0020 elsewhere.
- **K-means n_init (A3; declared as a descriptive sensitivity, protocol section 6).** With n_init 1 or 2 instead of 3,
  the K-means values change by at most 0.0005 on LT and 0.0027 on NC (within the group), and the sign of taxonomy −
  K-means is the same for every n_init, at every level, in every dataset and model.
- **NDCG (A4).** NDCG@20 orders the taxonomy against the shuffled taxonomy and against K-means as Recall@20 does
  (additive arm, leaf level, LT and NC within the group) in every dataset and model. Every metric of every
  configuration is in `results/<dataset>/statistics_descriptive.csv`.

## 7. Exploratory analyses after the test opening (not part of the protocol)

These analyses (`report/tables/exploratory.md`, built by `python scripts/exploratory_after_test.py`) were made after the
test splits were opened, to describe why Amazon-Book differs from the other two datasets. They use only data built from
the train split and test no hypothesis.

- **Amazon-Book has richer behaviour data and a coarser taxonomy** (E1). It has more train interactions per item (mean
  23.3, against 18.9 and 13.2) and a smaller share of LT items (33%, against 57% and 68%). Its taxonomy has 237 labelled
  items per leaf, against 69 and 48; the median LT item sits in a leaf of 1,497 items, against 302 and 88, and 65% of
  the items of that leaf are Wm items (39% and 30%). The prototype of an LT item on Amazon-Book is therefore the mean of
  a large, mostly well-trained group.
- **The taxonomy and K-means agree less on Amazon-Book** (E2): NMI 0.368 (LightGCN), against 0.507 on Video Games and
  0.466 on Arts-Crafts-Sewing.
- **The behaviour vectors already group items of the same leaf** far above chance on every dataset (E3): among the 10
  nearest items of an LT item, 0.248 share its leaf on Amazon-Book (chance 0.031), 0.345 on Video Games (chance 0.035)
  and 0.147 on Arts-Crafts-Sewing (chance 0.008), with LightGCN.
- **Reading.** Two explanations fit the data and cannot be separated with three datasets: (i) where items have more
  interactions, clusters of the behaviour vectors are better prototypes than the taxonomy; (ii) where the taxonomy is
  coarse relative to the catalogue, its prototypes are too broad to help LT items. They differ in what they predict when
  only one factor changes, which a new pre-registered study could test (section 9).

## 8. Limitations

- **One primary dataset.** The confirmatory test is on Amazon-Book only; the replication datasets differ from it in
  size, density and taxonomy at the same time.
- **TaxPrior edits frozen vectors.** The prior is applied after training; a prior used during training could behave
  differently, and is not tested here.
- **K-means uses the same vectors** it is compared on, and with the number of groups of the taxonomy; it is a stand-in
  for behaviour-based prototypes, not NCL.
- **The D11 hypotheses** were formed on the validation part of another Amazon-Book split, before this study's split was
  built; the D11 criterion held on Amazon-Book (D11 alone 0.1209 against 0.1142 for the taxonomy, T5) and not on the
  other two datasets.
- **Arts-Crafts-Sewing** was used, test included, in an earlier study by the same group with another split and method,
  so its replication is less independent; Video Games was unseen before the freeze.
- **Mixed category trees.** The three metadata releases use different category trees, which splits some level-2 groups:
  on the Amazon-Book items present in both the 2014 and the 2023 release, level 2 agrees in only 55% of the cases
  (protocol section 3). The leaf level is little affected; the taxonomy sensitivity analysis (T9) addresses it.
- **One label per item and implicit feedback only**; multi-label taxonomies and ratings are out of scope.
- **The endpoint and the split were set on 25/11/2026**, before any run of the final workflow, after a blind power
  check; the whole-catalogue metrics are reported as secondary outcomes (T2, T5, T8). The earlier runs were deleted and
  are not used (decision log).
- **Exploratory analyses** (section 7) were made after the test was opened and are descriptions, not tests.

## 9. Possible next step (not done)

A new study, frozen before it is run, could separate the two explanations of section 7 by changing one factor at a time
on Amazon-Book: (i) remove train interactions at random to reach the density of the smaller datasets, with the taxonomy
fixed; (ii) use a finer taxonomy (more, smaller leaves), with the interactions fixed. The present results would stay as
they are; such a study would be reported as an addition, with its own hypotheses and decision rule.

## 10. Reproducing these tables

```bash
python scripts/verify_results.py          # the committed result files against the hashes recorded at the test opening
python scripts/make_tables.py             # report/tables/tables.md and the CSV of every table
python scripts/exploratory_after_test.py  # report/tables/exploratory.md (needs the local data/ and log/ folders)
```

`make_tables.py` needs `data/processed/<dataset>/item_train_degree.npy`, which `python -m taxsem.data.prepare` rebuilds;
the other inputs are committed.

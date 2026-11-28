# Result tables

Built by `python scripts/make_tables.py` from the files in `results/` (test split, opened once per dataset; see
`report/RESEARCH_LOG.md`, 28/11/2026). Recall@20 throughout unless stated. TaxPrior is the taxonomy prior applied to the
frozen item vectors of the base model (protocol sections 6–8); "taxonomy", "shuffled taxonomy", "K-means" and "root" are
its prototype sources. Do not edit by hand: change the script and run it again.

Training runs behind every table: 36 (LightGCN and SimGCL, 3 datasets, 5 seeds, plus the SimGCL tuning runs);
0 of them hit the epoch cap (1,000 epochs; protocol section 5). Every metric of every configuration (Recall and
NDCG at 10 and 20, every group and threshold) is in `results/<dataset>/statistics_descriptive.csv`; table A4 gives
NDCG@20 of the main configurations.

## T1. Datasets, item groups and taxonomies

| Dataset | Users | Items | Train / validation / test | NC items (1–5) | LT items (1–10) | Wm items (> 10) | Items without train | Leaves / level-2 groups | Taxonomy coverage | Test users with an LT / NC target |
|---|---|---|---|---|---|---|---|---|---|---|
| Amazon-Book | 52,643 | 91,599 | 2,129,799 / 277,332 / 576,977 | 1,785 | 30,352 (33%) | 61,247 | 0 | 377 / 36 | 97.7% | 30,881 / 5,783 |
| Video Games | 50,626 | 16,882 | 319,634 / 56,560 / 77,687 | 4,926 | 9,579 (57%) | 7,297 | 6 | 242 / 20 | 99.6% | 11,772 / 5,693 |
| Arts-Crafts-Sewing | 45,346 | 21,050 | 277,124 / 49,108 / 66,703 | 8,217 | 14,419 (68%) | 6,618 | 13 | 429 / 22 | 97.5% | 17,025 / 9,425 |

- Groups by number of train interactions (protocol section 4); NC is a part of LT.
- Split 70/10/20 per user, seed 42 (protocol section 2).

## T2. Base models on the test split (mean ± standard deviation over the 5 seeds)

| Dataset | Model | Recall@20 LT (within) | Recall@20 NC (within) | Recall@20 overall | NDCG@20 overall | Recall@20 LT | Recall@20 NC | Recall@20 Wm |
|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | 0.1133 ± 0.0014 | 0.4069 ± 0.0027 | 0.0935 ± 0.0011 | 0.0807 ± 0.0010 | 0.0041 ± 0.0001 | 0.0006 ± 0.0002 | 0.1077 ± 0.0013 |
| Amazon-Book | SimGCL | 0.1262 ± 0.0012 | 0.3823 ± 0.0045 | 0.1113 ± 0.0002 | 0.0980 ± 0.0002 | 0.0092 ± 0.0001 | 0.0024 ± 0.0003 | 0.1261 ± 0.0003 |
| Video Games | LightGCN | 0.1035 ± 0.0017 | 0.1089 ± 0.0035 | 0.1640 ± 0.0007 | 0.0799 ± 0.0006 | 0.0145 ± 0.0015 | 0.0055 ± 0.0006 | 0.1959 ± 0.0007 |
| Video Games | SimGCL | 0.1135 ± 0.0011 | 0.1244 ± 0.0026 | 0.1785 ± 0.0008 | 0.0889 ± 0.0005 | 0.0085 ± 0.0005 | 0.0033 ± 0.0004 | 0.2149 ± 0.0011 |
| Arts-Crafts-Sewing | LightGCN | 0.0709 ± 0.0009 | 0.0722 ± 0.0022 | 0.1672 ± 0.0008 | 0.0981 ± 0.0009 | 0.0189 ± 0.0005 | 0.0105 ± 0.0006 | 0.2271 ± 0.0009 |
| Arts-Crafts-Sewing | SimGCL | 0.0866 ± 0.0004 | 0.0884 ± 0.0011 | 0.1806 ± 0.0009 | 0.1111 ± 0.0005 | 0.0115 ± 0.0006 | 0.0046 ± 0.0006 | 0.2504 ± 0.0011 |

- "within": ranked among the items of the group only (the primary endpoint for LT, protocol section 9); the other columns rank over the whole catalogue.

## T3. Primary test family: Amazon-Book, LightGCN + TaxPrior (additive arm, leaf level), threshold 99.5%

| Contrast | Group | Users | Taxonomy | Control | Difference | Relative [95% CI] | p | p (Holm) | Size ≥ 2% |
|---|---|---|---|---|---|---|---|---|---|
| taxonomy − shuffled | LT (within) | 30,881 | 0.1142 | 0.1133 | +0.00090 | +0.8% [+0.4%, +1.2%] ▲ | 0.0002 | 0.0004 | no |
| taxonomy − shuffled | NC (within) | 5,783 | 0.4153 | 0.4071 | +0.00819 | +2.0% [+1.6%, +2.5%] ▲ | 0.0001 | 0.0004 | yes |
| taxonomy − K-means | LT (within) | 30,881 | 0.1142 | 0.1176 | -0.00340 | -2.9% [-3.6%, -2.2%] ▼ | 0.0001 | 0.0004 | yes |
| taxonomy − K-means | NC (within) | 5,783 | 0.4153 | 0.4386 | -0.02330 | -5.3% [-6.1%, -4.5%] ▼ | 0.0001 | 0.0004 | yes |

- Recall@20 ranked within the group; the value of a user is the mean over the 5 seeds, the control is the mean over its replicates (5 shuffles or 3 K-means) and the seeds (protocol section 11).
- Paired per-user sign-flip test (10,000 permutations), Holm correction over the 4 comparisons; 95% bootstrap interval (10,000 resamples), shown relative to the control.
- ▲ / ▼: the 95% interval is above / below zero; ·: it contains zero. "Size ≥ 2%": the absolute relative difference reaches the practical threshold of 2%, whatever its sign.

## T4. Replication on Video Games and Arts-Crafts-Sewing (criteria declared in advance)

| Dataset | Criterion | Group | Amazon-Book difference | Difference here | Relative [95% CI] or values | Met | Replicated |
|---|---|---|---|---|---|---|---|
| Video Games | same sign as Amazon-Book: taxonomy − shuffled | LT (within) | +0.00090 | +0.00644 | +6.2% [+4.7%, +7.8%] ▲ (p = 0.0001) | yes | 0 |
| Video Games | same sign as Amazon-Book: taxonomy − shuffled | NC (within) | +0.00819 | +0.01217 | +11.2% [+8.7%, +13.7%] ▲ (p = 0.0001) | yes | 0 |
| Video Games | same sign as Amazon-Book: taxonomy − K-means | LT (within) | -0.00340 | +0.00139 | +1.3% [-0.2%, +2.8%] · (p = 0.0940) | no | 0 |
| Video Games | same sign as Amazon-Book: taxonomy − K-means | NC (within) | -0.02330 | +0.00164 | +1.4% [-0.9%, +3.7%] · (p = 0.2373) | no | 0 |
| Video Games | D11 alone ≥ taxonomy (additive, leaf) | LT (within) | – | -0.00547 | D11 0.1044, taxonomy 0.1099 | no | 0 |
| Arts-Crafts-Sewing | same sign as Amazon-Book: taxonomy − shuffled | LT (within) | +0.00090 | +0.00352 | +5.0% [+3.9%, +6.1%] ▲ (p = 0.0001) | yes | 0 |
| Arts-Crafts-Sewing | same sign as Amazon-Book: taxonomy − shuffled | NC (within) | +0.00819 | +0.00665 | +9.2% [+7.5%, +11.0%] ▲ (p = 0.0001) | yes | 0 |
| Arts-Crafts-Sewing | same sign as Amazon-Book: taxonomy − K-means | LT (within) | -0.00340 | +0.00037 | +0.5% [-0.7%, +1.7%] · (p = 0.4228) | no | 0 |
| Arts-Crafts-Sewing | same sign as Amazon-Book: taxonomy − K-means | NC (within) | -0.02330 | +0.00156 | +2.0% [+0.3%, +3.8%] ▲ (p = 0.0227) | no | 0 |
| Arts-Crafts-Sewing | D11 alone ≥ taxonomy (additive, leaf) | LT (within) | – | -0.00298 | D11 0.0713, taxonomy 0.0742 | no | 0 |

- Same configuration as the primary family (LightGCN, additive arm, leaf level, threshold 99.5%); outside the Holm family, so p is not adjusted.
- "Replicated" is 1 only if every criterion of the dataset is met (protocol section 11).
- For the D11 row, "Difference here" is D11 alone − taxonomy.

## T5-amazon-book. Amazon-Book: test results at the leaf level, threshold 99.5%

| Model | Arm | Prototype source | Recall@20 LT (within) | Recall@20 NC (within) | Recall@20 overall | Recall@20 LT | Recall@20 NC | Selected w: median [range] |
|---|---|---|---|---|---|---|---|---|
| LightGCN | – | – | 0.1133 | 0.4069 | 0.0935 | 0.00407 | 0.00062 | – |
| LightGCN + D11 | D11 alone | – | 0.1209 | 0.4109 | 0.0946 | 0.02162 | 0.01144 | 0.7 [0.6–0.7] |
| LightGCN + TaxPrior | TaxPrior, additive | taxonomy | 0.1142 | 0.4153 | 0.0935 | 0.00413 | 0.00060 | 0.05 [0.025–0.075] |
| LightGCN + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.1133 | 0.4071 | 0.0935 | 0.00407 | 0.00062 | 0 [0–0.05] |
| LightGCN + TaxPrior | TaxPrior, additive | K-means | 0.1176 | 0.4386 | 0.0944 | 0.00551 | 0.00099 | 0.25 [0.15–0.25] |
| LightGCN + TaxPrior | TaxPrior, direction | taxonomy | 0.1146 | 0.4195 | 0.0936 | 0.00438 | 0.00062 | 0.1 [0.05–0.1] |
| LightGCN + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.1132 | 0.4067 | 0.0935 | 0.00403 | 0.00058 | 0.05 [0–0.1] |
| LightGCN + TaxPrior | TaxPrior, direction | K-means | 0.1145 | 0.4256 | 0.0937 | 0.00542 | 0.00069 | 0.15 [0–0.2] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.1230 | 0.4262 | 0.0945 | 0.02606 | 0.01417 | 0.15 [0.075–0.15]; D11 0.7 [0.6–0.7] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.1209 | 0.4109 | 0.0945 | 0.02163 | 0.01138 | 0 [0–0.05]; D11 0.7 [0.6–0.7] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | K-means | 0.1242 | 0.4339 | 0.0943 | 0.03163 | 0.01520 | 0.15 [0.075–0.2]; D11 0.7 [0.6–0.7] |
| SimGCL | – | – | 0.1262 | 0.3823 | 0.1113 | 0.00918 | 0.00244 | – |
| SimGCL + D11 | D11 alone | – | 0.1481 | 0.4218 | 0.1131 | 0.04993 | 0.03496 | 0.9 [0.8–0.9] |
| SimGCL + TaxPrior | TaxPrior, additive | taxonomy | 0.1276 | 0.3947 | 0.1114 | 0.00945 | 0.00248 | 0.075 [0–0.1] |
| SimGCL + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.1261 | 0.3819 | 0.1113 | 0.00919 | 0.00243 | 0 [0–0.075] |
| SimGCL + TaxPrior | TaxPrior, additive | K-means | 0.1297 | 0.4038 | 0.1126 | 0.01065 | 0.00310 | 0.2 [0.1–0.25] |
| SimGCL + TaxPrior | TaxPrior, direction | taxonomy | 0.1265 | 0.3871 | 0.1113 | 0.00926 | 0.00246 | 0.025 [0–0.075] |
| SimGCL + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.1261 | 0.3816 | 0.1113 | 0.00914 | 0.00245 | 0.075 [0–0.15] |
| SimGCL + TaxPrior | TaxPrior, direction | K-means | 0.1266 | 0.3885 | 0.1113 | 0.00956 | 0.00266 | 0.05 [0–0.1] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.1496 | 0.4318 | 0.1130 | 0.05205 | 0.03638 | 0.075 [0.025–0.15]; D11 0.9 [0.8–0.9] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.1480 | 0.4211 | 0.1132 | 0.04921 | 0.03437 | 0.05 [0–0.2]; D11 0.9 [0.8–0.9] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | K-means | 0.1485 | 0.4243 | 0.1130 | 0.05160 | 0.03575 | 0.025 [0–0.075]; D11 0.9 [0.8–0.9] |

- Means over the 5 seeds and, for the controls, over the replicates (5 shuffles, 3 K-means).
- w is chosen on validation for every seed and source (protocol section 8); w = 0 is the base model. In the D11 + TaxPrior arm, D11 is applied first with its own w ("D11").
- The root source is in table A1.

## T5-video-games. Video Games: test results at the leaf level, threshold 99.5%

| Model | Arm | Prototype source | Recall@20 LT (within) | Recall@20 NC (within) | Recall@20 overall | Recall@20 LT | Recall@20 NC | Selected w: median [range] |
|---|---|---|---|---|---|---|---|---|
| LightGCN | – | – | 0.1035 | 0.1089 | 0.1640 | 0.01452 | 0.00551 | – |
| LightGCN + D11 | D11 alone | – | 0.1044 | 0.1103 | 0.1639 | 0.01714 | 0.00709 | 0.1 [0.075–0.15] |
| LightGCN + TaxPrior | TaxPrior, additive | taxonomy | 0.1099 | 0.1205 | 0.1648 | 0.01520 | 0.00615 | 0.15 [0.15–0.2] |
| LightGCN + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.1034 | 0.1084 | 0.1639 | 0.01447 | 0.00553 | 0 [0–0.05] |
| LightGCN + TaxPrior | TaxPrior, additive | K-means | 0.1085 | 0.1189 | 0.1650 | 0.01909 | 0.00746 | 0.25 [0.15–0.3] |
| LightGCN + TaxPrior | TaxPrior, direction | taxonomy | 0.1094 | 0.1204 | 0.1640 | 0.01670 | 0.00606 | 0.25 [0.1–0.3] |
| LightGCN + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.1034 | 0.1085 | 0.1640 | 0.01435 | 0.00548 | 0.025 [0–0.1] |
| LightGCN + TaxPrior | TaxPrior, direction | K-means | 0.1064 | 0.1116 | 0.1641 | 0.01815 | 0.00613 | 0.15 [0.1–0.25] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.1106 | 0.1225 | 0.1638 | 0.01973 | 0.00764 | 0.2 [0.15–0.3]; D11 0.1 [0.075–0.15] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.1042 | 0.1103 | 0.1639 | 0.01693 | 0.00692 | 0.025 [0–0.1]; D11 0.1 [0.075–0.15] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | K-means | 0.1070 | 0.1140 | 0.1639 | 0.02057 | 0.00751 | 0.15 [0.075–0.2]; D11 0.1 [0.075–0.15] |
| SimGCL | – | – | 0.1135 | 0.1244 | 0.1785 | 0.00848 | 0.00335 | – |
| SimGCL + D11 | D11 alone | – | 0.1250 | 0.1448 | 0.1850 | 0.03430 | 0.02129 | 0.7 [0.6–0.75] |
| SimGCL + TaxPrior | TaxPrior, additive | taxonomy | 0.1205 | 0.1372 | 0.1806 | 0.00955 | 0.00451 | 0.25 [0.15–0.3] |
| SimGCL + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.1135 | 0.1243 | 0.1784 | 0.00850 | 0.00337 | 0.025 [0–0.15] |
| SimGCL + TaxPrior | TaxPrior, additive | K-means | 0.1172 | 0.1313 | 0.1823 | 0.01153 | 0.00488 | 0.25 [0.15–0.4] |
| SimGCL + TaxPrior | TaxPrior, direction | taxonomy | 0.1172 | 0.1307 | 0.1785 | 0.00878 | 0.00333 | 0.15 [0.1–0.25] |
| SimGCL + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.1137 | 0.1243 | 0.1784 | 0.00841 | 0.00334 | 0.025 [0–0.15] |
| SimGCL + TaxPrior | TaxPrior, direction | K-means | 0.1144 | 0.1255 | 0.1785 | 0.00918 | 0.00351 | 0.1 [0–0.15] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.1312 | 0.1571 | 0.1841 | 0.04027 | 0.02304 | 0.3 [0.25–0.3]; D11 0.7 [0.6–0.75] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.1250 | 0.1449 | 0.1850 | 0.03428 | 0.02124 | 0 [0–0.075]; D11 0.7 [0.6–0.75] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | K-means | 0.1266 | 0.1468 | 0.1847 | 0.03807 | 0.02274 | 0.1 [0–0.2]; D11 0.7 [0.6–0.75] |

- Means over the 5 seeds and, for the controls, over the replicates (5 shuffles, 3 K-means).
- w is chosen on validation for every seed and source (protocol section 8); w = 0 is the base model. In the D11 + TaxPrior arm, D11 is applied first with its own w ("D11").
- The root source is in table A1.

## T5-arts-crafts-and-sewing. Arts-Crafts-Sewing: test results at the leaf level, threshold 99.5%

| Model | Arm | Prototype source | Recall@20 LT (within) | Recall@20 NC (within) | Recall@20 overall | Recall@20 LT | Recall@20 NC | Selected w: median [range] |
|---|---|---|---|---|---|---|---|---|
| LightGCN | – | – | 0.0709 | 0.0722 | 0.1672 | 0.01887 | 0.01049 | – |
| LightGCN + D11 | D11 alone | – | 0.0713 | 0.0732 | 0.1669 | 0.02011 | 0.01145 | 0.075 [0.025–0.1] |
| LightGCN + TaxPrior | TaxPrior, additive | taxonomy | 0.0742 | 0.0790 | 0.1671 | 0.02038 | 0.01133 | 0.1 [0.075–0.15] |
| LightGCN + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.0707 | 0.0724 | 0.1671 | 0.01892 | 0.01050 | 0.025 [0–0.075] |
| LightGCN + TaxPrior | TaxPrior, additive | K-means | 0.0739 | 0.0774 | 0.1674 | 0.02272 | 0.01292 | 0.25 [0.1–0.3] |
| LightGCN + TaxPrior | TaxPrior, direction | taxonomy | 0.0752 | 0.0810 | 0.1674 | 0.02254 | 0.01135 | 0.3 [0.25–0.3] |
| LightGCN + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.0708 | 0.0725 | 0.1672 | 0.01874 | 0.01047 | 0.025 [0–0.15] |
| LightGCN + TaxPrior | TaxPrior, direction | K-means | 0.0717 | 0.0736 | 0.1673 | 0.02080 | 0.01103 | 0.1 [0–0.2] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.0760 | 0.0821 | 0.1670 | 0.02416 | 0.01249 | 0.3 [0.25–0.3]; D11 0.075 [0.025–0.1] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.0711 | 0.0733 | 0.1669 | 0.01997 | 0.01145 | 0.025 [0–0.1]; D11 0.075 [0.025–0.1] |
| LightGCN + TaxPrior | D11 + TaxPrior, direction | K-means | 0.0722 | 0.0741 | 0.1669 | 0.02225 | 0.01208 | 0.1 [0.025–0.2]; D11 0.075 [0.025–0.1] |
| SimGCL | – | – | 0.0866 | 0.0884 | 0.1806 | 0.01153 | 0.00457 | – |
| SimGCL + D11 | D11 alone | – | 0.0930 | 0.1000 | 0.1856 | 0.04574 | 0.03271 | 0.7 [0.7–0.8] |
| SimGCL + TaxPrior | TaxPrior, additive | taxonomy | 0.0923 | 0.1018 | 0.1838 | 0.01676 | 0.00828 | 0.4 [0.3–0.4] |
| SimGCL + TaxPrior | TaxPrior, additive | shuffled taxonomy | 0.0866 | 0.0884 | 0.1807 | 0.01152 | 0.00458 | 0 [0–0.075] |
| SimGCL + TaxPrior | TaxPrior, additive | K-means | 0.0903 | 0.0947 | 0.1861 | 0.01719 | 0.00864 | 0.3 [0.2–0.4] |
| SimGCL + TaxPrior | TaxPrior, direction | taxonomy | 0.0895 | 0.0940 | 0.1808 | 0.01254 | 0.00464 | 0.25 [0.2–0.3] |
| SimGCL + TaxPrior | TaxPrior, direction | shuffled taxonomy | 0.0866 | 0.0883 | 0.1806 | 0.01150 | 0.00456 | 0 [0–0.075] |
| SimGCL + TaxPrior | TaxPrior, direction | K-means | 0.0874 | 0.0900 | 0.1808 | 0.01278 | 0.00497 | 0.15 [0.05–0.25] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | taxonomy | 0.0986 | 0.1095 | 0.1832 | 0.05432 | 0.03827 | 0.3 [0.25–0.3]; D11 0.7 [0.7–0.8] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | shuffled taxonomy | 0.0929 | 0.1000 | 0.1856 | 0.04561 | 0.03262 | 0 [0–0.1]; D11 0.7 [0.7–0.8] |
| SimGCL + TaxPrior | D11 + TaxPrior, direction | K-means | 0.0941 | 0.1018 | 0.1838 | 0.05055 | 0.03506 | 0.15 [0.05–0.25]; D11 0.7 [0.7–0.8] |

- Means over the 5 seeds and, for the controls, over the replicates (5 shuffles, 3 K-means).
- w is chosen on validation for every seed and source (protocol section 8); w = 0 is the base model. In the D11 + TaxPrior arm, D11 is applied first with its own w ("D11").
- The root source is in table A1.

## T6-long_tail. Levels of conclusion (protocol section 1), leaf level, LT (within): relative difference [95% CI]

| Comparison | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|
| (a) taxonomy − shuffled | +1.2% [+0.8%, +1.6%] ▲ | +0.4% [+0.2%, +0.5%] ▲ | +5.8% [+4.1%, +7.5%] ▲ | +3.1% [+2.0%, +4.1%] ▲ | +6.3% [+4.4%, +8.2%] ▲ | +3.3% [+2.2%, +4.5%] ▲ |
| (a) taxonomy − root | +1.1% [+0.7%, +1.6%] ▲ | +0.0% [-0.2%, +0.3%] · | +6.0% [+4.1%, +7.8%] ▲ | +3.0% [+1.9%, +4.0%] ▲ | +4.8% [+2.8%, +6.8%] ▲ | +3.5% [+2.3%, +4.8%] ▲ |
| (b) taxonomy − K-means, direction arm | +0.1% [-0.4%, +0.6%] · | -0.0% [-0.3%, +0.2%] · | +2.8% [+1.3%, +4.3%] ▲ | +2.4% [+1.5%, +3.4%] ▲ | +4.9% [+3.1%, +6.7%] ▲ | +2.4% [+1.5%, +3.5%] ▲ |
| (b) taxonomy − K-means, additive arm | -2.9% [-3.6%, -2.2%] ▼ | -1.7% [-2.2%, -1.2%] ▼ | +1.3% [-0.2%, +2.8%] · | +2.9% [+1.4%, +4.3%] ▲ | +0.5% [-0.7%, +1.7%] · | +2.2% [+0.6%, +3.8%] ▲ |
| (c) D11 + TaxPrior (taxonomy) − D11 alone | +1.8% [+1.2%, +2.3%] ▲ | +1.0% [+0.7%, +1.3%] ▲ | +5.9% [+4.4%, +7.5%] ▲ | +5.0% [+3.5%, +6.4%] ▲ | +6.6% [+4.7%, +8.5%] ▲ | +6.1% [+4.7%, +7.5%] ▲ |
| D11 alone − base | +6.7% [+6.0%, +7.5%] ▲ | +17.4% [+16.2%, +18.6%] ▲ | +0.8% [+0.3%, +1.4%] ▲ | +10.1% [+8.1%, +12.1%] ▲ | +0.5% [+0.1%, +0.9%] ▲ | +7.3% [+5.5%, +9.2%] ▲ |

- Secondary analyses: descriptive, 95% bootstrap intervals, no p-value (protocol section 11); ▲ / ▼: the interval is above / below zero, ·: it contains zero.
- (a) and (b, direction) use the direction arm; (c) compares the D11 + TaxPrior direction cell with D11 alone.

## T6-near_cold. Levels of conclusion (protocol section 1), leaf level, NC (within): relative difference [95% CI]

| Comparison | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|
| (a) taxonomy − shuffled | +3.2% [+2.6%, +3.7%] ▲ | +1.4% [+1.1%, +1.7%] ▲ | +10.9% [+8.2%, +13.5%] ▲ | +5.1% [+3.5%, +6.8%] ▲ | +11.7% [+9.0%, +14.3%] ▲ | +6.4% [+4.7%, +8.2%] ▲ |
| (a) taxonomy − root | +3.2% [+2.7%, +3.7%] ▲ | +1.5% [+1.1%, +1.9%] ▲ | +9.6% [+6.8%, +12.3%] ▲ | +5.7% [+4.0%, +7.4%] ▲ | +10.5% [+7.8%, +13.2%] ▲ | +6.0% [+4.3%, +7.8%] ▲ |
| (b) taxonomy − K-means, direction arm | -1.4% [-2.0%, -0.9%] ▼ | -0.4% [-0.7%, -0.1%] ▼ | +7.9% [+5.5%, +10.2%] ▲ | +4.2% [+2.7%, +5.7%] ▲ | +10.0% [+7.5%, +12.4%] ▲ | +4.4% [+2.9%, +6.0%] ▲ |
| (b) taxonomy − K-means, additive arm | -5.3% [-6.1%, -4.5%] ▼ | -2.3% [-3.1%, -1.5%] ▼ | +1.4% [-0.9%, +3.7%] · | +4.5% [+2.0%, +6.9%] ▲ | +2.0% [+0.3%, +3.8%] ▲ | +7.5% [+4.9%, +10.1%] ▲ |
| (c) D11 + TaxPrior (taxonomy) − D11 alone | +3.7% [+3.1%, +4.4%] ▲ | +2.4% [+1.9%, +2.8%] ▲ | +11.0% [+8.7%, +13.4%] ▲ | +8.5% [+6.3%, +10.6%] ▲ | +12.2% [+9.5%, +14.9%] ▲ | +9.6% [+7.6%, +11.5%] ▲ |
| D11 alone − base | +1.0% [+0.4%, +1.5%] ▲ | +10.3% [+9.1%, +11.5%] ▲ | +1.4% [+0.7%, +2.1%] ▲ | +16.4% [+13.6%, +19.3%] ▲ | +1.3% [+0.8%, +1.9%] ▲ | +13.1% [+10.7%, +15.5%] ▲ |

- Secondary analyses: descriptive, 95% bootstrap intervals, no p-value (protocol section 11); ▲ / ▼: the interval is above / below zero, ·: it contains zero.
- (a) and (b, direction) use the direction arm; (c) compares the D11 + TaxPrior direction cell with D11 alone.

## T7-long_tail. Taxonomy level (RQ2), LT (within): relative difference [95% CI]

| Arm | Comparison | Level | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|---|---|
| TaxPrior, additive | taxonomy − shuffled | leaf | +0.8% [+0.4%, +1.2%] ▲ | +1.1% [+0.8%, +1.5%] ▲ | +6.2% [+4.7%, +7.8%] ▲ | +6.1% [+4.6%, +7.7%] ▲ | +5.0% [+3.9%, +6.1%] ▲ | +6.6% [+4.7%, +8.5%] ▲ |
| TaxPrior, additive | taxonomy − shuffled | level 2 | +0.1% [-0.2%, +0.4%] · | +0.7% [+0.4%, +0.9%] ▲ | +1.0% [+0.3%, +1.6%] ▲ | +2.6% [+1.6%, +3.5%] ▲ | +0.6% [+0.1%, +1.1%] ▲ | +1.4% [+0.5%, +2.2%] ▲ |
| TaxPrior, additive | taxonomy − shuffled | leaf + parent | +0.5% [+0.2%, +0.9%] ▲ | +1.2% [+0.9%, +1.6%] ▲ | +3.4% [+2.4%, +4.4%] ▲ | +5.5% [+4.0%, +7.0%] ▲ | +3.0% [+2.1%, +4.0%] ▲ | +5.5% [+3.8%, +7.2%] ▲ |
| TaxPrior, additive | taxonomy − K-means | leaf | -2.9% [-3.6%, -2.2%] ▼ | -1.7% [-2.2%, -1.2%] ▼ | +1.3% [-0.2%, +2.8%] · | +2.9% [+1.4%, +4.3%] ▲ | +0.5% [-0.7%, +1.7%] · | +2.2% [+0.6%, +3.8%] ▲ |
| TaxPrior, additive | taxonomy − K-means | level 2 | -0.5% [-0.9%, -0.1%] ▼ | -1.0% [-1.4%, -0.6%] ▼ | +0.3% [-0.4%, +1.1%] · | +2.2% [+1.3%, +3.2%] ▲ | +0.5% [+0.0%, +1.0%] ▲ | +0.9% [+0.0%, +1.7%] ▲ |
| TaxPrior, additive | taxonomy − K-means | leaf + parent | -3.2% [-3.7%, -2.6%] ▼ | -2.2% [-2.7%, -1.7%] ▼ | -1.0% [-2.2%, +0.2%] · | +2.7% [+1.3%, +4.1%] ▲ | +0.2% [-0.9%, +1.3%] · | +2.2% [+0.6%, +3.7%] ▲ |
| TaxPrior, direction | taxonomy − shuffled | leaf | +1.2% [+0.8%, +1.6%] ▲ | +0.4% [+0.2%, +0.5%] ▲ | +5.8% [+4.1%, +7.5%] ▲ | +3.1% [+2.0%, +4.1%] ▲ | +6.3% [+4.4%, +8.2%] ▲ | +3.3% [+2.2%, +4.5%] ▲ |
| TaxPrior, direction | taxonomy − shuffled | level 2 | +0.1% [-0.3%, +0.4%] · | +0.3% [+0.1%, +0.5%] ▲ | +1.7% [+0.6%, +2.8%] ▲ | +0.5% [+0.0%, +0.9%] ▲ | +0.6% [-0.5%, +1.8%] · | +0.3% [-0.4%, +0.9%] · |
| TaxPrior, direction | taxonomy − shuffled | leaf + parent | +1.0% [+0.5%, +1.4%] ▲ | +0.2% [+0.0%, +0.4%] ▲ | +5.0% [+3.4%, +6.5%] ▲ | +2.1% [+1.3%, +2.9%] ▲ | +4.6% [+3.1%, +6.2%] ▲ | +2.0% [+1.0%, +3.1%] ▲ |
| TaxPrior, direction | taxonomy − K-means | leaf | +0.1% [-0.4%, +0.6%] · | -0.0% [-0.3%, +0.2%] · | +2.8% [+1.3%, +4.3%] ▲ | +2.4% [+1.5%, +3.4%] ▲ | +4.9% [+3.1%, +6.7%] ▲ | +2.4% [+1.5%, +3.5%] ▲ |
| TaxPrior, direction | taxonomy − K-means | level 2 | -0.1% [-0.5%, +0.3%] · | +0.3% [+0.0%, +0.5%] ▲ | +1.4% [+0.4%, +2.5%] ▲ | +0.7% [+0.2%, +1.2%] ▲ | +1.4% [+0.3%, +2.5%] ▲ | +0.1% [-0.6%, +0.7%] · |
| TaxPrior, direction | taxonomy − K-means | leaf + parent | -0.2% [-0.7%, +0.3%] · | -0.0% [-0.2%, +0.2%] · | +2.6% [+1.2%, +4.0%] ▲ | +1.8% [+1.0%, +2.6%] ▲ | +4.2% [+2.7%, +5.8%] ▲ | +1.6% [+0.7%, +2.6%] ▲ |

- Secondary analyses, threshold 99.5%; ▲ / ▼ / · as in table T6.

## T7-near_cold. Taxonomy level (RQ2), NC (within): relative difference [95% CI]

| Arm | Comparison | Level | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|---|---|
| TaxPrior, additive | taxonomy − shuffled | leaf | +2.0% [+1.6%, +2.5%] ▲ | +3.3% [+2.8%, +3.9%] ▲ | +11.2% [+8.7%, +13.7%] ▲ | +10.3% [+7.7%, +12.9%] ▲ | +9.2% [+7.5%, +11.0%] ▲ | +15.2% [+12.3%, +18.1%] ▲ |
| TaxPrior, additive | taxonomy − shuffled | level 2 | +0.9% [+0.5%, +1.3%] ▲ | +2.4% [+2.0%, +2.9%] ▲ | +1.7% [+0.7%, +2.8%] ▲ | +4.9% [+3.3%, +6.6%] ▲ | +0.7% [-0.1%, +1.5%] · | +3.2% [+2.0%, +4.5%] ▲ |
| TaxPrior, additive | taxonomy − shuffled | leaf + parent | +1.5% [+1.2%, +1.9%] ▲ | +3.9% [+3.3%, +4.4%] ▲ | +5.8% [+4.1%, +7.5%] ▲ | +9.8% [+7.2%, +12.3%] ▲ | +7.6% [+6.0%, +9.2%] ▲ | +13.1% [+10.6%, +15.7%] ▲ |
| TaxPrior, additive | taxonomy − K-means | leaf | -5.3% [-6.1%, -4.5%] ▼ | -2.3% [-3.1%, -1.5%] ▼ | +1.4% [-0.9%, +3.7%] · | +4.5% [+2.0%, +6.9%] ▲ | +2.0% [+0.3%, +3.8%] ▲ | +7.5% [+4.9%, +10.1%] ▲ |
| TaxPrior, additive | taxonomy − K-means | level 2 | -1.6% [-2.1%, -1.1%] ▼ | -3.8% [-4.6%, -3.1%] ▼ | +0.8% [-0.4%, +1.9%] · | +4.7% [+3.0%, +6.4%] ▲ | +0.5% [-0.3%, +1.2%] · | +2.1% [+0.9%, +3.4%] ▲ |
| TaxPrior, additive | taxonomy − K-means | leaf + parent | -5.5% [-6.3%, -4.8%] ▼ | -5.7% [-6.6%, -4.7%] ▼ | -1.7% [-3.6%, +0.2%] · | +5.7% [+3.2%, +8.2%] ▲ | +2.3% [+0.6%, +3.9%] ▲ | +6.9% [+4.6%, +9.2%] ▲ |
| TaxPrior, direction | taxonomy − shuffled | leaf | +3.2% [+2.6%, +3.7%] ▲ | +1.4% [+1.1%, +1.7%] ▲ | +10.9% [+8.2%, +13.5%] ▲ | +5.1% [+3.5%, +6.8%] ▲ | +11.7% [+9.0%, +14.3%] ▲ | +6.4% [+4.7%, +8.2%] ▲ |
| TaxPrior, direction | taxonomy − shuffled | level 2 | +1.5% [+1.1%, +1.9%] ▲ | +1.4% [+1.1%, +1.8%] ▲ | +3.7% [+2.1%, +5.2%] ▲ | +1.0% [+0.3%, +1.6%] ▲ | +2.1% [+0.6%, +3.6%] ▲ | +1.4% [+0.5%, +2.3%] ▲ |
| TaxPrior, direction | taxonomy − shuffled | leaf + parent | +3.1% [+2.6%, +3.6%] ▲ | +1.1% [+0.8%, +1.4%] ▲ | +8.3% [+6.0%, +10.5%] ▲ | +3.3% [+2.0%, +4.5%] ▲ | +9.0% [+6.8%, +11.1%] ▲ | +4.5% [+2.9%, +6.0%] ▲ |
| TaxPrior, direction | taxonomy − K-means | leaf | -1.4% [-2.0%, -0.9%] ▼ | -0.4% [-0.7%, -0.1%] ▼ | +7.9% [+5.5%, +10.2%] ▲ | +4.2% [+2.7%, +5.7%] ▲ | +10.0% [+7.5%, +12.4%] ▲ | +4.4% [+2.9%, +6.0%] ▲ |
| TaxPrior, direction | taxonomy − K-means | level 2 | -0.4% [-0.8%, +0.1%] · | -0.2% [-0.5%, +0.1%] · | +3.5% [+1.9%, +5.0%] ▲ | +1.2% [+0.5%, +2.0%] ▲ | +3.7% [+2.2%, +5.2%] ▲ | +1.2% [+0.4%, +2.1%] ▲ |
| TaxPrior, direction | taxonomy − K-means | leaf + parent | -1.6% [-2.1%, -1.0%] ▼ | -1.3% [-1.6%, -1.0%] ▼ | +6.0% [+3.8%, +8.1%] ▲ | +2.9% [+1.7%, +4.1%] ▲ | +8.9% [+6.8%, +11.0%] ▲ | +3.2% [+1.9%, +4.6%] ▲ |

- Secondary analyses, threshold 99.5%; ▲ / ▼ / · as in table T6.

## T8. Item groups (RQ3): TaxPrior additive arm, leaf level, relative difference [95% CI]

| Comparison | Group | Amazon-Book LightGCN | Amazon-Book SimGCL | Video Games LightGCN | Video Games SimGCL | Arts-Crafts-Sewing LightGCN | Arts-Crafts-Sewing SimGCL |
|---|---|---|---|---|---|---|---|
| taxonomy − shuffled | LT (within) | +0.8% [+0.4%, +1.2%] ▲ | +1.1% [+0.8%, +1.5%] ▲ | +6.2% [+4.7%, +7.8%] ▲ | +6.1% [+4.6%, +7.7%] ▲ | +5.0% [+3.9%, +6.1%] ▲ | +6.6% [+4.7%, +8.5%] ▲ |
| taxonomy − shuffled | NC (within) | +2.0% [+1.6%, +2.5%] ▲ | +3.3% [+2.8%, +3.9%] ▲ | +11.2% [+8.7%, +13.7%] ▲ | +10.3% [+7.7%, +12.9%] ▲ | +9.2% [+7.5%, +11.0%] ▲ | +15.2% [+12.3%, +18.1%] ▲ |
| taxonomy − shuffled | LT | +1.5% [-1.1%, +4.2%] · | +2.9% [+1.6%, +4.2%] ▲ | +5.0% [+0.3%, +9.9%] ▲ | +12.4% [+5.9%, +19.2%] ▲ | +7.7% [+5.5%, +9.9%] ▲ | +45.4% [+37.7%, +53.1%] ▲ |
| taxonomy − shuffled | NC | -3.0% [-13.4%, +4.5%] · | +2.3% [-7.3%, +11.3%] · | +11.3% [+1.1%, +21.6%] ▲ | +33.9% [+15.2%, +55.0%] ▲ | +8.0% [+4.1%, +12.0%] ▲ | +80.7% [+58.3%, +104.3%] ▲ |
| taxonomy − shuffled | Wm | -0.0% [-0.2%, +0.1%] · | +0.1% [+0.0%, +0.2%] ▲ | +0.4% [+0.1%, +0.8%] ▲ | +1.1% [+0.9%, +1.4%] ▲ | -0.3% [-0.6%, -0.1%] ▼ | +0.7% [+0.3%, +1.1%] ▲ |
| taxonomy − shuffled | Overall | +0.0% [-0.1%, +0.2%] · | +0.2% [+0.1%, +0.3%] ▲ | +0.5% [+0.2%, +0.9%] ▲ | +1.2% [+0.9%, +1.5%] ▲ | -0.0% [-0.3%, +0.3%] · | +1.7% [+1.3%, +2.1%] ▲ |
| taxonomy − K-means | LT (within) | -2.9% [-3.6%, -2.2%] ▼ | -1.7% [-2.2%, -1.2%] ▼ | +1.3% [-0.2%, +2.8%] · | +2.9% [+1.4%, +4.3%] ▲ | +0.5% [-0.7%, +1.7%] · | +2.2% [+0.6%, +3.8%] ▲ |
| taxonomy − K-means | NC (within) | -5.3% [-6.1%, -4.5%] ▼ | -2.3% [-3.1%, -1.5%] ▼ | +1.4% [-0.9%, +3.7%] · | +4.5% [+2.0%, +6.9%] ▲ | +2.0% [+0.3%, +3.8%] ▲ | +7.5% [+4.9%, +10.1%] ▲ |
| taxonomy − K-means | LT | -25.0% [-29.0%, -21.3%] ▼ | -11.2% [-12.9%, -9.6%] ▼ | -20.4% [-24.6%, -16.1%] ▼ | -17.1% [-22.8%, -11.6%] ▼ | -10.3% [-12.5%, -8.1%] ▼ | -2.5% [-6.8%, +1.6%] · |
| taxonomy − K-means | NC | -39.7% [-73.9%, -14.1%] ▼ | -19.8% [-35.9%, -7.3%] ▼ | -17.5% [-27.0%, -8.7%] ▼ | -7.6% [-20.8%, +5.6%] · | -12.3% [-16.6%, -8.1%] ▼ | -4.1% [-13.1%, +5.2%] · |
| taxonomy − K-means | Wm | -0.6% [-0.9%, -0.3%] ▼ | -0.9% [-1.1%, -0.7%] ▼ | +0.3% [-0.0%, +0.6%] · | -0.7% [-1.0%, -0.4%] ▼ | +0.3% [-0.0%, +0.6%] · | -1.3% [-1.7%, -1.0%] ▼ |
| taxonomy − K-means | Overall | -0.9% [-1.1%, -0.6%] ▼ | -1.0% [-1.2%, -0.9%] ▼ | -0.1% [-0.5%, +0.2%] · | -0.9% [-1.2%, -0.7%] ▼ | -0.2% [-0.5%, +0.1%] · | -1.2% [-1.6%, -0.9%] ▼ |

- Recall@20; "within" ranks among the group's items, the other groups over the whole catalogue.
- Secondary analyses, threshold 99.5%; ▲ / ▼ / · as in table T6.

## T9. Taxonomy sensitivity (additive arm, threshold 99.5%)

| Dataset | Variant | Model | Leaf groups | Coverage | Sign kept, criterion rows | Sign kept, all rows | Robust | Readings of the rows whose sign changed |
|---|---|---|---|---|---|---|---|---|
| Amazon-Book | releases_2018_2023 | LightGCN | 377 → 258 | 97.7% → 78.1% | 4/4 | 10/12 | 1 | sign changed, also by the placebo: coverage effect (1); sign changed, unresolved (1) |
| Amazon-Book | releases_2018_2023 | SimGCL | 377 → 258 | 97.7% → 78.1% | 4/4 | 12/12 | 1 | – |
| Video Games | release_2018 | LightGCN | 242 → 210 | 99.6% → 99.0% | 4/4 | 11/12 | 1 | sign changed, unresolved (1) |
| Video Games | release_2018 | SimGCL | 242 → 210 | 99.6% → 99.0% | 4/4 | 12/12 | 1 | – |
| Arts-Crafts-Sewing | release_2018 | LightGCN | 429 → 318 | 97.5% → 95.3% | 4/4 | 10/12 | 1 | sign changed, also by the placebo: coverage effect (1); sign changed, unresolved (1) |
| Arts-Crafts-Sewing | release_2018 | SimGCL | 429 → 318 | 97.5% → 95.3% | 4/4 | 11/12 | 1 | sign changed, not by the placebo: labels of the lost items (1) |

- Rows: {taxonomy − shuffled, taxonomy − K-means} × {leaf, level 2} × {LT (within), NC (within), overall}; the criterion rows are the leaf level and the two groups of the primary family (protocol section 11).
- "Leaf groups": number of leaf groups under the main taxonomy → under the variant.

## T10-long_tail. The 2×2 design, direction × norm (leaf level, taxonomy labels), LT (within)

| Dataset | Model | Base | + D11 | + TaxPrior direction | + D11 + TaxPrior direction | Direction − base | D11 − base | Direction, given D11 | D11, given direction | Difference of differences |
|---|---|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | 0.1133 | 0.1209 | 0.1146 | 0.1230 | +1.2% [+0.7%, +1.6%] ▲ | +6.7% [+6.0%, +7.5%] ▲ | +1.8% [+1.2%, +2.3%] ▲ | +7.4% [+6.6%, +8.2%] ▲ | +0.00083 |
| Amazon-Book | SimGCL | 0.1262 | 0.1481 | 0.1265 | 0.1496 | +0.3% [+0.1%, +0.4%] ▲ | +17.4% [+16.2%, +18.6%] ▲ | +1.0% [+0.7%, +1.3%] ▲ | +18.2% [+17.0%, +19.4%] ▲ | +0.00113 |
| Video Games | LightGCN | 0.1035 | 0.1044 | 0.1094 | 0.1106 | +5.7% [+4.0%, +7.3%] ▲ | +0.8% [+0.3%, +1.4%] ▲ | +5.9% [+4.4%, +7.5%] ▲ | +1.1% [+0.2%, +2.0%] ▲ | +0.00033 |
| Video Games | SimGCL | 0.1135 | 0.1250 | 0.1172 | 0.1312 | +3.2% [+2.1%, +4.3%] ▲ | +10.1% [+8.1%, +12.1%] ▲ | +5.0% [+3.5%, +6.4%] ▲ | +12.0% [+9.9%, +14.1%] ▲ | +0.00262 |
| Arts-Crafts-Sewing | LightGCN | 0.0709 | 0.0713 | 0.0752 | 0.0760 | +6.1% [+4.1%, +8.0%] ▲ | +0.5% [+0.1%, +0.9%] ▲ | +6.6% [+4.7%, +8.5%] ▲ | +1.0% [+0.6%, +1.4%] ▲ | +0.00041 |
| Arts-Crafts-Sewing | SimGCL | 0.0866 | 0.0930 | 0.0895 | 0.0986 | +3.3% [+2.1%, +4.5%] ▲ | +7.3% [+5.5%, +9.2%] ▲ | +6.1% [+4.7%, +7.5%] ▲ | +10.2% [+8.3%, +12.2%] ▲ | +0.00277 |

- The 2×2 design of protocol section 11, a secondary analysis declared in advance: factor 1 is the TaxPrior direction change with the taxonomy labels, factor 2 is D11 (a change of the vector norm only). Every w is chosen on validation (protocol section 8); in the combined cell D11 keeps the w of the D11 arm. Threshold 99.5%.
- Cells: Recall@20, means over the 5 seeds. Contrasts: paired per-user relative difference [95% bootstrap interval]; ▲ / ▼ / · as in table T6. "Direction, given D11" = (D11 + direction) − D11, which is level (c); "D11, given direction" = (D11 + direction) − direction.
- Difference of differences: [(D11 + direction) − D11] − [direction − base], in Recall@20; it is positive when the direction change adds more on top of D11 than on the base model. Descriptive only: no interval and no test (not declared in advance).

## T10-near_cold. The 2×2 design, direction × norm (leaf level, taxonomy labels), NC (within)

| Dataset | Model | Base | + D11 | + TaxPrior direction | + D11 + TaxPrior direction | Direction − base | D11 − base | Direction, given D11 | D11, given direction | Difference of differences |
|---|---|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | 0.4069 | 0.4109 | 0.4195 | 0.4262 | +3.1% [+2.6%, +3.6%] ▲ | +1.0% [+0.4%, +1.5%] ▲ | +3.7% [+3.1%, +4.4%] ▲ | +1.6% [+1.0%, +2.2%] ▲ | +0.00266 |
| Amazon-Book | SimGCL | 0.3823 | 0.4218 | 0.3871 | 0.4318 | +1.2% [+1.0%, +1.5%] ▲ | +10.3% [+9.1%, +11.5%] ▲ | +2.4% [+1.9%, +2.8%] ▲ | +11.5% [+10.3%, +12.7%] ▲ | +0.00517 |
| Video Games | LightGCN | 0.1089 | 0.1103 | 0.1204 | 0.1225 | +10.6% [+7.9%, +13.2%] ▲ | +1.4% [+0.7%, +2.1%] ▲ | +11.0% [+8.7%, +13.4%] ▲ | +1.8% [+0.5%, +3.1%] ▲ | +0.00066 |
| Video Games | SimGCL | 0.1244 | 0.1448 | 0.1307 | 0.1571 | +5.1% [+3.4%, +6.8%] ▲ | +16.4% [+13.6%, +19.3%] ▲ | +8.5% [+6.3%, +10.6%] ▲ | +20.2% [+17.2%, +23.2%] ▲ | +0.00597 |
| Arts-Crafts-Sewing | LightGCN | 0.0722 | 0.0732 | 0.0810 | 0.0821 | +12.1% [+9.3%, +14.8%] ▲ | +1.3% [+0.8%, +1.9%] ▲ | +12.2% [+9.5%, +14.9%] ▲ | +1.4% [+0.9%, +2.0%] ▲ | +0.00022 |
| Arts-Crafts-Sewing | SimGCL | 0.0884 | 0.1000 | 0.0940 | 0.1095 | +6.4% [+4.6%, +8.2%] ▲ | +13.1% [+10.7%, +15.5%] ▲ | +9.6% [+7.6%, +11.5%] ▲ | +16.5% [+13.9%, +19.0%] ▲ | +0.00391 |

- The 2×2 design of protocol section 11, a secondary analysis declared in advance: factor 1 is the TaxPrior direction change with the taxonomy labels, factor 2 is D11 (a change of the vector norm only). Every w is chosen on validation (protocol section 8); in the combined cell D11 keeps the w of the D11 arm. Threshold 99.5%.
- Cells: Recall@20, means over the 5 seeds. Contrasts: paired per-user relative difference [95% bootstrap interval]; ▲ / ▼ / · as in table T6. "Direction, given D11" = (D11 + direction) − D11, which is level (c); "D11, given direction" = (D11 + direction) − direction.
- Difference of differences: [(D11 + direction) − D11] − [direction − base], in Recall@20; it is positive when the direction change adds more on top of D11 than on the base model. Descriptive only: no interval and no test (not declared in advance).

## A1. Appendix: the root source (one group with every valid item), threshold 99.5%

| Dataset | Model | Arm | Recall@20 LT (within) | Recall@20 NC (within) | Recall@20 overall | Recall@20 LT | Recall@20 NC | Selected w: median [range] |
|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN + TaxPrior | TaxPrior, additive | 0.1132 | 0.4070 | 0.0935 | 0.00408 | 0.00062 | 0 [0–0.025] |
| Amazon-Book | LightGCN + TaxPrior | TaxPrior, direction | 0.1133 | 0.4065 | 0.0935 | 0.00405 | 0.00063 | 0.05 [0–0.075] |
| Amazon-Book | LightGCN + TaxPrior | D11 + TaxPrior, direction | 0.1208 | 0.4109 | 0.0945 | 0.02162 | 0.01137 | 0 [0–0.025] |
| Amazon-Book | SimGCL + TaxPrior | TaxPrior, additive | 0.1261 | 0.3821 | 0.1113 | 0.00918 | 0.00243 | 0.025 [0–0.05] |
| Amazon-Book | SimGCL + TaxPrior | TaxPrior, direction | 0.1265 | 0.3814 | 0.1113 | 0.00899 | 0.00244 | 0.1 [0.1–0.15] |
| Amazon-Book | SimGCL + TaxPrior | D11 + TaxPrior, direction | 0.1481 | 0.4226 | 0.1134 | 0.04628 | 0.03241 | 0.15 [0.075–0.2] |
| Video Games | LightGCN + TaxPrior | TaxPrior, additive | 0.1035 | 0.1088 | 0.1640 | 0.01451 | 0.00551 | 0.025 [0–0.05] |
| Video Games | LightGCN + TaxPrior | TaxPrior, direction | 0.1032 | 0.1099 | 0.1639 | 0.01214 | 0.00477 | 0.15 [0.05–0.25] |
| Video Games | LightGCN + TaxPrior | D11 + TaxPrior, direction | 0.1044 | 0.1113 | 0.1639 | 0.01623 | 0.00668 | 0.05 [0–0.15] |
| Video Games | SimGCL + TaxPrior | TaxPrior, additive | 0.1135 | 0.1243 | 0.1785 | 0.00848 | 0.00335 | 0.025 [0–0.075] |
| Video Games | SimGCL + TaxPrior | TaxPrior, direction | 0.1138 | 0.1237 | 0.1784 | 0.00799 | 0.00323 | 0.1 [0–0.3] |
| Video Games | SimGCL + TaxPrior | D11 + TaxPrior, direction | 0.1251 | 0.1458 | 0.1851 | 0.03331 | 0.02087 | 0.025 [0–0.25] |
| Arts-Crafts-Sewing | LightGCN + TaxPrior | TaxPrior, additive | 0.0708 | 0.0720 | 0.1671 | 0.01888 | 0.01052 | 0.025 [0–0.1] |
| Arts-Crafts-Sewing | LightGCN + TaxPrior | TaxPrior, direction | 0.0718 | 0.0733 | 0.1670 | 0.01722 | 0.00977 | 0.15 [0.15–0.2] |
| Arts-Crafts-Sewing | LightGCN + TaxPrior | D11 + TaxPrior, direction | 0.0719 | 0.0740 | 0.1668 | 0.01867 | 0.01082 | 0.15 [0.15–0.2] |
| Arts-Crafts-Sewing | SimGCL + TaxPrior | TaxPrior, additive | 0.0864 | 0.0881 | 0.1806 | 0.01153 | 0.00459 | 0 [0–0.15] |
| Arts-Crafts-Sewing | SimGCL + TaxPrior | TaxPrior, direction | 0.0864 | 0.0887 | 0.1806 | 0.01128 | 0.00444 | 0 [0–0.25] |
| Arts-Crafts-Sewing | SimGCL + TaxPrior | D11 + TaxPrior, direction | 0.0929 | 0.1000 | 0.1857 | 0.04580 | 0.03262 | 0.025 [0–0.075] |

- The root is the smoothing control (protocol section 6).

## A2. Appendix: selection threshold (TaxPrior additive arm, leaf level), Recall@20 LT (within)

| Dataset | Model | Threshold | Taxonomy | Shuffled taxonomy | K-means |
|---|---|---|---|---|---|
| Amazon-Book | LightGCN | 99.5% | 0.1142 | 0.1133 | 0.1176 |
| Amazon-Book | LightGCN | 98% | 0.1142 | 0.1133 | 0.1176 |
| Amazon-Book | LightGCN | 95% | 0.1142 | 0.1133 | 0.1176 |
| Amazon-Book | SimGCL | 99.5% | 0.1276 | 0.1261 | 0.1297 |
| Amazon-Book | SimGCL | 98% | 0.1276 | 0.1261 | 0.1297 |
| Amazon-Book | SimGCL | 95% | 0.1276 | 0.1261 | 0.1297 |
| Video Games | LightGCN | 99.5% | 0.1099 | 0.1034 | 0.1085 |
| Video Games | LightGCN | 98% | 0.1102 | 0.1034 | 0.1085 |
| Video Games | LightGCN | 95% | 0.1102 | 0.1034 | 0.1085 |
| Video Games | SimGCL | 99.5% | 0.1205 | 0.1135 | 0.1172 |
| Video Games | SimGCL | 98% | 0.1205 | 0.1135 | 0.1172 |
| Video Games | SimGCL | 95% | 0.1205 | 0.1135 | 0.1172 |
| Arts-Crafts-Sewing | LightGCN | 99.5% | 0.0742 | 0.0707 | 0.0739 |
| Arts-Crafts-Sewing | LightGCN | 98% | 0.0755 | 0.0707 | 0.0738 |
| Arts-Crafts-Sewing | LightGCN | 95% | 0.0762 | 0.0707 | 0.0738 |
| Arts-Crafts-Sewing | SimGCL | 99.5% | 0.0923 | 0.0866 | 0.0903 |
| Arts-Crafts-Sewing | SimGCL | 98% | 0.0923 | 0.0866 | 0.0903 |
| Arts-Crafts-Sewing | SimGCL | 95% | 0.0923 | 0.0866 | 0.0903 |

- The threshold is the minimum overall Recall@20 on validation, relative to the base model, for a w to be a candidate (protocol section 8); 99.5% is the main threshold.

## A3. Appendix: K-means n_init sensitivity (TaxPrior additive arm, threshold 99.5%)

| Dataset | Model | Level | LT (within): K-means n_init 1 | n_init 2 | n_init 3 (main) | Taxonomy | NC (within): K-means n_init 1 | n_init 2 | n_init 3 (main) | Taxonomy |
|---|---|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | leaf | 0.1175 | 0.1177 | 0.1176 | 0.1142 | 0.4367 | 0.4379 | 0.4386 | 0.4153 |
| Amazon-Book | LightGCN | level 2 | 0.1139 | 0.1139 | 0.1139 | 0.1133 | 0.4159 | 0.4163 | 0.4174 | 0.4106 |
| Amazon-Book | LightGCN | leaf + parent | 0.1174 | 0.1174 | 0.1176 | 0.1139 | 0.4392 | 0.4382 | 0.4374 | 0.4132 |
| Amazon-Book | SimGCL | leaf | 0.1298 | 0.1297 | 0.1297 | 0.1276 | 0.4030 | 0.4033 | 0.4038 | 0.3947 |
| Amazon-Book | SimGCL | level 2 | 0.1282 | 0.1281 | 0.1282 | 0.1269 | 0.4060 | 0.4056 | 0.4067 | 0.3912 |
| Amazon-Book | SimGCL | leaf + parent | 0.1305 | 0.1306 | 0.1306 | 0.1277 | 0.4191 | 0.4218 | 0.4204 | 0.3967 |
| Video Games | LightGCN | leaf | 0.1086 | 0.1083 | 0.1085 | 0.1099 | 0.1184 | 0.1187 | 0.1189 | 0.1205 |
| Video Games | LightGCN | level 2 | 0.1038 | 0.1040 | 0.1040 | 0.1043 | 0.1097 | 0.1097 | 0.1096 | 0.1104 |
| Video Games | LightGCN | leaf + parent | 0.1079 | 0.1078 | 0.1079 | 0.1068 | 0.1159 | 0.1166 | 0.1166 | 0.1147 |
| Video Games | SimGCL | leaf | 0.1172 | 0.1172 | 0.1172 | 0.1205 | 0.1314 | 0.1313 | 0.1313 | 0.1372 |
| Video Games | SimGCL | level 2 | 0.1137 | 0.1136 | 0.1137 | 0.1163 | 0.1246 | 0.1244 | 0.1244 | 0.1302 |
| Video Games | SimGCL | leaf + parent | 0.1161 | 0.1161 | 0.1166 | 0.1197 | 0.1285 | 0.1287 | 0.1291 | 0.1365 |
| Arts-Crafts-Sewing | LightGCN | leaf | 0.0738 | 0.0739 | 0.0739 | 0.0742 | 0.0773 | 0.0775 | 0.0774 | 0.0790 |
| Arts-Crafts-Sewing | LightGCN | level 2 | 0.0711 | 0.0710 | 0.0710 | 0.0714 | 0.0727 | 0.0724 | 0.0724 | 0.0728 |
| Arts-Crafts-Sewing | LightGCN | leaf + parent | 0.0730 | 0.0731 | 0.0729 | 0.0731 | 0.0761 | 0.0763 | 0.0761 | 0.0778 |
| Arts-Crafts-Sewing | SimGCL | leaf | 0.0902 | 0.0902 | 0.0903 | 0.0923 | 0.0944 | 0.0946 | 0.0947 | 0.1018 |
| Arts-Crafts-Sewing | SimGCL | level 2 | 0.0872 | 0.0870 | 0.0870 | 0.0877 | 0.0891 | 0.0892 | 0.0892 | 0.0911 |
| Arts-Crafts-Sewing | SimGCL | leaf + parent | 0.0898 | 0.0895 | 0.0894 | 0.0913 | 0.0934 | 0.0936 | 0.0935 | 0.0999 |

- Recall@20; means over the 5 seeds and the 3 K-means seeds. The main control uses n_init = 3; n_init is not chosen by results (protocol section 6). A source with the same labels as another reuses its result.
- Largest difference between the three n_init values of a row: 0.0005 on LT, 0.0027 on NC (within the group). The sign of taxonomy − K-means is the same for every n_init in every row.

## A4. Appendix: NDCG@20 of the main configurations (leaf level, threshold 99.5%)

| Dataset | Model | Configuration | NDCG@20 LT (within) | NDCG@20 NC (within) | NDCG@20 overall | NDCG@20 Wm | NDCG@20 LT | NDCG@20 NC |
|---|---|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | Base model | 0.0608 | 0.2124 | 0.0807 | 0.0867 | 0.00168 | 0.00017 |
| Amazon-Book | LightGCN | + TaxPrior (taxonomy) | 0.0611 | 0.2158 | 0.0807 | 0.0867 | 0.00168 | 0.00016 |
| Amazon-Book | LightGCN | + TaxPrior (shuffled taxonomy) | 0.0607 | 0.2124 | 0.0806 | 0.0866 | 0.00167 | 0.00017 |
| Amazon-Book | LightGCN | + TaxPrior (K-means) | 0.0625 | 0.2272 | 0.0813 | 0.0872 | 0.00227 | 0.00028 |
| Amazon-Book | LightGCN | + D11 | 0.0660 | 0.2168 | 0.0818 | 0.0850 | 0.01000 | 0.00387 |
| Amazon-Book | LightGCN | + D11 + TaxPrior, direction (taxonomy) | 0.0670 | 0.2231 | 0.0817 | 0.0842 | 0.01230 | 0.00480 |
| Amazon-Book | LightGCN | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0660 | 0.2168 | 0.0818 | 0.0850 | 0.01002 | 0.00386 |
| Amazon-Book | LightGCN | + D11 + TaxPrior, direction (K-means) | 0.0674 | 0.2276 | 0.0815 | 0.0830 | 0.01509 | 0.00522 |
| Amazon-Book | SimGCL | Base model | 0.0698 | 0.2110 | 0.0980 | 0.1043 | 0.00393 | 0.00074 |
| Amazon-Book | SimGCL | + TaxPrior (taxonomy) | 0.0703 | 0.2170 | 0.0981 | 0.1044 | 0.00403 | 0.00077 |
| Amazon-Book | SimGCL | + TaxPrior (shuffled taxonomy) | 0.0697 | 0.2108 | 0.0980 | 0.1043 | 0.00393 | 0.00074 |
| Amazon-Book | SimGCL | + TaxPrior (K-means) | 0.0710 | 0.2198 | 0.0991 | 0.1053 | 0.00455 | 0.00095 |
| Amazon-Book | SimGCL | + D11 | 0.0837 | 0.2373 | 0.1015 | 0.1018 | 0.02472 | 0.01276 |
| Amazon-Book | SimGCL | + D11 + TaxPrior, direction (taxonomy) | 0.0844 | 0.2421 | 0.1015 | 0.1014 | 0.02583 | 0.01339 |
| Amazon-Book | SimGCL | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0836 | 0.2369 | 0.1016 | 0.1020 | 0.02424 | 0.01251 |
| Amazon-Book | SimGCL | + D11 + TaxPrior, direction (K-means) | 0.0838 | 0.2386 | 0.1014 | 0.1014 | 0.02557 | 0.01312 |
| Video Games | LightGCN | Base model | 0.0472 | 0.0481 | 0.0799 | 0.0949 | 0.00519 | 0.00188 |
| Video Games | LightGCN | + TaxPrior (taxonomy) | 0.0496 | 0.0527 | 0.0801 | 0.0951 | 0.00535 | 0.00214 |
| Video Games | LightGCN | + TaxPrior (shuffled taxonomy) | 0.0471 | 0.0479 | 0.0799 | 0.0949 | 0.00517 | 0.00188 |
| Video Games | LightGCN | + TaxPrior (K-means) | 0.0490 | 0.0515 | 0.0804 | 0.0952 | 0.00669 | 0.00248 |
| Video Games | LightGCN | + D11 | 0.0475 | 0.0489 | 0.0801 | 0.0949 | 0.00616 | 0.00245 |
| Video Games | LightGCN | + D11 + TaxPrior, direction (taxonomy) | 0.0498 | 0.0531 | 0.0800 | 0.0946 | 0.00697 | 0.00261 |
| Video Games | LightGCN | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0474 | 0.0489 | 0.0801 | 0.0949 | 0.00607 | 0.00241 |
| Video Games | LightGCN | + D11 + TaxPrior, direction (K-means) | 0.0485 | 0.0500 | 0.0800 | 0.0946 | 0.00730 | 0.00257 |
| Video Games | SimGCL | Base model | 0.0523 | 0.0553 | 0.0889 | 0.1063 | 0.00274 | 0.00098 |
| Video Games | SimGCL | + TaxPrior (taxonomy) | 0.0549 | 0.0605 | 0.0898 | 0.1073 | 0.00311 | 0.00139 |
| Video Games | SimGCL | + TaxPrior (shuffled taxonomy) | 0.0522 | 0.0553 | 0.0889 | 0.1063 | 0.00275 | 0.00098 |
| Video Games | SimGCL | + TaxPrior (K-means) | 0.0534 | 0.0576 | 0.0908 | 0.1083 | 0.00375 | 0.00152 |
| Video Games | SimGCL | + D11 | 0.0588 | 0.0667 | 0.0943 | 0.1106 | 0.01242 | 0.00759 |
| Video Games | SimGCL | + D11 + TaxPrior, direction (taxonomy) | 0.0609 | 0.0713 | 0.0941 | 0.1098 | 0.01422 | 0.00820 |
| Video Games | SimGCL | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0587 | 0.0667 | 0.0943 | 0.1106 | 0.01241 | 0.00758 |
| Video Games | SimGCL | + D11 + TaxPrior, direction (K-means) | 0.0592 | 0.0672 | 0.0942 | 0.1101 | 0.01372 | 0.00804 |
| Arts-Crafts-Sewing | LightGCN | Base model | 0.0348 | 0.0353 | 0.0981 | 0.1323 | 0.00763 | 0.00396 |
| Arts-Crafts-Sewing | LightGCN | + TaxPrior (taxonomy) | 0.0362 | 0.0380 | 0.0978 | 0.1315 | 0.00823 | 0.00430 |
| Arts-Crafts-Sewing | LightGCN | + TaxPrior (shuffled taxonomy) | 0.0347 | 0.0354 | 0.0981 | 0.1322 | 0.00764 | 0.00397 |
| Arts-Crafts-Sewing | LightGCN | + TaxPrior (K-means) | 0.0356 | 0.0370 | 0.0981 | 0.1315 | 0.00916 | 0.00491 |
| Arts-Crafts-Sewing | LightGCN | + D11 | 0.0350 | 0.0357 | 0.0980 | 0.1319 | 0.00820 | 0.00442 |
| Arts-Crafts-Sewing | LightGCN | + D11 + TaxPrior, direction (taxonomy) | 0.0371 | 0.0389 | 0.0981 | 0.1313 | 0.00955 | 0.00463 |
| Arts-Crafts-Sewing | LightGCN | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0350 | 0.0358 | 0.0980 | 0.1319 | 0.00813 | 0.00439 |
| Arts-Crafts-Sewing | LightGCN | + D11 + TaxPrior, direction (K-means) | 0.0352 | 0.0359 | 0.0980 | 0.1315 | 0.00900 | 0.00463 |
| Arts-Crafts-Sewing | SimGCL | Base model | 0.0436 | 0.0446 | 0.1111 | 0.1523 | 0.00409 | 0.00146 |
| Arts-Crafts-Sewing | SimGCL | + TaxPrior (taxonomy) | 0.0450 | 0.0489 | 0.1120 | 0.1526 | 0.00615 | 0.00268 |
| Arts-Crafts-Sewing | SimGCL | + TaxPrior (shuffled taxonomy) | 0.0436 | 0.0447 | 0.1111 | 0.1523 | 0.00409 | 0.00146 |
| Arts-Crafts-Sewing | SimGCL | + TaxPrior (K-means) | 0.0445 | 0.0465 | 0.1140 | 0.1555 | 0.00609 | 0.00271 |
| Arts-Crafts-Sewing | SimGCL | + D11 | 0.0477 | 0.0510 | 0.1179 | 0.1539 | 0.02009 | 0.01411 |
| Arts-Crafts-Sewing | SimGCL | + D11 + TaxPrior, direction (taxonomy) | 0.0498 | 0.0544 | 0.1171 | 0.1514 | 0.02329 | 0.01592 |
| Arts-Crafts-Sewing | SimGCL | + D11 + TaxPrior, direction (shuffled taxonomy) | 0.0476 | 0.0509 | 0.1179 | 0.1539 | 0.02001 | 0.01406 |
| Arts-Crafts-Sewing | SimGCL | + D11 + TaxPrior, direction (K-means) | 0.0479 | 0.0512 | 0.1173 | 0.1521 | 0.02210 | 0.01503 |

- Means over the 5 seeds and the replicates. NDCG uses the IDCG of the group's own number of targets (protocol section 9).
- In the additive arm at the leaf level, NDCG@20 orders the taxonomy against the shuffled taxonomy and against K-means in the same way as Recall@20, on LT and NC within the group, in every dataset and model.
- Recall@10, Recall@20, NDCG@10 and NDCG@20 of every configuration, every group and every threshold are in results/<dataset>/statistics_descriptive.csv (means) and test_metrics.csv (per seed).

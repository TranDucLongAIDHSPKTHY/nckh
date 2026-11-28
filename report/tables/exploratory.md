# Exploratory analyses after the test opening

These analyses were made on 28/11/2026, after the test splits were opened, to describe why the taxonomy − K-means
contrast differs between Amazon-Book and the two replication datasets. They are not part of the protocol and test no
hypothesis; they use only data built from the train split (no validation or test interaction) and score nothing. Built
by `python scripts/exploratory_after_test.py`.

## E1. Dataset properties built from the train split

| Dataset | Train interactions | Mean train interactions per item | Median | LT share of items | Share of train interactions on LT items | Items / leaves = items per leaf | Median leaf size (items) | Median size of the leaf of an LT item | Mean Wm share of the leaf of an LT item |
|---|---|---|---|---|---|---|---|---|---|
| Amazon-Book | 2,129,799 | 23.3 | 14 | 33% | 11.5% | 89,514 / 377 = 237 | 41 | 1,497 | 65% |
| Video Games | 319,634 | 18.9 | 9 | 57% | 17.1% | 16,803 / 242 = 69 | 21 | 302 | 39% |
| Arts-Crafts-Sewing | 277,124 | 13.2 | 7 | 68% | 28.4% | 20,517 / 429 = 48 | 25 | 88 | 30% |

- Leaf sizes count the items that build the prototypes (valid label, ≥ 1 train interaction).
- "Wm share of the leaf of an LT item": the fraction of the items of that leaf with more than 10 train interactions, i.e. how much of the prototype of an LT item comes from well-trained items.

## E2. Agreement between the taxonomy leaves and the K-means clusters (leaf level, main K-means)

| Dataset | Model | Fits | NMI | ARI | NMI on LT items | NMI on Wm items |
|---|---|---|---|---|---|---|
| Amazon-Book | LightGCN | 15 | 0.368 ± 0.000 | 0.027 ± 0.000 | 0.396 ± 0.001 | 0.383 ± 0.001 |
| Amazon-Book | SimGCL | 15 | 0.362 ± 0.001 | 0.029 ± 0.000 | 0.380 ± 0.001 | 0.381 ± 0.001 |
| Video Games | LightGCN | 15 | 0.507 ± 0.002 | 0.073 ± 0.002 | 0.475 ± 0.003 | 0.609 ± 0.002 |
| Video Games | SimGCL | 15 | 0.498 ± 0.002 | 0.090 ± 0.002 | 0.453 ± 0.003 | 0.603 ± 0.002 |
| Arts-Crafts-Sewing | LightGCN | 15 | 0.466 ± 0.001 | 0.052 ± 0.002 | 0.467 ± 0.002 | 0.594 ± 0.001 |
| Arts-Crafts-Sewing | SimGCL | 15 | 0.448 ± 0.001 | 0.062 ± 0.002 | 0.435 ± 0.002 | 0.594 ± 0.002 |

- Mean ± standard deviation over 5 checkpoints × 3 K-means seeds (n_init = 3, k = number of leaves), on the valid items that K-means labels.

## E3. Share of the 10 nearest items (cosine, frozen vectors) that have the same leaf

| Dataset | Model | LT items | Wm items |
|---|---|---|---|
| Amazon-Book | LightGCN | 0.248 ± 0.001 (chance 0.031) | 0.301 ± 0.001 (chance 0.036) |
| Amazon-Book | SimGCL | 0.257 ± 0.001 (chance 0.031) | 0.309 ± 0.001 (chance 0.036) |
| Video Games | LightGCN | 0.345 ± 0.003 (chance 0.035) | 0.477 ± 0.003 (chance 0.030) |
| Video Games | SimGCL | 0.356 ± 0.002 (chance 0.035) | 0.475 ± 0.002 (chance 0.030) |
| Arts-Crafts-Sewing | LightGCN | 0.147 ± 0.001 (chance 0.008) | 0.181 ± 0.001 (chance 0.007) |
| Arts-Crafts-Sewing | SimGCL | 0.159 ± 0.001 (chance 0.008) | 0.200 ± 0.001 (chance 0.007) |

- Mean ± standard deviation over the 5 checkpoints; 5000 query items per group drawn once with a fixed generator; the neighbours are the items that build the prototypes.
- Chance: the expected share if the neighbours were drawn at random from those items. A high share means the behaviour vectors already place items of the same leaf together.

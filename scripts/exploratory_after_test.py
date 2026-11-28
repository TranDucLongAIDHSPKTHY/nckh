"""Exploratory analyses made after the test splits were opened (28/11/2026); they are not part of the protocol.

They describe why the datasets may differ in the taxonomy − K-means contrast. They use only what is built from the train
split: the train degree of every item, the taxonomy labels, the frozen item vectors of the base checkpoints and the
K-means labels of the controls step. No validation or test interaction is read and nothing is scored.

Inputs (local, not committed): data/processed/<dataset>/item_train_degree.npy and taxonomy/, and
log/<model>/<dataset>/main/seed<seed>/vectors.npz and controls/. Writes report/tables/exploratory.md and E*.csv.

Run from the repository root:  python scripts/exploratory_after_test.py
"""
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "tables"
EXPERIMENT = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
DATASETS, MODELS, SEEDS = EXPERIMENT["datasets"], EXPERIMENT["models"], EXPERIMENT["seeds"]
NAMES = {"amazon-book": "Amazon-Book", "video-games": "Video Games", "arts-crafts-and-sewing": "Arts-Crafts-Sewing"}
KMEANS_SEEDS = (0, 1, 2)
NEIGHBOURS = 10
QUERIES = 5000          # items drawn per group for the neighbour analysis (fixed generator, seed 0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mean_sd(values):
    return "{:.3f} ± {:.3f}".format(statistics.mean(values), statistics.stdev(values)) if len(values) > 1 else \
        "{:.3f}".format(values[0])


def dataset_arrays(dataset):
    folder = ROOT / "data" / "processed" / dataset
    degree = np.load(folder / "item_train_degree.npy")
    leaf = np.load(folder / "taxonomy" / "item_leaf.npy")
    valid = np.load(folder / "taxonomy" / "valid.npy")
    return degree, leaf, valid


def write(name, title, header, rows, notes):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    lines = ["## {}. {}".format(name, title), "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    lines += [""] + ["- " + n for n in notes]
    return "\n".join(lines)


def properties():
    rows = []
    for ds in DATASETS:
        degree, leaf, valid = dataset_arrays(ds)
        trained = degree > 0
        lt = (degree >= 1) & (degree <= 10)
        wm = degree > 10
        pool = valid & trained                               # the items that build the prototypes (protocol section 6)
        sizes = np.bincount(leaf[pool], minlength=leaf.max() + 1)
        wm_in_leaf = np.bincount(leaf[pool & wm], minlength=leaf.max() + 1)
        lt_valid = lt & valid
        leaf_of_lt = leaf[lt_valid]
        share_wm = wm_in_leaf[leaf_of_lt] / np.maximum(sizes[leaf_of_lt], 1)
        rows.append([NAMES[ds], "{:,}".format(int(degree.sum())), "{:.1f}".format(degree[trained].mean()),
                     "{:.0f}".format(np.median(degree[trained])), "{:.0f}%".format(100 * lt.mean()),
                     "{:.1f}%".format(100 * degree[lt].sum() / degree.sum()),
                     "{:,} / {:,} = {:.0f}".format(int(pool.sum()), int((sizes > 0).sum()),
                                                   pool.sum() / (sizes > 0).sum()),
                     "{:.0f}".format(np.median(sizes[sizes > 0])), "{:,.0f}".format(np.median(sizes[leaf_of_lt])),
                     "{:.0f}%".format(100 * share_wm.mean())])
    return write("E1", "Dataset properties built from the train split",
                 ["Dataset", "Train interactions", "Mean train interactions per item", "Median", "LT share of items",
                  "Share of train interactions on LT items", "Items / leaves = items per leaf",
                  "Median leaf size (items)",
                  "Median size of the leaf of an LT item", "Mean Wm share of the leaf of an LT item"], rows,
                 ["Leaf sizes count the items that build the prototypes (valid label, ≥ 1 train interaction).",
                  "\"Wm share of the leaf of an LT item\": the fraction of the items of that leaf with more than 10 "
                  "train interactions, i.e. how much of the prototype of an LT item comes from well-trained items."])


def agreement():
    rows = []
    for ds in DATASETS:
        degree, leaf, valid = dataset_arrays(ds)
        lt = (degree >= 1) & (degree <= 10)
        for model in MODELS:
            scores = {"nmi": [], "ari": [], "nmi_lt": [], "nmi_wm": []}
            for seed in SEEDS:
                for k_seed in KMEANS_SEEDS:
                    path = ROOT / "log" / model / ds / "main" / "seed{}".format(seed) / "controls" / \
                        "kmeans_leaf_n3_s{}.npy".format(k_seed)
                    kmeans = np.load(path)
                    mask = valid & (kmeans >= 0) & (leaf >= 0)
                    scores["nmi"].append(normalized_mutual_info_score(leaf[mask], kmeans[mask]))
                    scores["ari"].append(adjusted_rand_score(leaf[mask], kmeans[mask]))
                    scores["nmi_lt"].append(normalized_mutual_info_score(leaf[mask & lt], kmeans[mask & lt]))
                    scores["nmi_wm"].append(normalized_mutual_info_score(leaf[mask & (degree > 10)],
                                                                         kmeans[mask & (degree > 10)]))
            rows.append([NAMES[ds], model, len(scores["nmi"])] + [mean_sd(scores[k]) for k in
                                                                  ("nmi", "ari", "nmi_lt", "nmi_wm")])
    return write("E2", "Agreement between the taxonomy leaves and the K-means clusters (leaf level, main K-means)",
                 ["Dataset", "Model", "Fits", "NMI", "ARI", "NMI on LT items", "NMI on Wm items"], rows,
                 ["Mean ± standard deviation over 5 checkpoints × 3 K-means seeds (n_init = 3, k = number of leaves), "
                  "on the valid items that K-means labels."])


def neighbour_purity():
    rows = []
    for ds in DATASETS:
        degree, leaf, valid = dataset_arrays(ds)
        pool = np.flatnonzero(valid & (degree > 0) & (leaf >= 0))
        pool_leaf = torch.as_tensor(leaf[pool], device=DEVICE)
        counts = np.bincount(leaf[pool], minlength=leaf.max() + 1)
        for model in MODELS:
            purity = {"LT": [], "Wm": []}
            chance = {}
            for seed in SEEDS:
                vectors = np.load(ROOT / "log" / model / ds / "main" / "seed{}".format(seed) / "vectors.npz")["items"]
                bank = torch.nn.functional.normalize(torch.as_tensor(vectors[pool], device=DEVICE, dtype=torch.float32),
                                                     dim=1)
                for group, members in (("LT", (degree[pool] >= 1) & (degree[pool] <= 10)), ("Wm", degree[pool] > 10)):
                    positions = np.flatnonzero(members)
                    rng = np.random.default_rng(0)
                    positions = np.sort(rng.choice(positions, size=min(QUERIES, len(positions)), replace=False))
                    hits = []
                    for start in range(0, len(positions), 1000):
                        chunk = torch.as_tensor(positions[start:start + 1000], device=DEVICE)
                        similarity = bank[chunk] @ bank.T
                        similarity[torch.arange(len(chunk), device=DEVICE), chunk] = -2.0      # exclude the item itself
                        top = similarity.topk(NEIGHBOURS, dim=1).indices
                        hits.append((pool_leaf[top] == pool_leaf[chunk].unsqueeze(1)).float().mean(dim=1).cpu())
                    purity[group].append(float(torch.cat(hits).mean()))
                    own = counts[leaf[pool[positions]]]
                    chance[group] = float(np.mean((own - 1) / (len(pool) - 1)))
            rows.append([NAMES[ds], model] + ["{} (chance {:.3f})".format(mean_sd(purity[g]), chance[g])
                                              for g in ("LT", "Wm")])
    title = "Share of the {} nearest items (cosine, frozen vectors) that have the same leaf".format(NEIGHBOURS)
    return write("E3", title,
                 ["Dataset", "Model", "LT items", "Wm items"], rows,
                 ["Mean ± standard deviation over the 5 checkpoints; {} query items per group drawn once with a fixed "
                  "generator; the neighbours are the items that build the prototypes.".format(QUERIES),
                  "Chance: the expected share if the neighbours were drawn at random from those items. A high share "
                  "means the behaviour vectors already place items of the same leaf together."])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [properties(), agreement(), neighbour_purity()]
    text = """# Exploratory analyses after the test opening

These analyses were made on 28/11/2026, after the test splits were opened, to describe why the taxonomy − K-means
contrast differs between Amazon-Book and the two replication datasets. They are not part of the protocol and test no
hypothesis; they use only data built from the train split (no validation or test interaction) and score nothing. Built
by `python scripts/exploratory_after_test.py`.

""" + "\n\n".join(parts) + "\n"
    (OUT / "exploratory.md").write_bytes(text.encode("utf-8"))
    print("wrote", OUT / "exploratory.md")


if __name__ == "__main__":
    main()

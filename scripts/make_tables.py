"""Builds the result tables of the report from the committed result files.

Reads results/ (the CSV and JSON files written by the workflow), data/processed/*/split_manifest.json,
data/processed/*/taxonomy/taxonomy_manifest.json and data/processed/*/item_train_degree.npy (the item groups; this file
is built by python -m taxsem.data.prepare and is not committed). Writes report/tables/tables.md and one CSV per table
in report/tables/. Every number comes from those files; nothing is typed by hand. Nothing here opens a test split or
scores a configuration.

Run from the repository root:  python scripts/make_tables.py
"""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "report" / "tables"
EXPERIMENT = json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8"))
DATASETS = EXPERIMENT["datasets"]
MODELS = EXPERIMENT["models"]
THRESHOLD = "0.995"
NAMES = {"amazon-book": "Amazon-Book", "video-games": "Video Games", "arts-crafts-and-sewing": "Arts-Crafts-Sewing"}
CELLS = ["{} {}".format(NAMES[ds], model) for ds in DATASETS for model in MODELS]     # columns of the wide tables
GROUPS = {"long_tail_1_10_within": "LT (within)", "near_cold_1_5_within": "NC (within)", "long_tail_1_10": "LT",
          "near_cold_1_5": "NC", "warm_gt10": "Wm", "overall": "Overall"}
ARMS = {"additive": "TaxPrior, additive", "direction": "TaxPrior, direction",
        "direction_d11": "D11 + TaxPrior, direction"}
SOURCES = {"real": "taxonomy", "shuffle": "shuffled taxonomy", "kmeans": "K-means", "root": "root"}
LEVELS = {"leaf": "leaf", "level2": "level 2", "leaf_parent": "leaf + parent"}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def pct(value, digits=1):
    return "{:+.{}f}%".format(100 * value, digits)


def marker(low, high):
    """▲ the 95% interval is above zero, ▼ below zero, · it contains zero (a description, not a decision rule)."""
    return "▲" if low > 0 else "▼" if high < 0 else "·"


def relative_with_interval(row):
    base = float(row["value_b"] if "value_b" in row else row["control"])
    low, high = float(row["ci_low"]), float(row["ci_high"])
    return "{} [{}, {}] {}".format(pct(float(row["relative"])), pct(low / base), pct(high / base), marker(low, high))


def w_summary(values):
    values = sorted(float(v) for v in values)
    if not values:
        return "–"
    median = statistics.median(values)
    if values[0] == values[-1]:
        return "{:g}".format(median)
    return "{:g} [{:g}–{:g}]".format(median, values[0], values[-1])


class Tables:
    def __init__(self):
        self.parts = []
        OUT.mkdir(parents=True, exist_ok=True)

    def add(self, name, title, header, rows, notes=()):
        with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        lines = ["## {}. {}".format(name, title), "", "| " + " | ".join(header) + " |",
                 "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        if notes:
            lines.append("")
            lines += ["- " + note for note in notes]
        self.parts.append("\n".join(lines))

    def write(self, preamble):
        text = preamble.strip() + "\n\n" + "\n\n".join(self.parts) + "\n"
        (OUT / "tables.md").write_bytes(text.encode("utf-8"))


def descriptive(dataset):
    """(model, arm, level, source, threshold) -> row of statistics_descriptive.csv (means over seeds and replicates)."""
    return {(r["model"], r["arm"], r["level"], r["source"], r["threshold"]): r
            for r in read(RESULTS / dataset / "statistics_descriptive.csv")}


def selected_w(dataset):
    """(model, arm, level, source kind) -> list of selected w (and of w_d11) at the main threshold."""
    out = {}
    for r in read(RESULTS / dataset / "selection.csv"):
        if r["threshold"] != THRESHOLD:
            continue
        kind = r["source"].split("_")[0] if r["source"] not in ("real", "-") else r["source"]
        if r["source"].startswith(("kmeans_n1", "kmeans_n2")):
            kind = r["source"][:9]
        out.setdefault((r["model"], r["arm"], r["level"], kind), []).append((r["w"], r["w_d11"]))
    return out


def secondary(dataset):
    return {(r["model"], r["analysis"], r["contrast"], r["group"]): r
            for r in read(RESULTS / dataset / "statistics_secondary.csv")}


def base_row(table, model):
    rows = [r for k, r in table.items() if k[0] == model and k[1] == "base"]
    first = rows[0]
    assert all(r["R20_long_tail_1_10_within"] == first["R20_long_tail_1_10_within"] for r in rows)
    return first


def main():
    tables = Tables()
    replication = read(RESULTS / "statistics_replication.csv")
    primary = read(RESULTS / DATASETS[0] / "statistics_contrasts.csv")
    second = {ds: secondary(ds) for ds in DATASETS}
    desc = {ds: descriptive(ds) for ds in DATASETS}
    chosen_w = {ds: selected_w(ds) for ds in DATASETS}

    # T1. Data
    rows = []
    for ds in DATASETS:
        split = json.loads((ROOT / "data/processed" / ds / "split_manifest.json").read_text(encoding="utf-8"))["counts"]
        tax = json.loads((ROOT / "data/processed" / ds / "taxonomy/taxonomy_manifest.json").read_text(encoding="utf-8"))
        degree = np.load(ROOT / "data/processed" / ds / "item_train_degree.npy")
        nc, lt, wm = int(((degree >= 1) & (degree <= 5)).sum()), int(((degree >= 1) & (degree <= 10)).sum()), int(
            (degree > 10).sum())
        users = {g: int(second[ds][("LightGCN", "additive leaf (a)", "real-shuffle", g)]["users"])
                 for g in ("long_tail_1_10_within", "near_cold_1_5_within")}
        rows.append([NAMES[ds], "{:,}".format(split["users"]), "{:,}".format(split["items"]),
                     "{:,} / {:,} / {:,}".format(split["train"], split["validation"], split["test"]),
                     "{:,}".format(nc), "{:,} ({:.0f}%)".format(lt, 100 * lt / len(degree)), "{:,}".format(wm),
                     "{:,}".format(int((degree == 0).sum())),
                     "{} / {}".format(tax["levels"]["leaf"], tax["levels"]["level2"]),
                     "{:.1f}%".format(tax["coverage_percent"]),
                     "{:,} / {:,}".format(users["long_tail_1_10_within"], users["near_cold_1_5_within"])])
    tables.add("T1", "Datasets, item groups and taxonomies",
               ["Dataset", "Users", "Items", "Train / validation / test", "NC items (1–5)", "LT items (1–10)",
                "Wm items (> 10)", "Items without train", "Leaves / level-2 groups", "Taxonomy coverage",
                "Test users with an LT / NC target"], rows,
               ["Groups by number of train interactions (protocol section 4); NC is a part of LT.",
                "Split 70/10/20 per user, seed 42 (protocol section 2)."])

    # T2. Base models on test
    rows = []
    for ds in DATASETS:
        test = read(RESULTS / ds / "test_metrics.csv")
        for model in MODELS:
            base = [r for r in test if r["model"] == model and r["arm"] == "base"]
            assert len(base) == len(EXPERIMENT["seeds"])
            cells = []
            for column in ("R20_long_tail_1_10_within", "R20_near_cold_1_5_within", "R20_overall", "N20_overall",
                           "R20_long_tail_1_10", "R20_near_cold_1_5", "R20_warm_gt10"):
                values = [float(r[column]) for r in base]
                cells.append("{:.4f} ± {:.4f}".format(statistics.mean(values), statistics.stdev(values)))
            rows.append([NAMES[ds], model] + cells)
    tables.add("T2", "Base models on the test split (mean ± standard deviation over the 5 seeds)",
               ["Dataset", "Model", "Recall@20 LT (within)", "Recall@20 NC (within)", "Recall@20 overall",
                "NDCG@20 overall", "Recall@20 LT", "Recall@20 NC", "Recall@20 Wm"], rows,
               ["\"within\": ranked among the items of the group only (the primary endpoint for LT, protocol "
                "section 9); the other columns rank over the whole catalogue."])

    # T3. Primary family
    rows = []
    for r in primary:
        rows.append([r["contrast"].replace("real-", "taxonomy − ").replace("kmeans", "K-means").replace("shuffle",
                                                                                                         "shuffled"),
                     GROUPS[r["group"]], "{:,}".format(int(r["users"])), "{:.4f}".format(float(r["real"])),
                     "{:.4f}".format(float(r["control"])), "{:+.5f}".format(float(r["difference"])),
                     relative_with_interval(r), "{:.4f}".format(float(r["p"])), "{:.4f}".format(float(r["p_holm"])),
                     "yes" if r["practical"] == "1" else "no"])
    tables.add("T3",
               "Primary test family: Amazon-Book, LightGCN + TaxPrior (additive arm, leaf level), threshold 99.5%",
               ["Contrast", "Group", "Users", "Taxonomy", "Control", "Difference", "Relative [95% CI]", "p", "p (Holm)",
                "Size ≥ 2%"], rows,
               ["Recall@20 ranked within the group; the value of a user is the mean over the 5 seeds, the control is "
                "the mean over its replicates (5 shuffles or 3 K-means) and the seeds (protocol section 11).",
                "Paired per-user sign-flip test (10,000 permutations), Holm correction over the 4 comparisons; 95% "
                "bootstrap interval (10,000 resamples), shown relative to the control.",
                "▲ / ▼: the 95% interval is above / below zero; ·: it contains zero. \"Size ≥ 2%\": the absolute "
                "relative difference reaches the practical threshold of 2%, whatever its sign."])

    # T4. Replication
    rows = []
    for ds in DATASETS[1:]:
        contrasts = {(r["contrast"], r["group"]): r for r in read(RESULTS / ds / "statistics_contrasts.csv")}
        for r in replication:
            if r["dataset"] != ds:
                continue
            if r["criterion"] == "same sign":
                c = contrasts[(r["contrast"], r["group"])]
                label = "same sign as Amazon-Book: " + r["contrast"].replace("real-", "taxonomy − ").replace(
                    "kmeans", "K-means").replace("shuffle", "shuffled")
                value = "{} (p = {:.4f})".format(relative_with_interval(c), float(c["p"]))
                reference = "{:+.5f}".format(float(r["reference_value"]))
                observed = "{:+.5f}".format(float(r["value"]))
            else:
                label = "D11 alone ≥ taxonomy (additive, leaf)"
                value = "D11 {:.4f}, taxonomy {:.4f}".format(float(r["value"]), float(r["reference_value"]))
                reference, observed = "–", "{:+.5f}".format(float(r["value"]) - float(r["reference_value"]))
            rows.append([NAMES[ds], label, GROUPS[r["group"]], reference, observed, value,
                         "yes" if r["met"] == "1" else "no", r["replicated"]])
    tables.add("T4", "Replication on Video Games and Arts-Crafts-Sewing (criteria declared in advance)",
               ["Dataset", "Criterion", "Group", "Amazon-Book difference", "Difference here",
                "Relative [95% CI] or values", "Met", "Replicated"], rows,
               ["Same configuration as the primary family (LightGCN, additive arm, leaf level, threshold 99.5%); "
                "outside the Holm family, so p is not adjusted.",
                "\"Replicated\" is 1 only if every criterion of the dataset is met (protocol section 11).",
                "For the D11 row, \"Difference here\" is D11 alone − taxonomy."])

    # T5. Main comparison per dataset and model (leaf level); the root rows are in table A1
    for ds in DATASETS:
        rows = []
        for model in MODELS:
            base = base_row(desc[ds], model)
            rows.append([model, "–", "–"] + metric_cells(base) + ["–"])
            d11 = desc[ds][(model, "d11", "-", "-", THRESHOLD)]
            rows.append([model + " + D11", "D11 alone", "–"] + metric_cells(d11) +
                        [w_summary(w for w, _ in chosen_w[ds][(model, "d11", "-", "-")])])
            for arm in ("additive", "direction", "direction_d11"):
                for source in ("real", "shuffle", "kmeans"):
                    r = desc[ds][(model, arm, "leaf", source, THRESHOLD)]
                    pairs = chosen_w[ds][(model, arm, "leaf", source)]
                    w = w_summary(w for w, _ in pairs)
                    if arm == "direction_d11":
                        w += "; D11 " + w_summary(d for _, d in pairs)
                    rows.append([model + " + TaxPrior", ARMS[arm], SOURCES[source]] + metric_cells(r) + [w])
        tables.add("T5-" + ds, "{}: test results at the leaf level, threshold 99.5%".format(NAMES[ds]),
                   ["Model", "Arm", "Prototype source", "Recall@20 LT (within)", "Recall@20 NC (within)",
                    "Recall@20 overall", "Recall@20 LT", "Recall@20 NC", "Selected w: median [range]"], rows,
                   ["Means over the 5 seeds and, for the controls, over the replicates (5 shuffles, 3 K-means).",
                    "w is chosen on validation for every seed and source (protocol section 8); w = 0 is the base "
                    "model. In the D11 + TaxPrior arm, D11 is applied first with its own w (\"D11\").",
                    "The root source is in table A1."])

    # T6. Levels of conclusion (secondary, leaf level)
    checks = [("(a) taxonomy − shuffled", "direction leaf (a)", "real-shuffle"),
              ("(a) taxonomy − root", "direction leaf (a)", "real-root"),
              ("(b) taxonomy − K-means, direction arm", "direction leaf (b)", "real-kmeans"),
              ("(b) taxonomy − K-means, additive arm", "additive leaf (b)", "real-kmeans"),
              ("(c) D11 + TaxPrior (taxonomy) − D11 alone", "2x2 leaf (c)", "direction_d11-d11"),
              ("D11 alone − base", "2x2", "d11-base")]
    for group in ("long_tail_1_10_within", "near_cold_1_5_within"):
        rows = []
        for label, analysis, contrast in checks:
            rows.append([label] + [relative_with_interval(second[ds][(model, analysis, contrast, group)])
                                   for ds in DATASETS for model in MODELS])
        tables.add("T6-" + group.split("_")[0] + "_" + group.split("_")[1],
                   "Levels of conclusion (protocol section 1), leaf level, {}: relative difference [95% CI]".format(
                       GROUPS[group]),
                   ["Comparison"] + CELLS, rows,
                   ["Secondary analyses: descriptive, 95% bootstrap intervals, no p-value (protocol section 11); "
                    "▲ / ▼: the interval is above / below zero, ·: it contains zero.",
                    "(a) and (b, direction) use the direction arm; (c) compares the D11 + TaxPrior direction cell with "
                    "D11 alone."])

    # T7. Taxonomy level (RQ2), LT and NC within
    for group in ("long_tail_1_10_within", "near_cold_1_5_within"):
        rows = []
        for arm in ("additive", "direction"):
            for contrast, cname in (("real-shuffle", "taxonomy − shuffled"), ("real-kmeans", "taxonomy − K-means")):
                for level in ("leaf", "level2", "leaf_parent"):
                    tag = "(a)" if contrast == "real-shuffle" else "(b)"
                    analysis = "{} {} {}".format(arm, level, tag)
                    rows.append([ARMS[arm], cname, LEVELS[level]] + [
                        relative_with_interval(second[ds][(model, analysis, contrast, group)])
                        for ds in DATASETS for model in MODELS])
        tables.add("T7-" + group.split("_")[0] + "_" + group.split("_")[1],
                   "Taxonomy level (RQ2), {}: relative difference [95% CI]".format(GROUPS[group]),
                   ["Arm", "Comparison", "Level"] + CELLS, rows,
                   ["Secondary analyses, threshold 99.5%; ▲ / ▼ / · as in table T6."])

    # T8. Item groups (RQ3), primary configuration
    rows = []
    for contrast, analysis, cname in (("real-shuffle", "additive leaf (a)", "taxonomy − shuffled"),
                                      ("real-kmeans", "additive leaf (b)", "taxonomy − K-means")):
        for group in EXPERIMENT["statistics"]["secondary_groups"]:
            rows.append([cname, GROUPS[group]] + [relative_with_interval(second[ds][(model, analysis, contrast, group)])
                                                  for ds in DATASETS for model in MODELS])
    tables.add("T8", "Item groups (RQ3): TaxPrior additive arm, leaf level, relative difference [95% CI]",
               ["Comparison", "Group"] + CELLS, rows,
               ["Recall@20; \"within\" ranks among the group's items, the other groups over the whole catalogue.",
                "Secondary analyses, threshold 99.5%; ▲ / ▼ / · as in table T6."])

    # T9. Taxonomy sensitivity
    rows = []
    for ds in DATASETS:
        sens = read(RESULTS / ds / "statistics_sensitivity.csv")
        for model in MODELS:
            mine = [r for r in sens if r["model"] == model]
            crit = [r for r in mine if r["in_criterion"] == "1"]
            changed = sorted({r["reading"] for r in mine if r["same_sign"] == "0"})
            first = next(r for r in mine if r["level"] == "leaf")
            assert all(r["variant"] == first["variant"] for r in mine)
            rows.append([NAMES[ds], first["variant"], model,
                         "{} → {}".format(first["main_groups"], first["variant_groups"]),
                         "{:.1f}% → {:.1f}%".format(float(first["main_coverage_percent"]),
                                                   float(first["variant_coverage_percent"])),
                         "{}/{}".format(sum(r["same_sign"] == "1" for r in crit), len(crit)),
                         "{}/{}".format(sum(r["same_sign"] == "1" for r in mine), len(mine)), first["robust"],
                         "; ".join("{} ({})".format(c, sum(r["reading"] == c for r in mine)) for c in changed) or "–"])
    tables.add("T9", "Taxonomy sensitivity (additive arm, threshold 99.5%)",
               ["Dataset", "Variant", "Model", "Leaf groups", "Coverage", "Sign kept, criterion rows",
                "Sign kept, all rows", "Robust", "Readings of the rows whose sign changed"], rows,
               ["Rows: {taxonomy − shuffled, taxonomy − K-means} × {leaf, level 2} × {LT (within), NC (within), "
                "overall}; the criterion rows are the leaf level and the two groups of the primary family (protocol "
                "section 11).",
                "\"Leaf groups\": number of leaf groups under the main taxonomy → under the variant."])

    # T10. The 2x2 design (direction x norm), declared in advance as a secondary analysis (protocol section 11)
    factorial = (("2x2 leaf", "direction-base"), ("2x2", "d11-base"), ("2x2 leaf (c)", "direction_d11-d11"),
                 ("2x2 leaf", "direction_d11-direction"))
    for group in ("long_tail_1_10_within", "near_cold_1_5_within"):
        column = "R20_" + group
        rows = []
        for ds in DATASETS:
            for model in MODELS:
                cells = [base_row(desc[ds], model), desc[ds][(model, "d11", "-", "-", THRESHOLD)],
                         desc[ds][(model, "direction", "leaf", "real", THRESHOLD)],
                         desc[ds][(model, "direction_d11", "leaf", "real", THRESHOLD)]]
                contrasts = [second[ds][(model, analysis, contrast, group)] for analysis, contrast in factorial]
                interaction = float(contrasts[2]["difference"]) - float(contrasts[0]["difference"])
                rows.append([NAMES[ds], model] + ["{:.4f}".format(float(c[column])) for c in cells] +
                            [relative_with_interval(c) for c in contrasts] + ["{:+.5f}".format(interaction)])
        tables.add("T10-" + group.split("_")[0] + "_" + group.split("_")[1],
                   "The 2×2 design, direction × norm (leaf level, taxonomy labels), {}".format(GROUPS[group]),
                   ["Dataset", "Model", "Base", "+ D11", "+ TaxPrior direction", "+ D11 + TaxPrior direction",
                    "Direction − base", "D11 − base", "Direction, given D11", "D11, given direction",
                    "Difference of differences"], rows,
                   ["The 2×2 design of protocol section 11, a secondary analysis declared in advance: factor 1 is the "
                    "TaxPrior direction change with the taxonomy labels, factor 2 is D11 (a change of the vector norm "
                    "only). Every w is chosen on validation (protocol section 8); in the combined cell D11 keeps the w "
                    "of the D11 arm. Threshold 99.5%.",
                    "Cells: Recall@20, means over the 5 seeds. Contrasts: paired per-user relative difference [95% "
                    "bootstrap interval]; ▲ / ▼ / · as in table T6. \"Direction, given D11\" = (D11 + direction) − "
                    "D11, which is level (c); \"D11, given direction\" = (D11 + direction) − direction.",
                    "Difference of differences: [(D11 + direction) − D11] − [direction − base], in Recall@20; it is "
                    "positive when the direction change adds more on top of D11 than on the base model. Descriptive "
                    "only: no interval and no test (not declared in advance)."])

    # A1. Root source
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            for arm in ("additive", "direction", "direction_d11"):
                r = desc[ds][(model, arm, "root", "real", THRESHOLD)]
                rows.append([NAMES[ds], model + " + TaxPrior", ARMS[arm]] + metric_cells(r) +
                            [w_summary(w for w, _ in chosen_w[ds][(model, arm, "root", "real")])])
    tables.add("A1", "Appendix: the root source (one group with every valid item), threshold 99.5%",
               ["Dataset", "Model", "Arm", "Recall@20 LT (within)", "Recall@20 NC (within)", "Recall@20 overall",
                "Recall@20 LT", "Recall@20 NC", "Selected w: median [range]"], rows,
               ["The root is the smoothing control (protocol section 6)."])

    # A2. Selection thresholds
    rows = []
    for ds in DATASETS:
        for model in MODELS:
            for threshold in ("0.995", "0.98", "0.95"):
                cells = []
                for source in ("real", "shuffle", "kmeans"):
                    r = desc[ds][(model, "additive", "leaf", source, threshold)]
                    cells.append("{:.4f}".format(float(r["R20_long_tail_1_10_within"])))
                rows.append([NAMES[ds], model, "{:g}%".format(100 * float(threshold))] + cells)
    tables.add("A2", "Appendix: selection threshold (TaxPrior additive arm, leaf level), Recall@20 LT (within)",
               ["Dataset", "Model", "Threshold", "Taxonomy", "Shuffled taxonomy", "K-means"], rows,
               ["The threshold is the minimum overall Recall@20 on validation, relative to the base model, for a w to "
                "be a candidate (protocol section 8); 99.5% is the main threshold."])

    # A3. K-means n_init sensitivity (protocol section 6: additive arm only, reported descriptively)
    rows = []
    spread = {"long_tail_1_10_within": 0.0, "near_cold_1_5_within": 0.0}
    same_sign = True
    for ds in DATASETS:
        for model in MODELS:
            for level in ("leaf", "level2", "leaf_parent"):
                cells = []
                for group in ("long_tail_1_10_within", "near_cold_1_5_within"):
                    values = [float(desc[ds][(model, "additive", level, source, THRESHOLD)]["R20_" + group])
                              for source in ("kmeans_n1", "kmeans_n2", "kmeans", "real")]
                    spread[group] = max(spread[group], max(values[:3]) - min(values[:3]))
                    same_sign &= len({values[3] > k for k in values[:3]}) == 1
                    cells += ["{:.4f}".format(v) for v in values]
                rows.append([NAMES[ds], model, LEVELS[level]] + cells)
    tables.add("A3", "Appendix: K-means n_init sensitivity (TaxPrior additive arm, threshold 99.5%)",
               ["Dataset", "Model", "Level", "LT (within): K-means n_init 1", "n_init 2", "n_init 3 (main)",
                "Taxonomy", "NC (within): K-means n_init 1", "n_init 2", "n_init 3 (main)", "Taxonomy"], rows,
               ["Recall@20; means over the 5 seeds and the 3 K-means seeds. The main control uses n_init = 3; n_init "
                "is not chosen by results (protocol section 6). A source with the same labels as another reuses its "
                "result.",
                "Largest difference between the three n_init values of a row: {:.4f} on LT, {:.4f} on NC (within the "
                "group). The sign of taxonomy − K-means is {} for every n_init in every row.".format(
                    spread["long_tail_1_10_within"], spread["near_cold_1_5_within"],
                    "the same" if same_sign else "NOT the same")])

    # A4. NDCG@20 of the main configurations (the secondary metrics are reported in full in the CSV files)
    configurations = [("Base model", ("base", "-", "-")), ("+ TaxPrior (taxonomy)", ("additive", "leaf", "real")),
                      ("+ TaxPrior (shuffled taxonomy)", ("additive", "leaf", "shuffle")),
                      ("+ TaxPrior (K-means)", ("additive", "leaf", "kmeans")), ("+ D11", ("d11", "-", "-")),
                      ("+ D11 + TaxPrior, direction (taxonomy)", ("direction_d11", "leaf", "real")),
                      ("+ D11 + TaxPrior, direction (shuffled taxonomy)", ("direction_d11", "leaf", "shuffle")),
                      ("+ D11 + TaxPrior, direction (K-means)", ("direction_d11", "leaf", "kmeans"))]
    rows = []
    same_order = True                 # NDCG@20 orders the taxonomy against each control as Recall@20 does
    for ds in DATASETS:
        for model in MODELS:
            for group in ("long_tail_1_10_within", "near_cold_1_5_within"):
                for other in ("shuffle", "kmeans"):
                    pair = [desc[ds][(model, "additive", "leaf", s, THRESHOLD)] for s in ("real", other)]
                    same_order &= ((float(pair[0]["R20_" + group]) > float(pair[1]["R20_" + group])) ==
                                   (float(pair[0]["N20_" + group]) > float(pair[1]["N20_" + group])))
            for label, (arm, level, source) in configurations:
                r = base_row(desc[ds], model) if arm == "base" else desc[ds][(model, arm, level, source, THRESHOLD)]
                rows.append([NAMES[ds], model, label] + ["{:.4f}".format(float(r[c])) for c in (
                    "N20_long_tail_1_10_within", "N20_near_cold_1_5_within", "N20_overall", "N20_warm_gt10")] +
                    ["{:.5f}".format(float(r[c])) for c in ("N20_long_tail_1_10", "N20_near_cold_1_5")])
    tables.add("A4", "Appendix: NDCG@20 of the main configurations (leaf level, threshold 99.5%)",
               ["Dataset", "Model", "Configuration", "NDCG@20 LT (within)", "NDCG@20 NC (within)", "NDCG@20 overall",
                "NDCG@20 Wm", "NDCG@20 LT", "NDCG@20 NC"], rows,
               ["Means over the 5 seeds and the replicates. NDCG uses the IDCG of the group's own number of targets "
                "(protocol section 9).",
                "In the additive arm at the leaf level, NDCG@20 orders the taxonomy against the shuffled taxonomy and "
                "against K-means {} as Recall@20, on LT and NC within the group, in every dataset and model.".format(
                    "in the same way" if same_order else "NOT in the same way"),
                "Recall@10, Recall@20, NDCG@10 and NDCG@20 of every configuration, every group and every threshold "
                "are in results/<dataset>/statistics_descriptive.csv (means) and test_metrics.csv (per seed)."])

    manifests = [json.loads(p.read_text(encoding="utf-8"))
                 for p in sorted((ROOT / "log").glob("*/*/*/seed*/run_manifest.json"))]
    trained = [m for m in manifests if not m.get("reused_from")]       # the SimGCL seed-42 runs reuse a tuning run
    if not trained:
        raise SystemExit("No run manifest in log/: the count of runs that hit the epoch cap needs the local runs.")
    caps = sorted({int(m["params"]["max_epochs"]) for m in trained})
    capped = sum(int(m["hit_cap"]) for m in trained)
    tables.write("""# Result tables

Built by `python scripts/make_tables.py` from the files in `results/` (test split, opened once per dataset; see
`report/RESEARCH_LOG.md`, 28/11/2026). Recall@20 throughout unless stated. TaxPrior is the taxonomy prior applied to the
frozen item vectors of the base model (protocol sections 6–8); "taxonomy", "shuffled taxonomy", "K-means" and "root" are
its prototype sources. Do not edit by hand: change the script and run it again.

Training runs behind every table: {trained} (LightGCN and SimGCL, 3 datasets, 5 seeds, plus the SimGCL tuning runs);
{capped} of them hit the epoch cap ({caps} epochs; protocol section 5). Every metric of every configuration (Recall and
NDCG at 10 and 20, every group and threshold) is in `results/<dataset>/statistics_descriptive.csv`; table A4 gives
NDCG@20 of the main configurations.""".format(trained=len(trained), capped=capped,
                                             caps=", ".join("{:,}".format(c) for c in caps)))
    print("wrote", OUT / "tables.md")


def metric_cells(row):
    return ["{:.4f}".format(float(row[c])) for c in ("R20_long_tail_1_10_within", "R20_near_cold_1_5_within",
                                                     "R20_overall")] + \
           ["{:.5f}".format(float(row[c])) for c in ("R20_long_tail_1_10", "R20_near_cold_1_5")]


if __name__ == "__main__":
    main()

"""Configuration selection rule (declared in advance, validation only).

For each (dataset, model, seed, arm, level, source): candidates = every w of the grid, including w = 0 (the base model).
Choose the w with the largest objective (configs/experiment.json → selection.objective: LT Recall@20 ranked within the
long tail, the primary endpoint) among the w whose overall Recall@20 is >= threshold × the base
model's value (main threshold 99.5%; sensitivity 98% and 95%). Ties go to the smaller w. w = 0 always qualifies, so a
choice always exists.
"""


def column(spec):
    return "R{}_{}".format(spec["k"], spec["group"]) if spec["metric"] == "recall" else "N{}_{}".format(spec["k"], spec["group"])


def select(rows, base_row, threshold, constraint, objective, zero_row=None):
    """rows: list of dicts (one per w, with key "w"); base_row: the base-model row (reference for the constraint).

    zero_row: the row of w = 0 for this arm (default = the base model; for direction_d11 it is D11 alone).
    Returns the selected row.
    """
    c_col, o_col = column(constraint), column(objective)
    limit = threshold * float(base_row[c_col]) - 1e-12
    candidates = [dict(zero_row if zero_row is not None else base_row, w=0.0)] + [r for r in rows if float(r["w"]) != 0.0]
    feasible = [r for r in candidates if float(r[c_col]) >= limit]
    best = max(float(r[o_col]) for r in feasible)
    return min((r for r in feasible if float(r[o_col]) == best), key=lambda r: float(r["w"]))

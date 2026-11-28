"""Checks on the committed results and the report: the result files still match the hashes recorded when each test split
was opened, every number of the report and the README appears in the generated tables, and the marks of the README's
main table are where they say they are."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", env=env)


def test_committed_results_match_the_hashes_recorded_at_the_test_opening():
    result = run("scripts/verify_results.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("OK:")


def test_every_number_of_the_report_appears_in_the_tables():
    # 0.0020 is a difference of two values of table A2; 3.10 and 12.1 are the Python and CUDA versions in the README
    result = run("scripts/check_report_numbers.py", "report/RESULTS.md", "README.md", "--allow", "0.0020", "3.10",
                 "12.1")
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_marks_of_the_readme_main_table():
    """Bold: the best value of each column; italics: the best of the three prototype sources of the additive arm."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text[text.index("| Configuration |"):].split("\n\n")[0].splitlines()
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in block[2:]]
    additive = {"+ TaxPrior (taxonomy)", "+ TaxPrior (shuffled taxonomy)", "+ TaxPrior (K-means)"}
    assert additive <= {r[0] for r in rows}
    for column in range(1, len(rows[0])):
        values = {r[0]: float(r[column].strip("*")) for r in rows}
        bold = {r[0] for r in rows if r[column].startswith("**")}
        italic = {r[0] for r in rows if re.fullmatch(r"\*[0-9.]+\*", r[column])}
        assert bold == {k for k, v in values.items() if v == max(values.values())}, column
        best_additive = max(values[k] for k in additive)
        assert italic == {k for k in additive if values[k] == best_additive}, column


def test_the_readme_main_table_matches_the_generated_tables():
    """Every value of the README's main table is the value of table T5 for that dataset, model and configuration."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    block = text[text.index("| Configuration |"):].split("\n\n")[0].splitlines()
    header = [c.strip() for c in block[0].strip("|").split("|")][1:]
    rows = [[c.strip().strip("*") for c in line.strip("|").split("|")] for line in block[2:]]
    tables = (ROOT / "report" / "tables" / "tables.md").read_text(encoding="utf-8")
    labels = {"+ TaxPrior (taxonomy)": ("TaxPrior, additive", "taxonomy"),
              "+ TaxPrior (shuffled taxonomy)": ("TaxPrior, additive", "shuffled taxonomy"),
              "+ TaxPrior (K-means)": ("TaxPrior, additive", "K-means"),
              "+ D11 + TaxPrior, direction arm (taxonomy)": ("D11 + TaxPrior, direction", "taxonomy"),
              "+ D11 + TaxPrior, direction arm (shuffled taxonomy)": ("D11 + TaxPrior, direction", "shuffled taxonomy"),
              "+ D11 + TaxPrior, direction arm (K-means)": ("D11 + TaxPrior, direction", "K-means")}
    names = {"Amazon-Book": "amazon-book", "Video Games": "video-games", "Arts-Crafts-Sewing": "arts-crafts-and-sewing"}
    for j, column in enumerate(header):
        dataset, model = column.rsplit(" ", 1)
        section = tables.split("## T5-{}.".format(names[dataset]))[1].split("\n## ")[0]
        t5 = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| ")]
        for row in rows:
            if row[0] == "Base model":
                match = [r for r in t5 if r[0] == model]
            elif row[0] == "+ D11 (norm only)":
                match = [r for r in t5 if r[0] == model + " + D11"]
            else:
                arm, source = labels[row[0]]
                match = [r for r in t5 if r[0] == model + " + TaxPrior" and r[1] == arm and r[2] == source]
            assert len(match) == 1 and match[0][3] == row[j + 1], (column, row[0])

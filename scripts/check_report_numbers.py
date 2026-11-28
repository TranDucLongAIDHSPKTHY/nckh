"""Checks that every number written in a report file appears in the generated tables or in the decision log.

A number in the report (e.g. "+0.8%", "0.1113", "30,881") must appear as a whole number, with the same digits and sign,
in report/tables/tables.md, report/tables/exploratory.md, report/RESEARCH_LOG.md or protocol/PROTOCOL.md. Numbers that
are derived by hand (a
difference of two table values) must be listed with --allow. This catches typing errors; it does not check that a number
is quoted for the right cell, which is checked by reading. Run from the repository root:

  python scripts/check_report_numbers.py report/RESULTS.md README.md --allow 0.0020
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["report/tables/tables.md", "report/tables/exploratory.md", "report/RESEARCH_LOG.md", "protocol/PROTOCOL.md"]
NUMBER = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?%?")


def normalise(text):
    return text.replace("−", "-")


def numbers(text):
    """Numbers with a decimal point, a percent sign or a thousands separator; dates, hashes and plain small integers
    (section numbers, counts such as "5 seeds") are not checked."""
    found = []
    for line in text.splitlines():
        line = re.sub(r"\d{1,2}/\d{1,2}/\d{4}", " ", line)          # dates
        line = re.sub(r"\b[0-9a-f]{8}…", " ", line)                   # hash prefixes
        for token in NUMBER.findall(line):
            if any(c in token for c in ".%,"):
                found.append(normalise(token).rstrip(",."))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--allow", nargs="*", default=[])
    args = parser.parse_args()
    corpus = normalise("\n".join((ROOT / s).read_text(encoding="utf-8") for s in SOURCES))
    missing = []
    total = 0
    for name in args.files:
        for token in numbers((ROOT / name).read_text(encoding="utf-8")):
            total += 1
            bare = token.lstrip("+-")
            if token in args.allow or bare in args.allow:
                continue
            # the whole number must match (not a part of a longer one), with its sign when it has one
            sign = re.escape(token[0]) if token[0] in "+-" else r"(?<![+\-])"
            if re.search(r"(?<![\d.,])" + sign + re.escape(bare) + r"(?![\d])", corpus) is None:
                missing.append((name, token))
    for name, token in missing:
        print("not found: {} in {}".format(token, name))
    print("{} numbers checked, {} not found".format(total, len(missing)))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())

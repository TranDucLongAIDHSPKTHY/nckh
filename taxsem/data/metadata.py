"""Read Amazon category metadata per release (2014/2018/2023) and choose ONE release per item according to the policy
declared in configs/datasets.json:

- 2014: field `categories` (a list of paths), parsed with ast.literal_eval;
- 2018: field `category` (one path); 2023: field `categories` (one path), keyed by `parent_asin`.
  `main_cat` / `main_category` are used ONLY when there is no path at all (prepending them would create false roots
  such as "Amazon Home > Arts, Crafts & Sewing > ...").
- Duplicate ids within one release: keep the record with the largest (depth, number of paths, completeness).
- Release choice (`releases` in order, `policy`):
  first_informative (default): the EARLIEST release with a path of depth >= 2; otherwise the earliest release with any
  path. deepest: deeper > more paths > newer. earliest_release: the earliest release with any path.
  All three datasets use first_informative over 2014 → 2018 → 2023 (configs/datasets.json).
- Cleaning (declared in advance): HTML tags are stripped from every path segment (e.g. "</span></span></span>" in the
  2018 Video Games metadata) and empty segments are dropped BEFORE the release is chosen. No Amazon-Book segment
  contains an HTML tag.
The single-label taxonomy uses the first path of the chosen release that starts with the root category ("Kindle Store"
paths are dropped automatically when a "Books" path exists), see taxsem/data/taxonomy.py.
"""

import ast
import gzip
import html
import json
import re
from pathlib import Path

ID_PATTERNS = {
    "2014": re.compile(rb"['\"]asin['\"]\s*:\s*['\"]([^'\"]+)"),
    "2018": re.compile(rb'"asin"\s*:\s*"([^"]+)"'),
    "2023": re.compile(rb'"parent_asin"\s*:\s*"([^"]+)"'),
}
VERSIONS = ("2014", "2018", "2023")


def clean_text(value):
    if value is None:
        return None
    text = html.unescape(str(value)).strip()
    return text or None


TAG = re.compile(r"<[^>]*>")


def clean_segment(value):
    text = clean_text(value)
    if text is None:
        return None
    text = TAG.sub("", text).strip()
    return text or None


def deduplicate_paths(paths):
    unique, seen = [], set()
    for path in paths:
        key = tuple(part.casefold() for part in path)
        if key and key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def normalize_paths_2014(value):
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = clean_segment(value)
        return [[cleaned]] if cleaned else []
    if not isinstance(value, (list, tuple)):
        return []
    if all(not isinstance(part, (list, tuple)) for part in value):
        path = [p for p in (clean_segment(part) for part in value) if p]
        return [path] if path else []
    paths = []
    for raw in value:
        if isinstance(raw, (list, tuple)):
            path = [p for p in (clean_segment(part) for part in raw) if p]
            if path:
                paths.append(path)
    return deduplicate_paths(paths)


def single_path(value, root):
    if isinstance(value, (list, tuple)):
        path = [p for p in (clean_segment(part) for part in value) if p]
    elif value is None:
        path = []
    else:
        cleaned = clean_segment(value)
        path = [cleaned] if cleaned else []
    if not path:
        root = clean_segment(root)
        path = [root] if root else []
    return [path] if path else []


def normalize_record(version, raw):
    if version == "2014":
        paths = normalize_paths_2014(raw.get("categories"))
        fields = (raw.get("title"), raw.get("description"), raw.get("brand"), raw.get("price"), raw.get("overall"),
                  raw.get("review_count"))
    elif version == "2018":
        paths = single_path(raw.get("category"), raw.get("main_cat"))
        fields = (raw.get("title"), raw.get("description"), raw.get("brand"), raw.get("price"),
                  raw.get("average_rating"), raw.get("rating_number"))
    else:
        paths = single_path(raw.get("categories"), raw.get("main_category"))
        fields = (raw.get("title"), raw.get("description"), raw.get("store"), raw.get("price"),
                  raw.get("average_rating"), raw.get("rating_number"))
    completeness = sum(value not in (None, "", [], {}) for value in fields)
    return {"version": version, "paths": paths, "depth": max((len(p) for p in paths), default=0),
            "num_paths": len(paths), "completeness": completeness, "title": clean_text(raw.get("title"))}


def _quality(record):
    return record["depth"], record["num_paths"], record["completeness"]


def _open_binary(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def scan_version(version, path, targets, log=None):
    """Read one metadata release, parsing only lines whose id is in `targets`. Returns ({org_id: record}, statistics)."""
    pattern = ID_PATTERNS[version]
    found, lines, malformed = {}, 0, 0
    with _open_binary(path) as stream:
        for line in stream:
            lines += 1
            match = pattern.search(line)
            if match is None:
                malformed += 1
                continue
            org_id = match.group(1).decode("utf-8", errors="replace")
            if org_id not in targets:
                continue
            text = line.decode("utf-8", errors="replace")
            try:
                raw = ast.literal_eval(text) if version == "2014" else json.loads(text)
                if not isinstance(raw, dict):
                    raise TypeError("not an object")
                record = normalize_record(version, raw)
            except (SyntaxError, ValueError, TypeError) as error:  # json.JSONDecodeError is a ValueError
                malformed += 1
                if log:
                    log("Skipping invalid record: release={} id={} error={}".format(version, org_id, error))
                continue
            current = found.get(org_id)
            if current is None or _quality(record) > _quality(current):
                found[org_id] = record
            if log and lines % 1_000_000 == 0:
                log("Metadata Scan: release={} lines={} matched_items={}".format(version, lines, len(found)))
    return found, {"lines": lines, "matched_items": len(found), "unrecognized_or_invalid": malformed}


def select_candidate(candidates, policy="first_informative"):
    """candidates: records in the preference order of the releases (`releases`). Returns (record, reason)."""
    candidates = [c for c in candidates if c["paths"]]
    if not candidates:
        return None, "missing"
    if policy == "first_informative":
        for c in candidates:
            if c["depth"] >= 2:
                return c, "first_informative"
        return candidates[0], "first_any_path"
    if policy == "earliest_release":
        return candidates[0], "earliest_release"
    if policy != "deepest":
        raise ValueError("Unknown release policy: {}".format(policy))
    if len(candidates) == 1:
        return candidates[0], "only_candidate"
    depth = max(c["depth"] for c in candidates)
    pool = [c for c in candidates if c["depth"] == depth]
    if len(pool) == 1:
        return pool[0], "deeper_taxonomy"
    count = max(c["num_paths"] for c in pool)
    pool = [c for c in pool if c["num_paths"] == count]
    if len(pool) == 1:
        return pool[0], "more_taxonomy_paths"
    return max(pool, key=lambda c: int(c["version"])), "newer_metadata"


def merge(item_org_ids, sources, log=None, releases=VERSIONS, policy="first_informative"):
    """item_org_ids: org ids indexed by item id (0..n-1). sources: {release: file path}.
    releases: the releases used, in preference order; policy: first_informative | deepest | earliest_release.

    Returns (paths: list[list[list[str]]] per item, decisions: list of dict, summary: dict).
    """
    releases = tuple(str(r) for r in releases)
    sources = {v: p for v, p in sources.items() if v in releases}
    targets = set(item_org_ids)
    by_version, scan_stats = {}, {}
    for version in releases:
        if version not in sources:
            continue
        path = Path(sources[version])
        if not path.is_file():
            raise FileNotFoundError("Missing metadata release {}: {}".format(version, path))
        if log:
            log("Reading Metadata: release={} file={}".format(version, path))
        by_version[version], scan_stats[version] = scan_version(version, path, targets, log)
    paths, decisions = [], []
    selected_counts = {version: 0 for version in VERSIONS}
    for item, org_id in enumerate(item_org_ids):
        candidates = [by_version[v][org_id] for v in releases if v in by_version and org_id in by_version[v]]
        chosen, reason = select_candidate(candidates, policy)
        paths.append(chosen["paths"] if chosen else [])
        if chosen:
            selected_counts[chosen["version"]] += 1
        decisions.append({"item_id": item, "org_id": org_id, "candidate_versions": [c["version"] for c in candidates],
                          "selected_version": chosen["version"] if chosen else None, "reason": reason,
                          "depth": chosen["depth"] if chosen else 0, "num_paths": chosen["num_paths"] if chosen else 0})
    matched = sum(1 for p in paths if p)
    summary = {"total_items": len(item_org_ids), "matched_items": matched,
               "coverage_percent": round(100.0 * matched / max(len(item_org_ids), 1), 4),
               "selected_from": selected_counts, "scan": scan_stats, "releases": list(releases), "policy": policy}
    return paths, decisions, summary

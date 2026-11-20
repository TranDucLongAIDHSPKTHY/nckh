"""Path contract: every location used by the code is defined here.

No absolute path is stored. Each location is derived from the repository root, and the ones that can be large or live
elsewhere can be moved with environment variables (relative values are resolved from the working directory):

    TAXSEM_RAW_ROOT      downloaded datasets and metadata dumps; default <repo>/data/raw
    TAXSEM_LOG_ROOT      training runs, K-means controls, the run log; default <repo>/log
    TAXSEM_RESULT_ROOT   sweep, selection, test and statistics outputs; default <repo>/results

data/processed stays in the repository on purpose: its manifests are tracked by git and hashed by the protocol freeze.

Where to put the downloaded files (under TAXSEM_RAW_ROOT; the layout is `RAW_SOURCES` below):
    <dataset folder>/            the interaction files of the dataset
    <dataset folder>/metadata/   the category metadata of the 2014, 2018 and 2023 releases

`taxsem.common` re-exports these constants (ROOT, LOG_DIR, ...); the code reads them from there at call time, so tests
can redirect a location by assigning the attribute of `taxsem.common`.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _location(variable, default):
    """The directory named by the environment variable `variable`, else `default`."""
    value = os.environ.get(variable)
    return Path(os.path.expandvars(value)).expanduser().resolve() if value else Path(default)


CONFIG_DIR = PROJECT_ROOT / "configs"
MODEL_CONFIG_SUFFIX = ".txt"                   # configs/<Model>.txt: one `key = value` file per model (as ID-GRec)
MODEL_COMMON_FILE = "_common.txt"              # configs/_common.txt: what every model shares
PROTOCOL_DIR = PROJECT_ROOT / "protocol"
REPORT_DIR = PROJECT_ROOT / "report"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"         # built data (split, taxonomy, tables); manifests are frozen
RAW_DIR = _location("TAXSEM_RAW_ROOT", DATA_DIR / "raw")
LOG_DIR = _location("TAXSEM_LOG_ROOT", PROJECT_ROOT / "log")
RESULT_DIR = _location("TAXSEM_RESULT_ROOT", PROJECT_ROOT / "results")

_AMAZON_BOOK = {
    "folder": "amazon-book",
    "raw": {"train": "train.txt", "test": "test.txt", "item_list": "item_list.txt", "user_list": "user_list.txt"},
    "metadata": {"2014": "metadata/meta_Books_2014.json",
                 "2018": "metadata/meta_Books_2018.json",
                 "2023": "metadata/meta_Books_2023.jsonl"},
}
_VIDEO_GAMES = {
    "folder": "video-games",
    "raw": {"reviews": "Video_Games_5.json.gz"},
    "metadata": {"2014": "metadata/meta_Video_Games_2014.json.gz",
                 "2018": "metadata/meta_Video_Games_2018.json.gz",
                 "2023": "metadata/meta_Video_Games_2023.jsonl.gz"},
}
_ARTS_CRAFTS = {
    "folder": "arts-crafts-and-sewing",
    "raw": {"reviews": "Arts_Crafts_and_Sewing_5.json.gz"},
    "metadata": {"2014": "metadata/meta_Arts_Crafts_and_Sewing_2014.json",
                 "2018": "metadata/meta_Arts_Crafts_and_Sewing_2018.json",
                 "2023": "metadata/meta_Arts_Crafts_and_Sewing_2023.jsonl"},
}
# Raw sources per dataset, relative to RAW_DIR/<folder>. The 10-core copy of Video Games reads the same files.
RAW_SOURCES = {
    "amazon-book": _AMAZON_BOOK,
    "video-games": _VIDEO_GAMES,
    "video-games-10core": _VIDEO_GAMES,
    "arts-crafts-and-sewing": _ARTS_CRAFTS,
}


def raw_dir(dataset):
    """Folder where the downloaded files of `dataset` are put."""
    return RAW_DIR / RAW_SOURCES[dataset]["folder"]


def metadata_dir(dataset):
    """Folder where the category metadata dumps of `dataset` are put."""
    return raw_dir(dataset) / "metadata"


def raw_sources(dataset):
    """{"raw": {name: path}, "metadata": {release: path}} of `dataset` as strings, or None if the dataset is not listed
    in RAW_SOURCES (a dataset may then declare its own paths in configs/datasets.json)."""
    entry = RAW_SOURCES.get(dataset)
    if entry is None:
        return None
    return {kind: {name: str(raw_dir(dataset) / relative) for name, relative in entry[kind].items()}
            for kind in ("raw", "metadata")}

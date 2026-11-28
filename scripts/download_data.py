"""Downloads the raw files of the study: the interaction files of the three datasets and their category metadata in the
2014, 2018 and 2023 Amazon releases, into the layout that `python -m taxsem.data.prepare` reads (`RAW_SOURCES` in
config_path/config_path.py; `TAXSEM_RAW_ROOT` moves the folder).

Every file is checked against the SHA-256 of the file used in this study. A download that does not match is kept as
`<name>.unverified` and is never installed under its real name; an existing file is never replaced by an unverified
one. An interrupted download resumes from its `.part` file when the command is run again.

Sources (checked on 28/11/2026; sizes and contents compared with the files used in the study):
  - Amazon-Book interactions: the LightGCN release (github.com/gusye1234/LightGCN-PyTorch, commit ae21737,
    data/amazon-book/).
  - Video Games and Arts-Crafts-Sewing interactions: Amazon Review Data 2018 (Ni et al., 2019), 5-core files.
  - Category metadata, McAuley Lab (UCSD): 2014 (McAuley et al., 2015; He and McAuley, 2016), 2018 (Ni et al., 2019)
    and 2023 (Hou et al., 2024). The 2014 files of the SNAP mirror (snap.stanford.edu) are another version (Video Games:
    23,557,720 bytes against 23,227,730) and are not used.
The Amazon data is for research use only and may not be redistributed (NOTICE.md); this script fetches it from its
source and the repository ships none of it.

Usage, from the repository root (standard library only):
  python scripts/download_data.py --list                    # the plan: files, sizes, sources; downloads nothing
  python scripts/download_data.py                           # every file of the three datasets
  python scripts/download_data.py --dataset video-games     # one dataset (video-games-10core uses the same files)
  python scripts/download_data.py --releases 2018 2023      # only these metadata releases
  python scripts/download_data.py --only interactions       # no metadata (or: --only metadata)
  python scripts/download_data.py --check                   # verify the files already present; downloads nothing
  python scripts/download_data.py --force                   # download again even a file that is present
Everything is about 8.1 GB to download and 24.8 GB on disk, most of it the Amazon-Book metadata (the 2023 file is
4.9 GB compressed and 14.7 GB decompressed). At about 0.45 MB/s, the speed measured from the source on 28/11/2026,
the Amazon-Book metadata takes about 4–5 hours; the other two datasets about 40 minutes.
"""
import argparse
import gzip
import hashlib
import http.client
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config_path import config_path as paths  # noqa: E402  (the layout read by taxsem.data.prepare)

LIGHTGCN = ("https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/"
            "ae21737f61af8bdb068549a1ffb9e7a4ba8d5413/data/amazon-book/")
UCSD = "https://mcauleylab.ucsd.edu/public_datasets/data/"
META_2014 = UCSD + "amazon/categoryFiles/"
META_2018 = UCSD + "amazon_v2/metaFiles2/"
META_2023 = UCSD + "amazon_2023/raw/meta_categories/"
FIVE_CORE_2018 = UCSD + "amazon_v2/categoryFilesSmall/"

USER_AGENT = "taxsem-data-download/1.0"
CHUNK = 1 << 20
TIMEOUT = 60                   # seconds without data before a connection is retried
RETRIES = 8
RELEASES = ("2014", "2018", "2023")

# kind: "raw" (interactions) or "metadata"; key: the name in RAW_SOURCES (a raw file, or a metadata release);
# download_size: bytes of the downloaded file; gunzip: stored decompressed; size, sha256: the stored file.
File = namedtuple("File", "dataset kind key url download_size gunzip size sha256")

FILES = [
    File("amazon-book", "raw", "train", LIGHTGCN + "train.txt", 14125691, False, 14125691,
         "529066026085919381acd4ce19f69e9eafa4af3fef1a10119ea5551cc2ef8530"),
    File("amazon-book", "raw", "test", LIGHTGCN + "test.txt", 3848611, False, 3848611,
         "6250754994dd953b91b48dccdd77a73f318e0634b4757c2abfcc9d33a54ab0f5"),
    File("amazon-book", "raw", "item_list", LIGHTGCN + "item_list.txt", 1546089, False, 1546089,
         "8eee6caf6e666d95fc24ca8e0ec089ee90b1b2d1dc17933726359a6b3ecd62cb"),
    File("amazon-book", "raw", "user_list", LIGHTGCN + "user_list.txt", 1080734, False, 1080734,
         "b59cc7e4a1826e1eb313c4f0557bdafbb70661346d9c93911b97fe0e9fbd7078"),
    File("amazon-book", "metadata", "2014", META_2014 + "meta_Books.json.gz", 817480419, True, 2540618615,
         "3eb207f1f52312424016ddfbc5e04b27115326731019e5fd3d14277610d0b107"),
    File("amazon-book", "metadata", "2018", META_2018 + "meta_Books.json.gz", 1218981910, True, 4053318820,
         "6750ecf9bc5db279c20faa8d8fc161c6a9fd230d16dbdd48edcc088e52ef294e"),
    File("amazon-book", "metadata", "2023", META_2023 + "meta_Books.jsonl.gz", 4942125770, True, 14697581022,
         "3b008960580e390874b6723d438a3df3558bc98b9547ed37c90dc1659109cec7"),
    File("video-games", "raw", "reviews", FIVE_CORE_2018 + "Video_Games_5.json.gz", 153969506, False, 153969506,
         "a0bd63e90ad3bd577778678672bb2e7e88b8c085683c86aca2f18c1ab543cb84"),
    File("video-games", "metadata", "2014", META_2014 + "meta_Video_Games.json.gz", 23227730, False, 23227730,
         "09457ba57ad086160de4a632e3d9b160fba625239eee31828f39c2dd520da395"),
    File("video-games", "metadata", "2018", META_2018 + "meta_Video_Games.json.gz", 53279669, False, 53279669,
         "4069e17c7efa33e7574c2e77f1fe0b0c6f2a42a7ac29c4422696d788d8a8e0a6"),
    File("video-games", "metadata", "2023", META_2023 + "meta_Video_Games.jsonl.gz", 103096082, False, 103096082,
         "ced9696b0874121327a438bfe9d3d01aba45da158e58f94f4920352d75fc1fc9"),
    File("arts-crafts-and-sewing", "raw", "reviews", FIVE_CORE_2018 + "Arts_Crafts_and_Sewing_5.json.gz", 54107501,
         False, 54107501, "1b5fb8c771a3ba450ed9b55ca24258177f5c5ef7da64e392425f46e532f2ad94"),
    File("arts-crafts-and-sewing", "metadata", "2014", META_2014 + "meta_Arts_Crafts_and_Sewing.json.gz", 42427588,
         True, 154116783, "ae630abc06b45d5f8f2fab46c656802645325a6d97c6fcc604d4f92e9a54c908"),
    File("arts-crafts-and-sewing", "metadata", "2018", META_2018 + "meta_Arts_Crafts_and_Sewing.json.gz", 133615547,
         True, 801967980, "9f4b704148efd436fc1124dd4403d60466c9a95caf4f5c10fe3b1a6716c6485a"),
    File("arts-crafts-and-sewing", "metadata", "2023", META_2023 + "meta_Arts_Crafts_and_Sewing.jsonl.gz", 537105638,
         True, 2170215242, "b3dd463e900a76599494927a7e991a62660e4d5c47c3f6c4797e9dae9a65837b"),
]
DATASETS = ("amazon-book", "video-games", "arts-crafts-and-sewing")
ALIASES = {"video-games-10core": "video-games"}          # built from the same files


def target_path(entry):
    """Where taxsem.data.prepare reads the file (config_path/config_path.py)."""
    return Path(paths.raw_sources(entry.dataset)[entry.kind][entry.key])


def part_path(target, entry):
    """The partial download, next to the target: <name>.gz.part when the file is stored decompressed."""
    return target.with_name(target.name + (".gz" if entry.gunzip else "") + ".part")


def human(n):
    """Decimal units (1 GB = 10^9 bytes), as in the sizes quoted in the README."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return "{:.1f} {}".format(n, unit) if unit != "B" else "{:.0f} B".format(n)
        n /= 1000.0


def shown(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def sha256_file(path, label=None):
    digest = hashlib.sha256()
    total, done, last = Path(path).stat().st_size, 0, time.time()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
            done += len(chunk)
            if label and time.time() - last > 15:
                print("    checking {}: {:.0f}%".format(label, 100.0 * done / max(total, 1)), flush=True)
                last = time.time()
    return digest.hexdigest()


def verify(path, entry, label=None):
    """True when the stored file has the size and the SHA-256 of the file used in the study."""
    return path.stat().st_size == entry.size and sha256_file(path, label) == entry.sha256


def fetch(url, part, expected, opener=urllib.request.urlopen):
    """Downloads `url` into `part`, resuming from its current size; retries transient errors."""
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return
        if have > expected:                        # not a prefix of this file: start again
            part.unlink()
            have = 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = "bytes={}-".format(have)
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as response:
                resumed = have > 0 and response.status == 206
                mode = "ab" if resumed else "wb"
                done = have if resumed else 0
                if have and not resumed:
                    print("    the server did not resume; downloading from the start", flush=True)
                started, last, start_done = time.time(), time.time(), done
                with part.open(mode) as out:
                    for chunk in iter(lambda: response.read(CHUNK), b""):
                        out.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 30 or done == expected:
                            speed = (done - start_done) / max(time.time() - started, 1e-6)
                            eta = (expected - done) / speed if speed > 0 else 0
                            print("    {:5.1f}%  {} of {}  {}/s  about {:.0f} min left".format(
                                100.0 * done / expected, human(done), human(expected), human(speed), eta / 60),
                                flush=True)
                            last = time.time()
            size = part.stat().st_size
            if size == expected:
                return
            if size > expected:
                raise IOError("received {} bytes, more than the {} expected".format(size, expected))
            raise IOError("connection closed after {} of {} bytes".format(size, expected))
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404, 410):     # not transient: the source has moved or is gone
                raise RuntimeError("{} returned HTTP {}".format(url, error.code)) from error
            problem = "HTTP {}".format(error.code)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            problem = str(error)
        wait = min(60, 5 * attempt)
        print("    attempt {}/{} failed ({}); retrying in {} s".format(attempt, RETRIES, problem, wait), flush=True)
        time.sleep(wait)
    raise RuntimeError("{}: giving up after {} attempts; run the command again to resume".format(url, RETRIES))


def install(entry, target, part):
    """Moves a complete download to `target` (decompressing it if needed) only if it verifies; returns True if so."""
    tmp = target.with_name(target.name + ".tmp")
    if entry.gunzip:
        print("    decompressing to {} ({})".format(target.name, human(entry.size)), flush=True)
        digest, size = hashlib.sha256(), 0
        try:
            with gzip.open(part, "rb") as source, tmp.open("wb") as out:
                for chunk in iter(lambda: source.read(CHUNK), b""):
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            good = size == entry.size and digest.hexdigest() == entry.sha256
        except (OSError, EOFError, zlib.error) as error:       # a damaged archive
            print("    ERROR: {} cannot be decompressed ({})".format(part.name, error), flush=True)
            good = False
        if not good:
            # set the archive aside, so that the next run downloads it again instead of decompressing it again
            os.replace(part, target.with_name(target.name + ".gz.unverified"))
            if tmp.exists():
                tmp.unlink()
            print("    ERROR: the download does not give the file used in the study (size or SHA-256); it was kept as "
                  "{} and nothing was installed".format(shown(target.with_name(target.name + ".gz.unverified"))),
                  flush=True)
            return False
    else:
        os.replace(part, tmp)
        good = verify(tmp, entry, target.name)
    if not good:
        bad = target.with_name(target.name + ".unverified")
        os.replace(tmp, bad)
        print("    ERROR: {} does not match the file used in the study (size or SHA-256); it was kept as {} and "
              "not installed".format(target.name, shown(bad)), flush=True)
        return False
    os.replace(tmp, target)
    if entry.gunzip and part.exists():
        part.unlink()
    print("    verified and installed: {}".format(shown(target)), flush=True)
    return True


def download(entry, target=None, force=False, quick=False, opener=urllib.request.urlopen):
    """Makes sure `target` holds the verified file; returns "present", "installed" or "failed"."""
    target = Path(target) if target is not None else target_path(entry)
    label = "{} {} {}".format(entry.dataset, entry.kind, entry.key)
    if target.exists() and not force:
        if (target.stat().st_size == entry.size) if quick else verify(target, entry, target.name):
            print("  {}: present and verified, skipped ({})".format(label, shown(target)), flush=True)
            return "present"
        print("  {}: {} is present but is not the file used in the study; it is left untouched (use --force to "
              "download it again)".format(label, shown(target)), flush=True)
        return "failed"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(target, entry)
    have = part.stat().st_size if part.exists() else 0
    need = max(entry.download_size - have, 0) + (entry.size if entry.gunzip else 0)
    free = shutil.disk_usage(target.parent).free
    if free < need + (256 << 20):
        print("  {}: not enough disk space ({} free, about {} needed)".format(label, human(free), human(need)),
              flush=True)
        return "failed"
    print("  {}: downloading {} ({}{})".format(label, entry.url, human(entry.download_size),
                                               ", resuming at " + human(have) if have else ""), flush=True)
    try:
        fetch(entry.url, part, entry.download_size, opener=opener)
    except RuntimeError as error:
        print("    ERROR: {}".format(error), flush=True)
        return "failed"
    return "installed" if install(entry, target, part) else "failed"


def selected(datasets, releases, only):
    chosen = {ALIASES.get(d, d) for d in datasets}
    return [f for f in FILES if f.dataset in chosen and (f.kind == "raw" or f.key in releases)
            and (only is None or (only == "interactions") == (f.kind == "raw"))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS) + sorted(ALIASES), help="datasets (default: all three)")
    parser.add_argument("--releases", nargs="+", default=list(RELEASES), choices=RELEASES,
                        help="metadata releases (default: 2014 2018 2023)")
    parser.add_argument("--only", choices=("interactions", "metadata"), help="only the interaction or metadata files")
    parser.add_argument("--list", action="store_true", help="print the plan and download nothing")
    parser.add_argument("--check", action="store_true", help="verify the files already present; download nothing")
    parser.add_argument("--force", action="store_true", help="download again even a file that is present")
    parser.add_argument("--quick", action="store_true",
                        help="accept a present file by its size, without computing its SHA-256")
    args = parser.parse_args(argv)
    files = selected(args.dataset, args.releases, args.only)

    if args.list:
        total_download = total_disk = 0
        for f in files:
            target = target_path(f)
            state = "present" if target.exists() else "missing"
            print("{:<24} {:<8} {:<9} {:>9} -> {:>9}  {:<7}  {}\n{:>44}{}".format(
                f.dataset, f.kind, f.key, human(f.download_size), human(f.size), state, shown(target), "", f.url))
            total_download += f.download_size
            total_disk += f.size
        print("\n{} files: {} to download, {} on disk (raw folder: {})".format(
            len(files), human(total_download), human(total_disk), shown(paths.RAW_DIR)))
        return 0

    if args.check:
        problems = 0
        for f in files:
            target = target_path(f)
            if not target.exists():
                print("  missing:  {}".format(shown(target)), flush=True)
                problems += 1
            elif (target.stat().st_size == f.size) if args.quick else verify(target, f, target.name):
                print("  verified: {}".format(shown(target)), flush=True)
            else:
                print("  DIFFERS:  {} (not the file used in the study)".format(shown(target)), flush=True)
                problems += 1
        print("{} of {} files verified".format(len(files) - problems, len(files)))
        return 1 if problems else 0

    print("The Amazon data is for research use only and may not be redistributed (NOTICE.md).")
    print("{} files, {} to download at most; raw folder: {}".format(
        len(files), human(sum(f.download_size for f in files)), shown(paths.RAW_DIR)), flush=True)
    counts = {"present": 0, "installed": 0, "failed": 0}
    try:
        for f in files:
            counts[download(f, force=args.force, quick=args.quick)] += 1
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command again: the download resumes from the .part file.")
        return 130
    print("Done: {installed} downloaded, {present} already present, {failed} failed.".format(**counts))
    if counts["failed"] == 0:
        print("Next: python -m taxsem.data.prepare --dataset <dataset>")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

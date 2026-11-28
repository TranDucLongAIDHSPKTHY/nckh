"""Tests of scripts/download_data.py, without the network: the file list matches the layout of config_path and the
hashes of the split manifests, and downloads (fresh, resumed, decompressed, wrong) go through a local HTTP server
that serves byte ranges, as the real sources do."""
import gzip
import hashlib
import importlib.util
import json
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from config_path import config_path as paths

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)


# ---------------------------------------------------------------- the file list
def test_every_raw_file_of_the_layout_is_downloaded_once():
    planned = [str(dd.target_path(f)) for f in dd.FILES]
    assert len(planned) == len(set(planned))
    expected = set()
    for dataset in dd.DATASETS:
        sources = paths.raw_sources(dataset)
        expected |= set(sources["raw"].values()) | set(sources["metadata"].values())
    assert set(planned) == expected
    # the 10-core copy of Video Games is built from the same files
    assert paths.raw_sources("video-games-10core") == paths.raw_sources("video-games")


def test_interaction_hashes_are_those_of_the_split_manifests():
    for f in dd.FILES:
        if f.kind == "raw":
            manifest = json.loads((ROOT / "data/processed" / f.dataset / "split_manifest.json").read_text("utf-8"))
            assert manifest["raw_sha256"][f.key] == f.sha256, (f.dataset, f.key)


def test_sources_and_sizes():
    for f in dd.FILES:
        assert f.url.startswith("https://")
        # the 2014 files of the SNAP mirror are another version; the study used the McAuley Lab files
        assert "snap.stanford.edu" not in f.url
        assert len(f.sha256) == 64 and int(f.sha256, 16) >= 0
        if f.gunzip:
            assert f.url.endswith(".gz") and f.size > f.download_size
        else:
            assert f.size == f.download_size
        assert dd.target_path(f).name.endswith(".gz") == (f.url.endswith(".gz") and not f.gunzip)
    assert sorted({f.key for f in dd.FILES if f.kind == "metadata"}) == list(dd.RELEASES)


def test_selection():
    keys = lambda files: {(f.dataset, f.kind, f.key) for f in files}
    assert keys(dd.selected(["video-games-10core"], dd.RELEASES, None)) == \
        keys(dd.selected(["video-games"], dd.RELEASES, None))
    only_2018 = dd.selected(list(dd.DATASETS), ["2018"], "metadata")
    assert {f.key for f in only_2018} == {"2018"} and len(only_2018) == 3
    assert all(f.kind == "raw" for f in dd.selected(list(dd.DATASETS), dd.RELEASES, "interactions"))


# ---------------------------------------------------------------- downloads through a local server
class RangeHandler(BaseHTTPRequestHandler):
    """Serves the files of a folder, with byte ranges ("Range: bytes=N-")."""

    def __init__(self, *args, folder=None, **kwargs):
        self.folder = folder
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.folder / self.path.lstrip("/")
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        start = 0
        if self.headers.get("Range", "").startswith("bytes="):
            start = int(self.headers["Range"][6:].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", "bytes {}-{}/{}".format(start, len(data) - 1, len(data)))
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])


@pytest.fixture
def server(tmp_path):
    folder = tmp_path / "served"
    folder.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, folder=folder))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield folder, "http://127.0.0.1:{}/".format(httpd.server_address[1])
    httpd.shutdown()


def entry(url, stored, download_size, gunzip=False, sha=None):
    return dd.File("test", "raw", "file", url, download_size, gunzip, len(stored),
                   sha or hashlib.sha256(stored).hexdigest())


def test_download_verifies_and_installs(server, tmp_path):
    folder, base = server
    content = b"line\n" * 20000
    (folder / "plain.txt").write_bytes(content)
    target = tmp_path / "raw" / "plain.txt"
    f = entry(base + "plain.txt", content, len(content))
    assert dd.download(f, target) == "installed"
    assert target.read_bytes() == content
    assert not dd.part_path(target, f).exists()
    assert dd.download(f, target) == "present"            # verified again, not downloaded


def test_download_resumes_from_the_part_file(server, tmp_path):
    folder, base = server
    content = bytes(range(256)) * 4000
    (folder / "big.bin").write_bytes(content)
    target = tmp_path / "raw" / "big.bin"
    f = entry(base + "big.bin", content, len(content))
    target.parent.mkdir(parents=True)
    dd.part_path(target, f).write_bytes(content[:300000])     # an interrupted download
    seen = []

    def opener(request, timeout):
        seen.append(request.get_header("Range"))
        return dd.urllib.request.urlopen(request, timeout=timeout)

    assert dd.download(f, target, opener=opener) == "installed"
    assert seen == ["bytes=300000-"]
    assert target.read_bytes() == content


def test_download_decompresses_a_gz_source(server, tmp_path):
    folder, base = server
    content = b'{"asin": "0001", "category": ["Books", "Fiction"]}\n' * 5000
    (folder / "meta.json.gz").write_bytes(gzip.compress(content))
    target = tmp_path / "raw" / "metadata" / "meta_2014.json"
    f = entry(base + "meta.json.gz", content, (folder / "meta.json.gz").stat().st_size, gunzip=True)
    assert dd.download(f, target) == "installed"
    assert target.read_bytes() == content
    assert not dd.part_path(target, f).exists()


def test_a_wrong_file_is_never_installed(server, tmp_path):
    folder, base = server
    content = b"the file of the study\n" * 1000
    (folder / "data.txt").write_bytes(b"another version\n" * 1000)
    target = tmp_path / "raw" / "data.txt"
    f = entry(base + "data.txt", content, len(b"another version\n" * 1000))
    assert dd.download(f, target) == "failed"
    assert not target.exists()
    assert target.with_name("data.txt.unverified").exists()
    # an existing good file is not replaced by a wrong download, even with --force
    target.write_bytes(content)
    good = entry(base + "data.txt", content, len(b"another version\n" * 1000))
    assert dd.download(good, target, force=True) == "failed"
    assert target.read_bytes() == content
    # a present file that differs is reported and left untouched
    target.write_bytes(b"edited")
    assert dd.download(good, target) == "failed"
    assert target.read_bytes() == b"edited"


def test_a_damaged_archive_is_set_aside(server, tmp_path):
    folder, base = server
    content = b"x" * 10000
    damaged = gzip.compress(content)[:-20] + b"\0" * 20
    (folder / "bad.json.gz").write_bytes(damaged)
    target = tmp_path / "raw" / "bad.json"
    f = entry(base + "bad.json.gz", content, len(damaged), gunzip=True)
    assert dd.download(f, target) == "failed"
    assert not target.exists() and not dd.part_path(target, f).exists()
    assert target.with_name("bad.json.gz.unverified").exists()


def test_a_missing_source_fails_without_retrying(server, tmp_path):
    _, base = server
    f = entry(base + "gone.txt", b"x", 1)
    assert dd.download(f, tmp_path / "raw" / "gone.txt") == "failed"

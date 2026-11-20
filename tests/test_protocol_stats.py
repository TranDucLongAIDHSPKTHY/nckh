import numpy as np
import pytest

from taxsem import common
from taxsem.protocol import freeze, testlock
from taxsem.stats import paired


def test_test_lock_opens_once(tmp_path):
    registry = tmp_path / "registry.json"
    with testlock.open_test("test_x", "h1", "s1", registry_path=registry):
        assert testlock.is_open()
        testlock.require_open()
    assert not testlock.is_open()
    with pytest.raises(testlock.TestSplitLocked):
        with testlock.open_test("test_x", "h1", "s1", registry_path=registry):
            pass
    with testlock.open_test("test_x", "h2", "s1", rerun_reason="machine failure", registry_path=registry):
        pass
    book = common.read_json(registry)
    assert book["test_x"]["rerun_reason"] == "machine failure" and len(book["test_x"]["history"]) == 1
    with pytest.raises(testlock.TestSplitLocked):
        testlock.require_open()


def test_freeze_detects_changes(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "protocol").mkdir()
    target = tmp_path / "configs" / "datasets.json"
    target.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "PROTOCOL_DIR", tmp_path / "protocol")
    monkeypatch.setitem(freeze.STAGES, "base", ["configs/*.json"])
    assert freeze.check("base") == ["stage base is not frozen"]
    freeze.do_freeze("base", "trial")
    assert freeze.check("base") == []
    target.write_text('{"a": 1}', encoding="utf-8")
    assert freeze.check("base") == ["modified configs/datasets.json"]
    (tmp_path / "configs" / "new.json").write_text("{}", encoding="utf-8")
    assert "new file configs/new.json" in freeze.check("base")


def test_holm_known_values():
    np.testing.assert_allclose(paired.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_sign_flip_and_bootstrap():
    rng = np.random.default_rng(0)
    assert paired.sign_flip_pvalue(np.zeros(50), 2000) == 1.0
    strong = rng.normal(0.5, 1.0, size=400)
    assert paired.sign_flip_pvalue(strong, 2000) < 0.01
    low, high = paired.bootstrap_ci(strong, 2000)
    assert low < strong.mean() < high
    null = rng.normal(0.0, 1.0, size=400)
    assert paired.sign_flip_pvalue(null, 2000) > 0.01

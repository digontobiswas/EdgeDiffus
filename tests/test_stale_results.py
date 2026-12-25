"""Finished work is reused only while its inputs are unchanged."""
import importlib.util
import os

import pytest

from edgediffus.utils.common import archive_if_inputs_changed, warn_changed_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_archive_only_when_inputs_change(tmp_path):
    run = str(tmp_path)
    pats = ["*.pth", "summary.json"]
    assert archive_if_inputs_changed(run, {"ckpt": 1}, pats) is None
    (tmp_path / "w4a8.pth").write_text("x")
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "status.json").write_text("{}")
    assert archive_if_inputs_changed(run, {"ckpt": 1}, pats) is None          # plain restart: keep
    moved = archive_if_inputs_changed(run, {"ckpt": 2}, pats)                 # retrained: set aside
    assert sorted(os.listdir(moved)) == ["inputs.json", "summary.json", "w4a8.pth"]
    assert sorted(f for f in os.listdir(run) if not f.startswith("superseded")) == ["inputs.json", "status.json"]


def test_changed_settings_are_reported():
    old = {"distill": {"lr": 1e-4, "k": 6}, "ot": {"eps": 0.05}}
    assert warn_changed_settings(old, old, ("distill", "ot")) == []
    assert warn_changed_settings(old, {"distill": {"lr": 1e-4, "k": 6}, "ot": {"eps": 0.01}},
                                 ("distill", "ot")) == ["ot.eps: 0.05 -> 0.01"]


def test_partial_benchmark_split_is_refused(monkeypatch):
    spec = importlib.util.spec_from_file_location("preprocess_cov", os.path.join(ROOT, "scripts", "preprocess.py"))
    pp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    monkeypatch.setattr(pp, "load_filter_yaml", lambda name: {"scenario_tokens": ["t"] * 1118})
    pp.check_coverage("val14", 1118, False)
    pp.check_coverage("train", 10, False)
    pp.check_coverage("val14", 500, True)
    for split, found in (("val14", 500), ("val14", 0), ("train", 0)):
        with pytest.raises(SystemExit):
            pp.check_coverage(split, found, False)

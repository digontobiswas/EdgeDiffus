"""Crash safety of scripts/preprocess.py: no truncated scene ever under its final name."""
import importlib.util
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_preprocess():
    spec = importlib.util.spec_from_file_location("preprocess", os.path.join(ROOT, "scripts", "preprocess.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["preprocess"] = mod          # so forked pool workers can resolve its functions
    spec.loader.exec_module(mod)
    return mod


class _Scenario:
    def __init__(self, token, fail_midway=False):
        self.token, self._map_name, self.fail_midway = token, "us-ma-boston", fail_midway


class _FakeProcessor:
    """Mimics DataProcessor.work: np.savez into config.save_path, sometimes dying mid-write."""

    def __init__(self, cfg):
        self.dir = cfg.save_path

    def work(self, scenarios):
        for sc in scenarios:
            path = f"{self.dir}/{sc._map_name}_{sc.token}.npz"
            np.savez(path, x=np.arange(1000.0))
            if sc.fail_midway:
                with open(path, "r+b") as f:     # leave a truncated file behind, like a killed job
                    f.truncate(100)
                raise RuntimeError("killed mid-write")


def _install_fakes(monkeypatch, tmp_path):
    pkg = types.ModuleType("diffusion_planner.data_process.data_processor")
    pkg.DataProcessor = _FakeProcessor
    monkeypatch.setitem(sys.modules, "diffusion_planner.data_process.data_processor", pkg)
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "args.json").write_text('{"agent_num": 32, "static_objects_num": 5, "lane_len": 20,'
                                       ' "lane_num": 70, "route_len": 20, "route_num": 25}')
    monkeypatch.setenv("TEACHER_DIR", str(teacher))


def test_partial_write_never_reaches_final_name(tmp_path, monkeypatch):
    pp = _load_preprocess()
    _install_fakes(monkeypatch, tmp_path)
    out = tmp_path / "cache"
    out.mkdir()
    pp._WORK_DIR = str(out)
    pp._PARTIAL = str(out / ".partial" / "shard0")
    pp._SCENARIOS[:] = [_Scenario("good"), _Scenario("dies", fail_midway=True)]
    done, failed = pp._work([0, 1])
    assert (done, failed) == (1, 1)
    finals = sorted(f for f in os.listdir(out) if f.endswith(".npz"))
    assert finals == ["us-ma-boston_good.npz"]
    assert pp.npz_ok(str(out / finals[0]))


def test_restart_discards_leftovers_and_broken_files(tmp_path, monkeypatch):
    pp = _load_preprocess()
    out = tmp_path / "cache"
    (out / ".partial" / "shard0" / "123").mkdir(parents=True)
    (out / ".partial" / "shard1" / "456").mkdir(parents=True)
    np.savez(out / "ok.npz", x=np.zeros(10))
    np.savez(out / "bad.npz", x=np.zeros(1000))
    with open(out / "bad.npz", "r+b") as f:
        f.truncate(200)
    (out / ".partial" / "shard0" / "123" / "left.npz").write_bytes(b"junk")
    pp._WORK_DIR = str(out)
    pp._PARTIAL = str(out / ".partial" / "shard0")
    assert pp.check_existing(str(out), workers=2) == 1
    assert sorted(f for f in os.listdir(out) if f.endswith(".npz")) == ["ok.npz"]
    assert not (out / ".partial" / "shard0").exists()          # own leftovers gone
    assert (out / ".partial" / "shard1" / "456").exists()      # another shard's work untouched
    assert pp.write_list(str(out)) == 1

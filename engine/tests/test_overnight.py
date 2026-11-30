"""#88: non-stop training and OVERNIGHT."""
from types import SimpleNamespace

import numpy as np

from mario import overnight as night
from mario.train import Trainer, levels_done


class FakeTrainer:
    def __init__(self):
        self.started = 0
        self._thread = None
        self.progress = SimpleNamespace(status="idle")
        self.gen = 100
        self.levels = {"1-1": {"clear_rate": 90.0}, "1-3": {"clear_rate": 5.0}}
        self.best = None

    def start(self):
        self.started += 1
        self.progress.status = "training"

    def snapshot(self):
        return {"generation": self.gen, "unlocked": list(self.levels), "reached": "1-3", "levels": self.levels,
                "best_whole_run": self.best, "whole_runs": 0}


def test_overnight_runs_watches_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(night.shutil, "which", lambda _: None)  # no caffeinate in a test
    t = FakeTrainer()
    o = night.Overnight(t, runs_dir=tmp_path)
    assert o.report() is None
    o.turn_on()
    assert o.on and t.started == 1 and o.start["generation"] == 100
    t._thread = SimpleNamespace(is_alive=lambda: True)
    assert not o.check()  # training: nothing to do
    t.progress.status = "error"
    assert o.check() and t.started == 2 and len(o.restarts) == 1  # it stopped: started again
    t.gen, t.levels = 6100, {"1-1": {"clear_rate": 92.0}, "1-3": {"clear_rate": 70.0}, "1-4": {"clear_rate": 10.0}}
    t.best = {"cleared": 3, "level": "1-4", "x": 900, "seconds": 140.2, "splits": [["1-1", 30.1], ["1-2", 50.0], ["1-3", 40.0]],
              "generation": 6000}
    r = o.report()
    assert r["generations"] == 6000 and r["clear_rates"]["1-3"] == [5.0, 70.0] and r["clear_rates"]["1-4"] == [None, 10.0]
    assert r["restarts"] == 1 and r["unlocked_now"][-1] == "1-4"
    again = night.Overnight(t, runs_dir=tmp_path)  # the engine restarted in the night
    assert again.on and again.start["generation"] == 100
    o.turn_off()
    text = (tmp_path / night.REPORT_FILE).read_text()
    assert "| 1-3 | 5.0% | 70.0% |" in text and "3 levels cleared" in text and "| 1-2 | 50.0 |" in text
    assert not night.Overnight(t, runs_dir=tmp_path).on


def test_cleared_levels_are_collected_as_they_happen():
    info = {"level_done": {"level": np.array(["1-1", "1-2"]), "reason": np.array(["flag", "flag"]),
                           "_level": np.array([True, False]), "_reason": np.array([True, False])},
            "_level_done": np.array([True, False])}
    got = levels_done(info)
    assert got == [{"level": "1-1", "reason": "flag"}]
    assert levels_done({}) == []


def test_carried_levels_stay_out_of_clear_rates_and_whole_runs_are_kept():
    tr = Trainer.__new__(Trainer)
    tr.progress = SimpleNamespace(generation=50, whole_runs=0, best_whole_run=None, reached="1-1")
    tr._level = lambda lv, _d={}: _d.setdefault(lv, {})
    run_end = {"level": "1-3", "distance": 780, "reason": "death", "steps": 40, "total_steps": 2000, "final": True,
               "whole_run": True, "carried": True, "splits": [["1-1", 600], ["1-2", 900]]}
    tr._note_whole_run(run_end)
    best = tr.progress.best_whole_run
    assert tr.progress.whole_runs == 1 and best["cleared"] == 2 and best["splits"][0] == ["1-1", 40.0]
    worse = {**run_end, "splits": [["1-1", 600]], "level": "1-2", "distance": 3000}
    tr._note_whole_run(worse)
    assert tr.progress.best_whole_run is best  # one level fewer: not better

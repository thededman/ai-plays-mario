import pytest

from mario import coach, lessons
from mario.coach import Coach, facts, validate


@pytest.fixture(autouse=True)
def no_real_lessons(tmp_path, monkeypatch):
    """Coach reviews list lessons: keep the owner's real ones out of the tests."""
    monkeypatch.setattr(lessons, "LESSONS_DIR", tmp_path / "lessons")
from mario.game import Game
from mario.train import Trainer

CURRENT = {"practice_share": 0.5, "exploration": 0.01, "frontier_share": 0.6,
           "rewards": {"powerup": 30.0, "hurt": 10.0, "score": 0.01, "stuck": 15.0, "time_penalty": 0.1, "death": 25.0, "time_bonus": 0.2}}
UNLOCKED = ["1-1", "1-2"]


def check(**a):
    return validate(a, CURRENT, UNLOCKED)


def test_actions_within_limits_pass():
    assert check(type="exploration", value=0.015, reason="r").ok  # at most 1.5x a review (#86)
    assert check(type="practice_share", value=0.6, reason="r").ok
    assert check(type="frontier_share", value=0.8, reason="r").ok
    assert check(type="reward", name="powerup", value=45, reason="r").ok
    assert check(type="practice_spot", level="1-2", x=2900, reason="r").ok
    assert check(type="ask_lesson", level="1-2", x=3000, reason="r").ok
    assert check(type="none", reason="r").ok


def test_out_of_range_or_unknown_is_refused():
    assert not check(type="exploration", value=0.2, reason="r").ok
    assert not check(type="practice_share", value=0.9, reason="r").ok
    assert not check(type="reward", name="flag", value=80, reason="r").ok  # not one the coach may change
    assert not check(type="reward", name="hurt", value=25, reason="r").ok  # 10 -> 25 is more than 2x in one go
    assert check(type="reward", name="powerup", value=60, reason="r").ok  # exactly 2x is allowed
    assert not check(type="reward", name="death", value=5, reason="r").ok  # below its floor
    assert not check(type="practice_spot", level="8-4", x=500, reason="r").ok  # not being trained
    assert not check(type="practice_spot", level="1-2", x=20, reason="r").ok
    assert not check(type="delete_everything", reason="r").ok


def test_facts_name_the_numbers_and_the_shots():
    training = {"generation": 3000, "frontier": "1-2", "unlocked": UNLOCKED,
                "levels": {"1-2": {"attempts": 900, "clear_rate": 0.0, "best": 3161, "avg": 2700, "warps": 3, "best_time": 41.5}},
                "recent_ends": {"1-2": {"death": 60, "stuck": 30, "flag": 10}},
                "practice": {"1-2": {"spots": [{"x": 2900, "deaths": 80, "pass_rate": 40.0}]}}}
    text = facts(training, [{"level": "1-2", "x": 2890, "how": "pit"}], [], CURRENT)
    assert "1-2: 900 runs" in text and "fastest clear 41.5 s" in text and "warp pipes taken (worth nothing) 3" in text
    assert "x 2900" in text and "fell in a pit" in text and "exploration 0.01" in text


def test_the_coach_knows_the_goal_and_the_book():
    from mario.coach import SYSTEM

    assert "NO warps" in SYSTEM and "1-1, 1-2, 1-3, 1-4, 2-1" in SYSTEM
    assert "Holding A longer jumps higher" in SYSTEM and "Spiny" in SYSTEM and "time bonus" in SYSTEM
    # the maze castles (#153): a "loop" ending is a wrong turn, and a lesson helps there most
    assert "4-4, 7-4 and 8-4" in SYSTEM and '"loop"' in SYSTEM and "wrong turn" in SYSTEM


class FakeOllama:
    model = "test"

    def __init__(self, answer):
        self.answer, self.asked = answer, None

    def available(self):
        return True, ""

    def ask(self, system, text, images, schema, timeout=300):
        self.asked = (text, images)
        return self.answer


def test_a_review_queues_allowed_actions_and_logs_refusals(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.route.unlocked = ["1-1", "1-2"]
    t._frontier_view()
    g = Game()
    g.death_shots.append({"at": 0, "level": "1-2", "x": 2890, "how": "pit", "png": b"png", "generation": 1})
    answer = {"note": "It keeps falling in the pit before the lifts.",
              "problems": [{"level": "1-2", "x": 2890, "what": "jumps too early"}],
              "actions": [{"type": "practice_spot", "level": "1-2", "x": 2850, "reason": "practise the pit"},
                          {"type": "exploration", "value": 0.5, "reason": "way too much"},
                          {"type": "ask_lesson", "level": "1-2", "x": 3000, "reason": "show the warp pipe"}]}
    fake = FakeOllama(answer)
    c = Coach(t, g, client=fake, notes_path=tmp_path / "coach.jsonl")
    note = c.review(asked=True)
    assert fake.asked[1] == [b"png"]
    assert [a["ok"] for a in note["actions"]] == [True, False, True]
    assert t._coach_queue == [answer["actions"][0]]  # only the allowed change; the lesson request is for the owner
    assert c.lesson_requests[-1]["x"] == 3000
    assert (tmp_path / "coach.jsonl").read_text().count("\n") == 1
    assert Coach(t, g, client=fake, notes_path=tmp_path / "coach.jsonl").notes[-1]["note"].startswith("It keeps")


def test_offline_ollama_is_said_plainly(tmp_path):
    class Off(FakeOllama):
        def available(self):
            return False, "Ollama isn't running (start the Ollama app)."

    c = Coach(Trainer(run_dir=tmp_path / "L"), Game(), client=Off({}), notes_path=tmp_path / "n.jsonl")
    assert c.review() is None and c.status == "offline" and "Ollama" in c.message


def test_trainer_applies_coach_actions(tmp_path):
    t = Trainer(run_dir=tmp_path / "Level1-1")

    class Envs:
        def __init__(self):
            self.set = {}

        def set_attr(self, name, value):
            self.set[name] = value

    t.queue_coach([{"type": "exploration", "value": 0.02}, {"type": "reward", "name": "powerup", "value": 45.0},
                   {"type": "practice_spot", "level": "1-1", "x": 1400}, {"type": "frontier_share", "value": 0.7}])
    envs = Envs()
    t._apply_coach(envs)
    assert t.cfg.entropy == 0.02 and t.weights.powerup == 45.0 and t.route.frontier_share == 0.7
    assert t.plan("1-1").coach_spots == [1400]
    assert envs.set["weights"].powerup == 45.0 and "practice" in envs.set
    assert t.progress.settings["exploration"] == 0.02  # saved with the checkpoint


def test_only_screenshots_from_levels_being_trained_are_sent(tmp_path, monkeypatch):
    from mario.coach import trained_shots

    shots = [{"level": lv, "x": x, "how": "hit", "png": lv.encode()} for lv, x in
             [("1-2", 900), ("1-3", 300), ("1-2", 2600), ("1-3", 500), ("1-1", 1400), ("1-2", 2650)]]
    got = trained_shots(shots, ["1-1", "1-2"])
    assert [(s["level"], s["x"]) for s in got] == [("1-2", 2600), ("1-1", 1400), ("1-2", 2650)]
    assert trained_shots(shots, ["1-1"]) == [shots[4]]

    # and in a review: a 1-3 death on screen never reaches Qwen
    t = Trainer(run_dir=tmp_path / "Level1-1")
    t.route.unlocked = ["1-1", "1-2"]
    t._frontier_view()
    g = Game()
    for s in shots:
        g.death_shots.append({**s, "at": 0, "generation": 1})
    fake = FakeOllama({"note": "ok", "problems": [], "actions": []})
    note = Coach(t, g, client=fake, notes_path=tmp_path / "c.jsonl").review()
    assert fake.asked[1] == [b"1-2", b"1-1", b"1-2"]
    shot_line = [line for line in fake.asked[0].splitlines() if line.startswith("Screenshots")][0]
    assert "1-3" not in shot_line and all(s["level"] != "1-3" for s in note["shots"])


def test_ollama_answer_counts_its_tokens(monkeypatch):
    import io
    import json as _json

    from mario import coach as coach_mod

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    body = {"message": {"content": _json.dumps({"note": "ok"})}, "prompt_eval_count": 1200, "eval_count": 80}
    monkeypatch.setattr(coach_mod.urllib.request, "urlopen", lambda req, timeout=0: Reply(_json.dumps(body).encode()))
    client = coach_mod.Ollama()
    assert client.ask("sys", "text", [], {}) == {"note": "ok"}
    assert client.last_tokens == {"in": 1200, "out": 80}


def test_check_ins_carry_a_picture_and_close_when_answered():
    from mario.coach import Coach, nearest_shot

    shots = [{"level": "1-3", "x": 700, "png": b"A"}, {"level": "1-3", "x": 1500, "png": b"B"}, {"level": "1-2", "x": 700, "png": b"C"}]
    assert nearest_shot(shots, "1-3", 800) == b"A"
    assert nearest_shot(shots, "1-3", 1300) == b"B"
    assert nearest_shot(shots, "1-4", 700) is None
    c = Coach.__new__(Coach)
    from collections import deque
    import time

    c.lesson_requests = deque([{"id": 1, "at": time.time(), "level": "1-3", "x": 700, "reason": "Hey, I need help", "png": b"A"},
                               {"id": 2, "at": time.time(), "level": "1-2", "x": 300, "reason": "", "png": None}], maxlen=5)
    assert c.picture(1) == b"A" and c.picture(9) is None
    c.answered("1-3")
    assert c.dismiss(2)["level"] == "1-2"
    assert all(r.get("closed") for r in c.lesson_requests)

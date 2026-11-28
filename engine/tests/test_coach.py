from mario import coach
from mario.coach import Coach, facts, validate
from mario.game import Game
from mario.train import Trainer

CURRENT = {"practice_share": 0.5, "exploration": 0.01, "frontier_share": 0.6,
           "rewards": {"powerup": 30.0, "hurt": 10.0, "score": 0.01, "stuck": 15.0, "time_penalty": 0.1, "death": 25.0, "warp": 150.0}}
UNLOCKED = ["1-1", "1-2"]


def check(**a):
    return validate(a, CURRENT, UNLOCKED)


def test_actions_within_limits_pass():
    assert check(type="exploration", value=0.02, reason="r").ok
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
                "levels": {"1-2": {"attempts": 900, "clear_rate": 0.0, "best": 3161, "avg": 2700, "warps": 0, "other_warps": 3, "exits": 40}},
                "recent_ends": {"1-2": {"death": 60, "stuck": 30, "exit": 10}},
                "practice": {"1-2": {"spots": [{"x": 2900, "deaths": 80, "pass_rate": 40.0}]}}}
    text = facts(training, [{"level": "1-2", "x": 2890, "how": "pit"}], [], CURRENT)
    assert "1-2: 900 runs" in text and "warps elsewhere 3" in text and "x 2900" in text
    assert "fell in a pit" in text and "exploration 0.01" in text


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
    assert t._coach_queue == [answer["actions"][0]]  # only the allowed change; the lesson request is for David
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

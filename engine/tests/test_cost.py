import json

import pytest

from mario import cost


def reply(mid, model="claude-opus-5-5", ts="2026-11-28T12:00:00Z", req="r1", **usage):
    u = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, **usage}
    return json.dumps({"type": "assistant", "requestId": req, "timestamp": ts,
                       "message": {"id": mid, "model": model, "usage": u}}) + "\n"


def test_price_uses_each_kind_of_token_at_its_rate():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000,
             "cache_creation_input_tokens": 2_000_000,
             "cache_creation": {"ephemeral_1h_input_tokens": 1_000_000, "ephemeral_5m_input_tokens": 1_000_000}}
    assert cost.price("claude-opus-5-5", usage) == pytest.approx(4 + 20 + 0.20 + 8 + 5)
    assert cost.price("claude-opus-5-5", {**usage, "speed": "fast"}) == pytest.approx(2 * 37.2)
    assert cost.price("claude-sonnet-4-6", {"output_tokens": 1_000_000}) == pytest.approx(15)
    assert cost.price("claude-opus-5", {"output_tokens": 1_000_000}) == pytest.approx(25)  # not Opus 5.5's rate
    assert cost.price("<synthetic>", usage) == 0


def test_haiku_55_long_prompts_cost_more():
    short = {"input_tokens": 50_000}
    long = {"input_tokens": 50_000, "cache_read_input_tokens": 60_000}
    assert cost.price("claude-haiku-5-5", short) == pytest.approx(0.005)
    assert cost.price("claude-haiku-5-5", long) == pytest.approx(0.025 + 0.003)


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(cost, "releases", lambda repo=None: [
        {"tag": "v0.1.0", "at": 1795867200.0, "title": "first"},  # 2026-11-28 12:00 UTC
        {"tag": "v0.2.0", "at": 1795870800.0, "title": "second"},  # 13:00
    ])
    mine = tmp_path / "-Users-me-Projects-AI-Plays-Mario"
    (mine / "s1" / "subagents").mkdir(parents=True)
    (tmp_path / "-Users-me-Projects-Other").mkdir()
    (tmp_path / "-Users-me-Projects-Other" / "x.jsonl").write_text(reply("z", output_tokens=10**9))
    return tmp_path, mine


def test_replies_are_counted_once_and_split_by_release(logs):
    root, mine = logs
    (mine / "s1.jsonl").write_text(
        reply("a", ts="2026-11-28T11:00:00Z", output_tokens=100)
        + reply("a", ts="2026-11-28T11:00:00Z", output_tokens=100)  # the same reply, logged per content block
        + reply("b", ts="2026-11-28T12:30:00Z", input_tokens=5, cache_read_input_tokens=1000)
        + json.dumps({"type": "user", "message": {"content": "hi"}}) + "\n"
    )
    (mine / "s1" / "subagents" / "agent.jsonl").write_text(reply("c", ts="2026-11-28T14:00:00Z", output_tokens=7))
    t = cost.Tally(logs=root, project="AI-Plays-Mario")
    s = t.refresh()
    assert s["available"] and s["replies"] == 3
    assert s["tokens"] == 100 + 1005 + 7 and s["parts"]["cache_read"] == 1000
    assert [(r["tag"], r["tokens"]) for r in s["releases"]] == [("v0.1.0", 100), ("v0.2.0", 1005)]
    assert s["latest"]["tag"] == "v0.2.0" and s["since"]["tokens"] == 7


def test_growing_logs_are_read_from_where_they_left_off(logs):
    root, mine = logs
    f = mine / "s1.jsonl"
    whole = reply("a", output_tokens=1) + reply("b", output_tokens=2)
    f.write_text(whole[:-20])  # the second line still being written
    t = cost.Tally(logs=root, project="AI-Plays-Mario")
    assert t.refresh()["replies"] == 1
    f.write_text(whole + reply("c", output_tokens=4))
    s = t.refresh()
    assert s["replies"] == 3 and s["tokens"] == 7


def test_without_logs_the_panel_says_so(tmp_path):
    s = cost.Tally(logs=tmp_path / "nowhere", project="AI-Plays-Mario").refresh()
    assert not s["available"] and "No Claude Code session logs" in s["message"]


def test_coach_tokens_come_from_its_notes(tmp_path):
    notes = tmp_path / "coach.jsonl"
    notes.write_text(json.dumps({"note": "old"}) + "\n" + json.dumps({"tokens": {"in": 900, "out": 100}}) + "\n")
    assert cost.coach_tokens(notes) == {"reviews": 2, "counted": 1, "tokens": 1000, "in": 900, "out": 100}

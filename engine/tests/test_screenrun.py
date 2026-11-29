import time

from mario import screenrun
from mario.screenrun import RunBook, ScreenRun, better, clock


def test_a_run_counts_its_levels_splits_and_lives():
    r = ScreenRun(number=1)
    assert r.phase == "start"
    r.go()
    for x in range(1, 61):  # one second of 1-1
        r.tick(x, 2)
    assert r.lives == 3 and r.x == 60
    assert r.next_level("1-1")  # still on it
    assert r.next_level("1-2")  # its flag: a split
    assert r.splits == [{"level": "1-1", "seconds": 1.0}] and r.level == "1-2" and r.x == 0
    r.tick(None, 2)  # 1-2 loading: 1-1's x doesn't count
    assert r.x == 0
    r.tick(10, 1)
    r.died()
    assert r.lives == 2 and r.deaths == 1
    r.tick(5, 0xFF)  # the last life gone: the game's counter wraps round
    assert r.lives == 0
    s = r.finish("game_over", None)
    assert r.phase == "over" and r.new_best
    assert s["cleared"] == 1 and s["level"] == "1-2" and s["x"] == 10 and s["deaths"] == 1
    v = r.view(None)
    assert v["end_text"] == "GAME OVER" and v["phase_left"] > 0


def test_a_warp_pipe_ends_the_run():
    r = ScreenRun(number=1)
    r.go()
    assert r.next_level("1-2")
    assert not r.next_level("4-1")
    assert r.level == "1-2" and len(r.splits) == 1


def test_which_run_was_better():
    base = {"cleared": 2, "x": 700, "seconds": 90.0, "end": "game_over"}
    assert better(base, None)
    assert better({**base, "cleared": 3, "x": 100}, base)  # a level farther beats any x
    assert better({**base, "x": 800}, base)
    assert not better({**base, "x": 600}, base)
    won = {"cleared": 32, "x": 0, "seconds": 2000.0, "end": "won"}
    assert better({**won, "seconds": 1900.0}, won) and not better({**won, "seconds": 2100.0}, won)


def test_the_run_book_keeps_count_and_the_best(tmp_path):
    path = tmp_path / "screen_runs.json"
    book = RunBook(path)
    r = book.new_run()
    assert r.number == 1
    r.go()
    s = r.finish("game_over", book.best)
    book.finished(s, r.new_best)
    again = RunBook(path)
    assert again.count == 1 and again.best["number"] == 1
    assert again.new_run().number == 2


def test_cards_wait_their_time(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    r = ScreenRun(number=1)
    assert not r.phase_done()
    now[0] += screenrun.START_SECONDS
    assert r.phase_done()
    r.go()
    assert not r.phase_done()  # playing has no card
    r.finish("game_over", None)
    now[0] += screenrun.RESULT_SECONDS - 0.1
    assert not r.phase_done()
    now[0] += 0.2
    assert r.phase_done()


def test_clock():
    assert clock(83.4) == "1:23.40" and clock(5) == "0:05.00"

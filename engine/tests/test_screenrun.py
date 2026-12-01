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


def test_endless_lives_stay_on_a_level_until_it_is_cleared():
    # #106: no more STUCK AT after 10 lives; it tries the level as long as it takes, then goes on
    r = ScreenRun(number=1)  # lives never run out (the default)
    r.go()
    assert r.mode == "endless" and r.view(None)["level_try"] == 1
    for _ in range(50):
        r.died()
    assert r.view(None)["level_try"] == 51 and r.end is None and r.phase == "playing"
    assert r.next_level("1-2") and r.view(None)["level_try"] == 1  # cleared: on, with a fresh count
    assert r.summary()["deaths"] == 50
    three = ScreenRun(number=2, lives_on=True)
    for _ in range(20):
        three.died()  # with 3 lives the game decides (game over)
    assert three.end is None


def test_fewer_lives_lost_ranks_higher():
    base = {"cleared": 2, "x": 700, "seconds": 90.0, "end": "stuck", "deaths": 14}
    assert better({**base, "deaths": 9, "x": 300}, base)
    assert not better({**base, "deaths": 15, "x": 900}, base)


def test_each_lives_setting_keeps_its_own_best(tmp_path):
    path = tmp_path / "screen_runs.json"
    path.write_text('{"count": 4, "best": {"number": 2, "cleared": 2, "level": "1-3", "x": 902, "seconds": 118.0, "deaths": 3, "end": "game_over", "splits": []}}')
    book = RunBook(path)  # a file from before #77: its best was a 3-lives run
    assert book.lives_on is False and book.best is None and book.bests["lives"]["number"] == 2
    r = book.new_run()
    assert r.number == 5 and not r.lives_on
    r.go()
    s = r.finish("stuck", book.best)
    book.finished(s, r.new_best)
    book.set_lives(True)
    again = RunBook(path)
    assert again.lives_on and again.best["number"] == 2 and again.bests["endless"]["number"] == 5
    assert again.new_run().lives_on


def test_being_stuck_says_so_for_a_few_seconds(monkeypatch):
    # #94: 10 s without new ground ends the try by the game's own TIME UP; the screen says why.
    now = [100.0]
    monkeypatch.setattr(screenrun.time, "monotonic", lambda: now[0])
    run = ScreenRun(number=1)
    run.go()
    assert run.view(None)["notice"] is None
    run.stuck_here("2-2", 2994, 10.0)
    n = run.view(None)["notice"]
    assert n == {"what": "stuck", "level": "2-2", "x": 2994, "seconds": 10,
                 "text": "STUCK: 10 S WITHOUT GETTING FARTHER"}
    now[0] += screenrun.NOTICE_SECONDS + 0.1
    assert run.view(None)["notice"] is None

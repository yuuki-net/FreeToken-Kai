"""``ft mgr`` starts and stops the engine at set times."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from freetoken.daemon.accounting import AccountingPrepareError
from freetoken.daemon.app import build_app
from freetoken.daemon.logring import LogRing
from freetoken.daemon.profiles import ProfileStore
from freetoken.daemon.schedule import GRACE_S, Scheduler, ScheduleStore


def ts(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


class Clock:
    def __init__(self, text: str) -> None:
        self.t = ts(text)

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock():
    return Clock("2027-01-02T20:00")  # a Saturday


@pytest.fixture
def store(tmp_path, clock):
    return ScheduleStore(str(tmp_path / "schedules.json"), now=clock)


def run_at(store, clock, text, act=None):
    done = []

    def note(entry):
        done.append((entry["action"], entry["profile"]))
        return "done", None

    clock.t = ts(text)
    Scheduler(store, act or note).tick()
    return done


def test_weekly_runs_on_its_days_once_each(store, clock):
    store.put(None, action="start", profile="p", time="08:00", days=[0, 1, 2, 3, 4])
    assert store.view()["schedules"][0]["next"] == "2027-01-04T08:00"  # over the weekend
    assert run_at(store, clock, "2027-01-03T08:00") == []
    assert run_at(store, clock, "2027-01-04T07:59") == []
    assert run_at(store, clock, "2027-01-04T08:00") == [("start", "p")]
    assert run_at(store, clock, "2027-01-04T08:01") == []
    # a manager restarted in the same minute reads the same file
    assert run_at(ScheduleStore(store.path, now=clock), clock, "2027-01-04T08:02") == []
    assert run_at(store, clock, "2027-01-05T08:00") == [("start", "p")]


def test_once_takes_the_next_such_time_and_switches_itself_off(store, clock):
    assert store.put(None, action="stop", time="23:30")["date"] == "2027-01-02"
    assert store.put(None, action="stop", time="06:00")["date"] == "2027-01-03"
    assert run_at(store, clock, "2027-01-02T23:30") == [("stop", None)]
    done = next(e for e in store.view()["schedules"] if e["time"] == "23:30")
    assert done["enabled"] is False and done["next"] is None
    assert done["last"] == {"due": "2027-01-02T23:30", "result": "done", "detail": None}


def test_an_old_occurrence_is_recorded_not_run(store, clock):
    store.put(None, action="stop", time="02:00", days=list(range(7)))
    assert run_at(store, clock, "2027-01-03T09:00") == []  # the PC slept through it
    assert store.view()["schedules"][0]["last"]["result"] == "missed"
    clock.t = ts("2027-01-04T02:00") + GRACE_S - 1
    assert run_at(store, clock, datetime.fromtimestamp(clock.t).isoformat()) == [("stop", None)]


def test_an_edit_does_not_catch_up_on_an_earlier_time(store, clock):
    store.put(None, action="stop", time="19:58", days=list(range(7)))
    assert run_at(store, clock, "2027-01-02T20:00") == []
    assert store.view()["schedules"][0]["last"] is None


def test_stop_comes_before_start_in_the_same_minute(store, clock):
    store.put(None, action="start", profile="p", time="21:00", days=[5])
    store.put(None, action="stop", time="21:00", days=[5])
    assert run_at(store, clock, "2027-01-02T21:00") == [("stop", None), ("start", "p")]


def test_disabled_and_deleted_entries_do_nothing(store, clock):
    a = store.put(None, action="stop", time="21:00", days=[5], enabled=False)
    b = store.put(None, action="stop", time="21:00", days=[5])
    assert store.view()["schedules"][0]["last"] is None
    assert store.delete(b["id"]) and not store.delete(b["id"])
    assert run_at(store, clock, "2027-01-02T21:00") == []
    with pytest.raises(KeyError):
        store.put("nope", action="stop", time="21:00", days=[5])
    store.put(a["id"], action="stop", time="21:30", days=[5])
    assert run_at(store, clock, "2027-01-02T21:30") == [("stop", None)]


def test_a_failure_is_recorded_and_the_next_entry_still_runs(store, clock):
    store.put(None, action="start", profile="gone", time="21:00", days=[5])
    store.put(None, action="stop", time="21:01", days=[5])

    def act(entry):
        if entry["action"] == "start":
            raise RuntimeError("no such profile")
        return "stopped", None

    run_at(store, clock, "2027-01-02T21:02", act)
    last = [e["last"] for e in store.view()["schedules"]]
    assert [(x["result"], x["detail"]) for x in last] == [("failed", "no such profile"), ("stopped", None)]


@pytest.mark.parametrize("bad", [
    {"action": "restart", "time": "08:00"},
    {"action": "stop", "time": "24:00"},
    {"action": "stop", "time": "8:00"},
    {"action": "start", "time": "08:00"},
    {"action": "stop", "time": "08:00", "days": [7]},
    {"action": "stop", "time": "08:00", "date": "tomorrow"},
    {"action": "stop", "time": "08:00", "date": "2027-01-02"},
])
def test_bad_input_is_refused(store, bad):
    with pytest.raises(ValueError):
        store.put(None, **bad)
    assert store.entries() == []


# ---- what ft mgr does when a time comes


class Manager:
    def __init__(self):
        self.cfg, self.calls, self.hung = None, [], False

    def status(self):
        return {"running": self.cfg is not None, "model": self.cfg and self.cfg[0], "port": self.cfg and self.cfg[1]}

    def serve_args(self):
        return list(self.cfg[2]) if self.cfg else []

    def switch(self, model, port, args, force=False):
        self._asked("switch", force)
        self.cfg = (model, port, list(args))
        return {"pid": 1}

    def stop(self, timeout=None, force=False):
        self._asked("stop", force)
        self.cfg = None
        return {"stopped": True}

    def _asked(self, what, force):
        self.calls.append((what, force))
        if self.hung and not force:
            raise AccountingPrepareError("no answer")


class Probe:
    external = False

    def fresh_stats(self, port):
        return {"reachable": self.external}


@pytest.fixture
def mgr(tmp_path, store):
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text("{}")
    m, probe = Manager(), Probe()
    app = build_app(
        manager=m, ring=LogRing(), probe=probe, footprint_fn=lambda pid: {}, lifecycle_pool=ThreadPoolExecutor(1),
        proxy_pool=ThreadPoolExecutor(1), profiles=ProfileStore(str(tmp_path / "profiles.json")), schedules=store,
        console=True, console_cache_dir=str(tmp_path / "console"), write_token="secret",
    )
    c = TestClient(app, base_url="http://127.0.0.1:1901", client=("127.0.0.1", 50000))
    assert c.put("/profiles/p", json={"model": str(model), "port": 1919, "args": ["--x"]}).status_code == 200
    c.manager, c.probe = m, probe
    return c


def fire(mgr, clock, text):
    clock.t = ts(text)
    mgr.app.state.scheduler.tick()
    return [e["last"] and e["last"]["result"] for e in mgr.get("/schedules").json()["schedules"]]


def test_start_and_stop_through_the_manager(mgr, clock):
    day = {"days": [5, 6]}
    assert mgr.post("/schedules", json={"action": "start", "profile": "p", "time": "21:00", **day}).status_code == 200
    assert mgr.post("/schedules", json={"action": "stop", "time": "22:00", **day}).status_code == 200
    assert fire(mgr, clock, "2027-01-02T21:00") == ["started", None]
    assert mgr.manager.cfg[1:] == (1919, ["--x"]) and mgr.get("/engine/config").json()["profile"] == "p"
    assert fire(mgr, clock, "2027-01-02T22:00") == ["started", "stopped"] and mgr.manager.cfg is None
    # the next day someone started it by hand before the time, and stopped it before the other
    mgr.post("/profiles/p/start", json={})
    before = len(mgr.manager.calls)
    assert fire(mgr, clock, "2027-01-03T21:00")[0] == "already"
    mgr.manager.cfg = None
    assert fire(mgr, clock, "2027-01-03T22:00")[1] == "not_running"
    assert len(mgr.manager.calls) == before


def test_an_engine_that_does_not_answer_is_stopped_anyway(mgr, clock):
    mgr.post("/profiles/p/start", json={})
    mgr.manager.hung = True
    mgr.post("/schedules", json={"action": "stop", "time": "21:00", "days": [5]})
    assert fire(mgr, clock, "2027-01-02T21:00") == ["stopped"]
    assert mgr.manager.calls[-2:] == [("stop", False), ("stop", True)]


@pytest.mark.parametrize("action", ["start", "stop"])
def test_the_benchmark_and_foreign_servers_are_left_alone(mgr, clock, action):
    mgr.post("/schedules", json={"action": action, "profile": "p", "time": "21:00", "days": [5, 6]})
    mgr.app.state.tune.state = "running"
    assert fire(mgr, clock, "2027-01-02T21:00") == ["busy"]
    mgr.app.state.tune.state = "done"
    mgr.probe.external = True
    assert fire(mgr, clock, "2027-01-03T21:00") == ["external"]
    assert mgr.manager.calls == []


def test_renaming_a_profile_moves_its_schedule_and_deleting_it_fails_the_start(mgr, clock):
    model = mgr.get("/profiles").json()["profiles"][0]["model"]
    mgr.post("/schedules", json={"action": "start", "profile": "p", "time": "21:00", "days": [5]})
    mgr.put("/profiles/q", json={"model": model, "args": []})
    assert mgr.delete("/profiles/p?renamedTo=q").status_code == 200
    assert mgr.get("/schedules").json()["schedules"][0]["profile"] == "q"
    mgr.delete("/profiles/q")
    assert fire(mgr, clock, "2027-01-02T21:00") == ["failed"]
    assert mgr.get("/schedules").json()["schedules"][0]["last"]["detail"] == "no such profile"


def test_routes(mgr):
    assert mgr.post("/schedules", json={"action": "stop", "time": "25:00"}).status_code == 400
    assert mgr.put("/schedules/nope", json={"action": "stop", "time": "21:00"}).status_code == 404
    assert mgr.delete("/schedules/nope").status_code == 404
    other_pc = TestClient(mgr.app, base_url="http://192.168.0.2:1901", client=("192.168.0.3", 50000))
    assert other_pc.get("/schedules").status_code == 200
    assert other_pc.post("/schedules", json={"action": "stop", "time": "21:00"}).status_code == 403


def test_the_page_has_every_string_in_both_languages():
    import re
    from pathlib import Path

    import freetoken.webui

    static = Path(freetoken.webui.__file__).parent / "static"
    ja, en = (static / "i18n.js").read_text(encoding="utf-8").split("\n  en: {")
    used = set(re.findall(r'"(sch_\w*[a-z])"', (static / "schedule.js").read_text(encoding="utf-8")))
    used |= {f"sch_r_{r}" for r in ("started", "stopped", "already", "not_running", "missed", "busy", "external", "failed")}
    assert used and all(f"{k}:" in ja and f"{k}:" in en for k in used), [k for k in used if f"{k}:" not in ja or f"{k}:" not in en]
    assert json.dumps(sorted(re.findall(r"\b(sch_\w+):", ja))) == json.dumps(sorted(re.findall(r"\b(sch_\w+):", en)))

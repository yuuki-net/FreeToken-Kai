"""Timed starts and stops for ``ft mgr``: "start this profile at 08:00 on weekdays", "stop at 23:30".

One JSON file next to the profiles, and one thread that looks at the clock every few seconds. Times
are this host's local wall clock. An occurrence is claimed on disk before it is acted on, so a
manager that restarts in the same minute does not act twice; one that was not running (or a PC that
slept) catches up only within ``GRACE_S`` and otherwise records the occurrence as missed: a stop
meant for 02:00 must not hit whoever is using the server at 09:00.
stdlib only — the daemon must stay torch-free."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import date as Date
from datetime import datetime, timedelta
from typing import Callable

logger = logging.getLogger("freetoken.daemon")

GRACE_S = 600.0  # how late an occurrence may still be acted on
POLL_S = 5.0
ACTIONS = ("start", "stop")
_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def _at(day: Date, hhmm: str) -> float:
    return datetime(day.year, day.month, day.day, int(hhmm[:2]), int(hhmm[3:])).timestamp()


def _local(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%dT%H:%M")


def latest_due(entry: dict, now: float) -> float | None:
    """The newest occurrence at or before ``now``."""
    if not entry["days"]:
        ts = _at(Date.fromisoformat(entry["date"]), entry["time"])
        return ts if ts <= now else None
    today = Date.fromtimestamp(now)
    for back in range(8):
        day = today - timedelta(days=back)
        if day.weekday() in entry["days"] and (ts := _at(day, entry["time"])) <= now:
            return ts
    return None


def next_due(entry: dict, now: float) -> float | None:
    """The first occurrence after ``now``; None when there is none or the entry is off."""
    if not entry["enabled"]:
        return None
    if not entry["days"]:
        ts = _at(Date.fromisoformat(entry["date"]), entry["time"])
        return ts if ts > now else None
    today = Date.fromtimestamp(now)
    for ahead in range(8):
        day = today + timedelta(days=ahead)
        if day.weekday() in entry["days"] and (ts := _at(day, entry["time"])) > now:
            return ts
    return None


class ScheduleStore:
    """Entries ``{id, action, profile, time, days, date, enabled, handled, last}``. ``days`` are
    weekdays (Monday 0); empty means once, on ``date``. ``handled`` is the time up to which
    occurrences are dealt with."""

    def __init__(self, path: str, now: Callable[[], float] = time.time) -> None:
        self.path = path
        self.now = now
        self._lock = threading.Lock()

    def _load(self) -> list[dict]:
        try:
            with open(self.path, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (FileNotFoundError, ValueError):
            return []
        return doc.get("schedules", []) if isinstance(doc, dict) else []

    def _save(self, items: list[dict]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"schedules": items}, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def entries(self) -> list[dict]:
        with self._lock:
            return self._load()

    def view(self) -> dict:
        """What the console shows: entries in order of time of day, times as local wall clock."""
        now = self.now()
        out = []
        for e in sorted(self.entries(), key=lambda e: (e["time"], e["id"])):
            nxt = next_due(e, now)
            last = e.get("last")
            out.append({
                **{k: e[k] for k in ("id", "action", "profile", "time", "days", "date", "enabled")},
                "next": _local(nxt) if nxt is not None else None,
                "last": {**last, "due": _local(last["due"])} if last else None,
            })
        return {"schedules": out, "now": _local(now)}

    def put(self, entry_id: str | None, *, action: str, time: str, profile: str | None = None,
            days: list[int] | None = None, date: str | None = None, enabled: bool = True) -> dict:
        """Create (``entry_id`` None) or replace an entry. ``ValueError`` for a bad one, ``KeyError``
        for an unknown id. A one-time entry without a date takes the next time the clock shows ``time``."""
        if action not in ACTIONS:
            raise ValueError("action must be start or stop")
        if not _TIME.match(time or ""):
            raise ValueError("time must be HH:MM")
        if action == "start" and not profile:
            raise ValueError("a start needs a profile")
        days = sorted(set(days or []))
        if any(d not in range(7) for d in days):
            raise ValueError("days must be 0 (Monday) to 6 (Sunday)")
        now = self.now()
        if days:
            date = None
        else:
            if not date:
                today = Date.fromtimestamp(now)
                date = (today if _at(today, time) > now else today + timedelta(days=1)).isoformat()
            try:
                due = _at(Date.fromisoformat(date), time)
            except (ValueError, OverflowError, OSError):
                raise ValueError("date must be YYYY-MM-DD") from None
            if enabled and due <= now:
                raise ValueError("that time has already passed")
        entry = {
            "id": entry_id or uuid.uuid4().hex[:12], "action": action, "profile": profile if action == "start" else None,
            "time": time, "days": days, "date": date, "enabled": bool(enabled),
            "handled": now,  # an occurrence from before the edit is not caught up on
            "last": None,
        }
        with self._lock:
            items = self._load()
            if entry_id is None:
                items.append(entry)
            else:
                i = next((i for i, e in enumerate(items) if e["id"] == entry_id), None)
                if i is None:
                    raise KeyError(entry_id)
                entry["last"] = items[i].get("last")
                items[i] = entry
            self._save(items)
        return entry

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            items = self._load()
            kept = [e for e in items if e["id"] != entry_id]
            if len(kept) == len(items):
                return False
            self._save(kept)
        return True

    def rename_profile(self, old: str, new: str) -> None:
        with self._lock:
            items = self._load()
            hit = [e for e in items if e.get("profile") == old]
            for e in hit:
                e["profile"] = new
            if hit:
                self._save(items)

    def claim(self, now: float) -> list[tuple[dict, float]]:
        """Every occurrence due and not dealt with yet, marked as dealt with. Oldest first, and a
        stop before a start of the same minute, so that "stop, then start" ends with a server."""
        with self._lock:
            items = self._load()
            due = []
            for e in items:
                ts = latest_due(e, now) if e["enabled"] else None
                if ts is not None and ts > e["handled"]:
                    e["handled"] = ts
                    if not e["days"]:
                        e["enabled"] = False
                    due.append((dict(e), ts))
            if due:
                self._save(items)
        return sorted(due, key=lambda d: (d[1], d[0]["action"] == "start"))

    def record(self, entry_id: str, due: float, result: str, detail: str | None) -> None:
        with self._lock:
            items = self._load()
            for e in items:
                if e["id"] == entry_id:
                    e["last"] = {"due": due, "result": result, "detail": detail}
                    self._save(items)


class Scheduler:
    """``act(entry) -> (result, detail)`` does the work; it may raise, which is recorded as failed."""

    def __init__(self, store: ScheduleStore, act: Callable[[dict], tuple[str, str | None]],
                 emit: Callable[[str], None] = lambda text: None) -> None:
        self.store, self.act, self.emit = store, act, emit
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def tick(self) -> None:
        now = self.store.now()
        for entry, due in self.store.claim(now):
            # the clock again: the entry before this one may have taken a while
            if self.store.now() - due > GRACE_S:
                result, detail = "missed", None
            else:
                try:
                    result, detail = self.act(entry)
                except Exception as exc:  # noqa: BLE001 — one bad entry must not end the schedule
                    result, detail = "failed", str(getattr(exc, "detail", None) or exc)
            what = f"start {entry['profile']!r}" if entry["action"] == "start" else "stop"
            self.emit(f"schedule {entry['time']} {what}: {result}" + (f" ({detail})" if detail else ""))
            self.store.record(entry["id"], due, result, detail)

    def start(self) -> None:
        def _run() -> None:
            while not self._stop.is_set():
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    logger.exception("schedule check failed")
                self._stop.wait(POLL_S)

        self._thread = threading.Thread(target=_run, name="ft-mgr-schedule", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

"""Local-first persistent countdown timers and alarms with native notifications & chimes."""

from __future__ import annotations

import asyncio
import logging
import platform
import re
import sqlite3
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import RiskLevel

logger = logging.getLogger("jarvis.tools.timers")

_WORD_NUMBERS: Dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "forty five": 45,
    "fifty": 50,
    "sixty": 60,
}

_DURATION_PART_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|forty[-\s]five|"
    + "|".join(sorted(_WORD_NUMBERS.keys(), key=len, reverse=True))
    + r")\s*(?P<unit>hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
    re.IGNORECASE,
)

_ALARM_TIME_RE = re.compile(
    r"\b(?P<hour>\d{1,2})(?:[:.](?P<minute>\d{2}))?\s*(?P<ampm>a\.?m\.?|p\.?m\.?|am|pm)?\b",
    re.IGNORECASE,
)


def _word_or_num_to_float(token: str) -> Optional[float]:
    low = " ".join(token.lower().split())
    if low in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[low])
    try:
        return float(low)
    except ValueError:
        return None


def parse_duration_seconds(text: str) -> Optional[int]:
    """Parse spoken or typed durations such as 'two minutes', '1 hour 15 min', 'half an hour'."""
    low = f" {' '.join(text.lower().split())} "
    if " half an hour " in low or " half hour " in low:
        return 1800
    if " quarter of an hour " in low or " quarter hour " in low:
        return 900

    total = 0.0
    matched = False
    for m in _DURATION_PART_RE.finditer(low):
        val = _word_or_num_to_float(m.group("num"))
        if val is None or val <= 0:
            continue
        unit = m.group("unit").lower()
        if unit.startswith("h"):
            total += val * 3600.0
        elif unit.startswith("m"):
            total += val * 60.0
        else:
            total += val
        matched = True

    if not matched or total <= 0:
        return None
    return max(1, int(round(total)))


def format_duration_human(seconds: int) -> str:
    """Render duration seconds into concise human text (e.g., '2 minutes')."""
    secs = max(0, int(seconds))
    hours, rem = divmod(secs, 3600)
    minutes, rem_s = divmod(rem, 60)
    parts: List[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if rem_s or not parts:
        parts.append(f"{rem_s} second" + ("s" if rem_s != 1 else ""))
    return " ".join(parts)


def parse_alarm_datetime(text: str, *, now: Optional[datetime] = None) -> Optional[datetime]:
    """Parse spoken or typed alarm expressions ('11.30 pm', '7:00 AM', 'for this hour', 'next hour')."""
    ref = now or datetime.now()
    low = " ".join(text.lower().split())

    # "for this hour" / "at the top of the hour" / "next hour" -> next upcoming XX:00
    if re.search(r"\b(?:this\s+hour|top\s+of\s+(?:the\s+)?hour|next\s+hour|on\s+the\s+hour)\b", low):
        candidate = ref.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        return candidate

    matches = list(_ALARM_TIME_RE.finditer(low))
    if not matches:
        return None

    # Prefer a match carrying am/pm or :/. separator over plain numbers
    best = None
    for m in matches:
        if m.group("ampm") or (m.group("minute") is not None):
            best = m
            break
    if best is None:
        best = matches[0]

    hour = int(best.group("hour"))
    minute = int(best.group("minute") or 0)
    ampm_raw = (best.group("ampm") or "").replace(".", "").lower()

    if minute < 0 or minute > 59:
        return None

    if ampm_raw in ("am", "pm"):
        if hour < 1 or hour > 12:
            return None
        if ampm_raw == "am":
            hour24 = 0 if hour == 12 else hour
        else:
            hour24 = 12 if hour == 12 else hour + 12
        target = ref.replace(hour=hour24, minute=minute, second=0, microsecond=0)
        if target <= ref:
            target += timedelta(days=1)
        return target

    if hour < 0 or hour > 23:
        return None

    # Ambiguous 12h vs 24h without AM/PM: choose next upcoming occurrence
    target = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= ref:
        if 1 <= hour <= 11:
            alt_pm = ref.replace(hour=hour + 12, minute=minute, second=0, microsecond=0)
            if alt_pm > ref:
                return alt_pm
        target += timedelta(days=1)
    return target


@dataclass(frozen=True)
class TimerAlarmEntry:
    entry_id: str
    kind: Literal["timer", "alarm"]
    label: str
    trigger_epoch: float
    duration_seconds: int
    status: str
    created_at: str


AlertCallback = Callable[[TimerAlarmEntry], Optional[Awaitable[None]]]


def _notify_os_and_chime(entry: TimerAlarmEntry) -> None:
    """Deliver local macOS notification banner and audible chime."""
    if platform.system() != "Darwin":
        return
    title = "J.A.R.V.I.S. Alarm" if entry.kind == "alarm" else "J.A.R.V.I.S. Timer"
    msg = f"{entry.label} finished." if entry.kind == "timer" else f"Alarm: {entry.label}"
    safe_title = title.replace('"', "")
    safe_msg = msg.replace('"', "")
    try:
        subprocess.run(
            ["osascript", "-e", f'display notification "{safe_msg}" with title "{safe_title}" sound name "Glass"'],
            capture_output=True,
            timeout=4.0,
            check=False,
        )
    except Exception:
        pass
    sound = Path("/System/Library/Sounds/Glass.aiff")
    if sound.is_file():
        repeats = 3 if entry.kind == "alarm" else 2
        for _ in range(repeats):
            try:
                subprocess.run(["afplay", str(sound)], capture_output=True, timeout=4.0, check=False)
            except Exception:
                break


class TimerAlarmManager:
    """SQLite-backed timer & alarm scheduler that fires real OS notifications and callbacks."""

    def __init__(self, db_path: str | Path = "data/timers_alarms.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._tasks: Dict[str, asyncio.Task] = {}
        self._listeners: List[AlertCallback] = []
        self._lock = asyncio.Lock()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=5.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS timers_alarms (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    trigger_epoch REAL NOT NULL,
                    duration_seconds INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            con.commit()

    def subscribe(self, cb: AlertCallback) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def unsubscribe(self, cb: AlertCallback) -> None:
        if cb in self._listeners:
            self._listeners.remove(cb)

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> TimerAlarmEntry:
        return TimerAlarmEntry(
            entry_id=str(row["id"]),
            kind="alarm" if row["kind"] == "alarm" else "timer",
            label=str(row["label"]),
            trigger_epoch=float(row["trigger_epoch"]),
            duration_seconds=int(row["duration_seconds"]),
            status=str(row["status"]),
            created_at=str(row["created_at"]),
        )

    def _arm_task(self, entry: TimerAlarmEntry) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        existing = self._tasks.get(entry.entry_id)
        if existing is not None and not existing.done():
            return

        async def _wait_and_fire() -> None:
            delay = max(0.0, entry.trigger_epoch - time.time())
            try:
                await asyncio.sleep(delay)
                await self._fire(entry.entry_id)
            except asyncio.CancelledError:
                return

        self._tasks[entry.entry_id] = loop.create_task(
            _wait_and_fire(), name=f"jarvis-{entry.kind}-{entry.entry_id}"
        )

    async def restore_pending(self) -> int:
        """Re-arm any active timers/alarms persisted from an earlier session."""
        active = await self.list_entries(active_only=True)
        now = time.time()
        rearmed = 0
        for entry in active:
            if entry.trigger_epoch <= now:
                # Expired more than 10 minutes ago during shutdown -> mark missed rather than blasting late alarm
                if (now - entry.trigger_epoch) > 600.0:
                    await asyncio.to_thread(self._set_status, entry.entry_id, "missed")
                else:
                    self._arm_task(entry)
                    rearmed += 1
            else:
                self._arm_task(entry)
                rearmed += 1
        return rearmed

    def _set_status(self, entry_id: str, status: str) -> Optional[TimerAlarmEntry]:
        with self._connect() as con:
            row = con.execute("SELECT * FROM timers_alarms WHERE id = ?", (entry_id,)).fetchone()
            if row is None:
                return None
            con.execute("UPDATE timers_alarms SET status = ? WHERE id = ?", (status, entry_id))
            con.commit()
            updated = con.execute("SELECT * FROM timers_alarms WHERE id = ?", (entry_id,)).fetchone()
            return self._row_to_entry(updated) if updated is not None else None

    async def _fire(self, entry_id: str) -> None:
        self._tasks.pop(entry_id, None)
        entry = await asyncio.to_thread(self._mark_triggered_if_active, entry_id)
        if entry is None:
            return
        await asyncio.to_thread(_notify_os_and_chime, entry)
        for cb in list(self._listeners):
            try:
                res = cb(entry)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.debug("Timer/alarm listener error: %s", exc)

    def _mark_triggered_if_active(self, entry_id: str) -> Optional[TimerAlarmEntry]:
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM timers_alarms WHERE id = ? AND status = 'active'",
                (entry_id,),
            ).fetchone()
            if row is None:
                return None
            con.execute("UPDATE timers_alarms SET status = 'triggered' WHERE id = ?", (entry_id,))
            con.commit()
            updated = con.execute("SELECT * FROM timers_alarms WHERE id = ?", (entry_id,)).fetchone()
            return self._row_to_entry(updated) if updated is not None else None

    async def create_timer(self, duration_seconds: int, label: Optional[str] = None) -> TimerAlarmEntry:
        dur = max(1, int(duration_seconds))
        eid = f"tmr-{uuid.uuid4().hex[:8]}"
        now_dt = datetime.now()
        trigger_epoch = time.time() + dur
        clean_label = (label or f"{format_duration_human(dur)} timer").strip()
        entry = TimerAlarmEntry(
            entry_id=eid,
            kind="timer",
            label=clean_label,
            trigger_epoch=trigger_epoch,
            duration_seconds=dur,
            status="active",
            created_at=now_dt.isoformat(),
        )
        async with self._lock:
            await asyncio.to_thread(self._insert_entry, entry)
            self._arm_task(entry)
        return entry

    async def create_alarm(self, target_dt: datetime, label: Optional[str] = None) -> TimerAlarmEntry:
        eid = f"alm-{uuid.uuid4().hex[:8]}"
        now_dt = datetime.now()
        dur = max(1, int(round((target_dt - now_dt).total_seconds())))
        trigger_epoch = target_dt.timestamp()
        time_label = target_dt.strftime("%I:%M %p").lstrip("0")
        clean_label = (label or f"{time_label} alarm").strip()
        entry = TimerAlarmEntry(
            entry_id=eid,
            kind="alarm",
            label=clean_label,
            trigger_epoch=trigger_epoch,
            duration_seconds=dur,
            status="active",
            created_at=now_dt.isoformat(),
        )
        async with self._lock:
            await asyncio.to_thread(self._insert_entry, entry)
            self._arm_task(entry)
        return entry

    def _insert_entry(self, entry: TimerAlarmEntry) -> None:
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO timers_alarms (id, kind, label, trigger_epoch, duration_seconds, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.kind,
                    entry.label,
                    entry.trigger_epoch,
                    entry.duration_seconds,
                    entry.status,
                    entry.created_at,
                ),
            )
            con.commit()

    async def list_entries(self, *, active_only: bool = True) -> List[TimerAlarmEntry]:
        def _query() -> List[TimerAlarmEntry]:
            with self._connect() as con:
                sql = (
                    "SELECT * FROM timers_alarms WHERE status = 'active' ORDER BY trigger_epoch ASC"
                    if active_only
                    else "SELECT * FROM timers_alarms ORDER BY trigger_epoch DESC LIMIT 20"
                )
                return [self._row_to_entry(r) for r in con.execute(sql).fetchall()]

        return await asyncio.to_thread(_query)

    async def cancel_entries(
        self,
        *,
        target_id: Optional[str] = None,
        kind: Optional[Literal["timer", "alarm"]] = None,
    ) -> List[TimerAlarmEntry]:
        active = await self.list_entries(active_only=True)
        cancelled: List[TimerAlarmEntry] = []
        for entry in active:
            if target_id and target_id.lower() != "all":
                if entry.entry_id != target_id and target_id.lower() not in entry.label.lower():
                    continue
            elif kind and entry.kind != kind:
                continue

            task = self._tasks.pop(entry.entry_id, None)
            if task is not None and not task.done():
                task.cancel()
            updated = await asyncio.to_thread(self._set_status, entry.entry_id, "cancelled")
            if updated is not None:
                cancelled.append(updated)
            if target_id and target_id.lower() != "all" and cancelled:
                break
        return cancelled

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()


class TimerAlarmArgs(BaseModel):
    action: Literal["set_timer", "set_alarm", "list", "cancel"]
    duration_seconds: Optional[int] = Field(default=None, ge=1, le=86400 * 7)
    duration_text: Optional[str] = Field(default=None, max_length=100)
    alarm_time: Optional[str] = Field(default=None, max_length=100)
    label: Optional[str] = Field(default=None, max_length=120)
    target_id: Optional[str] = Field(default=None, max_length=64)
    kind: Optional[Literal["timer", "alarm"]] = None


def register_timer_alarm_tools(registry, manager: TimerAlarmManager) -> None:
    """Register local countdown timer and alarm tools backed by `TimerAlarmManager`."""

    async def _handle_timer_alarm(args: TimerAlarmArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "set_timer":
            dur = args.duration_seconds
            if dur is None and args.duration_text:
                dur = parse_duration_seconds(args.duration_text)
            if dur is None:
                return ToolResult(
                    success=False,
                    verified=False,
                    output="Please specify a valid duration for the timer (e.g., 2 minutes or 30 seconds).",
                    error="Invalid timer duration",
                )
            entry = await manager.create_timer(dur, label=args.label)
            due_str = datetime.fromtimestamp(entry.trigger_epoch).strftime("%I:%M:%S %p").lstrip("0")
            human_dur = format_duration_human(entry.duration_seconds)
            return ToolResult(
                success=True,
                verified=True,
                output=f"Timer '{entry.label}' set for {human_dur} (rings at {due_str}, ID {entry.entry_id}).",
                data={
                    "id": entry.entry_id,
                    "kind": "timer",
                    "duration_seconds": entry.duration_seconds,
                    "human_duration": human_dur,
                    "rings_at": due_str,
                    "label": entry.label,
                },
            )

        if args.action == "set_alarm":
            if not args.alarm_time:
                return ToolResult(
                    success=False,
                    verified=False,
                    output="Please specify a time for the alarm (e.g., '11:30 PM', '7:00 AM', or 'for this hour').",
                    error="Missing alarm_time",
                )
            target_dt = parse_alarm_datetime(args.alarm_time)
            if target_dt is None:
                return ToolResult(
                    success=False,
                    verified=False,
                    output=f"Could not understand alarm time '{args.alarm_time}'. Try a format like '11:30 PM' or 'for this hour'.",
                    error="Unrecognized alarm_time",
                )
            entry = await manager.create_alarm(target_dt, label=args.label)
            due_str = target_dt.strftime("%I:%M %p").lstrip("0")
            day_hint = "" if target_dt.date() == datetime.now().date() else f" tomorrow ({target_dt.strftime('%b %d')})"
            return ToolResult(
                success=True,
                verified=True,
                output=f"Alarm set for {due_str}{day_hint} (ID {entry.entry_id}).",
                data={
                    "id": entry.entry_id,
                    "kind": "alarm",
                    "alarm_time": due_str,
                    "day_hint": day_hint.strip(),
                    "label": entry.label,
                },
            )

        if args.action == "list":
            entries = await manager.list_entries(active_only=True)
            if not entries:
                return ToolResult(
                    success=True,
                    verified=True,
                    output="No active timers or alarms.",
                    data={"entries": []},
                )
            now = time.time()
            lines = []
            items = []
            for e in entries:
                rem = max(0, int(round(e.trigger_epoch - now)))
                due = datetime.fromtimestamp(e.trigger_epoch).strftime("%I:%M:%S %p").lstrip("0")
                lines.append(f"- [{e.entry_id}] {e.kind.title()}: {e.label} (in {format_duration_human(rem)}, at {due})")
                items.append(
                    {
                        "id": e.entry_id,
                        "kind": e.kind,
                        "label": e.label,
                        "remaining_seconds": rem,
                        "rings_at": due,
                    }
                )
            return ToolResult(
                success=True,
                verified=True,
                output="Active timers & alarms:\n" + "\n".join(lines),
                data={"entries": items},
            )

        if args.action == "cancel":
            cancelled = await manager.cancel_entries(target_id=args.target_id, kind=args.kind)
            if not cancelled:
                return ToolResult(
                    success=False,
                    verified=False,
                    output="No matching active timer or alarm found to cancel.",
                    error="Not found",
                )
            names = ", ".join(f"{c.label} ({c.entry_id})" for c in cancelled)
            return ToolResult(
                success=True,
                verified=True,
                output=f"Cancelled {len(cancelled)}: {names}.",
                data={"cancelled": [c.entry_id for c in cancelled]},
            )

        return ToolResult(success=False, verified=False, output="Unsupported timer/alarm action.")

    registry.register(
        ToolDefinition(
            name="manage_timer_alarm",
            description=(
                "Create, list, or cancel real local countdown timers and alarms with audible chimes and macOS notifications "
                "(e.g. set_timer for '2 minutes', set_alarm for '11:30 PM' or 'for this hour', list active timers/alarms, cancel)."
            ),
            parameters_model=TimerAlarmArgs,
            handler=_handle_timer_alarm,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )

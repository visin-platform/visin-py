"""Reports kept on disk until they can be sent.

A compute node often has no route to Visin at all, and a node that does can
lose it for an hour. Either way the run should train on and its reports should
arrive eventually, so they wait here, one JSON Lines file per run, and
``visin sync`` (or the run itself, once the server answers again) sends them.

Layout under the directory (``~/.visin`` unless ``VISIN_DIR`` says otherwise)::

    runs/<training_uuid>.jsonl            appended to while the run writes
    runs/<training_uuid>.<n>.sending      a batch a sync has claimed
    runs/<training_uuid>.<n>.sending.done line numbers of it already delivered
    runs/<training_uuid>.files/           copies of the files visualizations upload

A sync first renames the live file to a ``.sending`` batch. The rename is atomic,
so a run still appending simply starts a fresh ``.jsonl`` and nothing it writes
during the sync can be deleted with the batch. The ``.done`` file is what makes
an interrupted sync resume where it stopped rather than repeating a benchmark or
config, the two writes the server cannot recognise as repeats.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid as uuidlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import ApiError, ConfigurationError, VisinError
from .reports import KINDS, DeliveryContext, deliver, discard_staged
from .transport import HttpClient, worth_retrying_later

logger = logging.getLogger("visin")

RUNS = "runs"
# A run's UUID names its files, so it may not carry a path separator.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class SpoolFull(ConfigurationError):
    """A file was not kept: the run's waiting files already fill ``VISIN_SPOOL_MAX_BYTES``."""


class Spool:
    """One run's reports on disk.

    ``max_bytes`` bounds the files a run keeps while they wait to be sent (0: no bound). Reports themselves
    are never refused, only the copies of images and checkpoints: a run that keeps going offline for days
    must not fill the disk its training writes to. The first refusal is logged; :attr:`skipped` counts them.
    """

    def __init__(self, directory: Path | str, training_uuid: str, *, max_bytes: int = 0):
        if not training_uuid or not _SAFE_NAME.match(training_uuid):
            raise ConfigurationError(f"cannot keep reports for a run named {training_uuid!r} on disk")
        self.training_uuid = training_uuid
        self.root = Path(directory) / RUNS
        self.path = self.root / f"{training_uuid}.jsonl"
        self.files = self.root / f"{training_uuid}.files"
        self.max_bytes = max_bytes
        self.skipped = 0
        self._staged_bytes: int | None = None
        self._lock = threading.Lock()

    def append(self, op: Mapping[str, Any]) -> None:
        line = (json.dumps(op, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab+") as handle:
                # A process killed mid-write leaves a last line without its
                # newline. Appending straight after it would fuse this report
                # onto the torn one, and lose both.
                if handle.tell() > 0:
                    handle.seek(-1, os.SEEK_END)
                    if handle.read(1) != b"\n":
                        line = b"\n" + line
                handle.write(line)
                handle.flush()
                # A job killed right after this call should still find the line
                # on disk; one fsync per report is cheap at epoch frequency.
                os.fsync(handle.fileno())

    def stage(self, source: str | os.PathLike[str]) -> str:
        """Copy a file in, so the report no longer depends on the original.

        Scripts render each epoch's frames under the same file names, so by the
        time a queued upload runs, the original may already hold the next
        epoch's image. Returns the copy's name inside ``files``.
        """
        self._make_room(os.path.getsize(source))
        self.files.mkdir(parents=True, exist_ok=True)
        name = f"{uuidlib.uuid4().hex[:12]}-{os.path.basename(source)}"
        shutil.copyfile(source, self.files / name)
        return name

    def stage_bytes(self, data: bytes, filename: str) -> str:
        """Write ``data`` into ``files`` as a staged upload, like :meth:`stage`.

        For an image that exists only in memory. Returns the file's name inside ``files``.
        """
        self._make_room(len(data))
        self.files.mkdir(parents=True, exist_ok=True)
        name = f"{uuidlib.uuid4().hex[:12]}-{os.path.basename(filename)}"
        (self.files / name).write_bytes(data)
        return name

    def _make_room(self, size: int) -> None:
        """Count ``size`` against ``max_bytes``, or raise SpoolFull.

        The total is counted once and then kept as files are added. Sent files are deleted elsewhere, so
        the kept total only overstates; it is counted again from disk before anything is refused.
        """
        if not self.max_bytes:
            return
        with self._lock:
            if self._staged_bytes is None or self._staged_bytes + size > self.max_bytes:
                self._staged_bytes = self._bytes_on_disk()
            if self._staged_bytes + size > self.max_bytes:
                self.skipped += 1
                if self.skipped == 1:
                    logger.warning(
                        "visin: run %s already keeps %d MB of files waiting to be sent, the most "
                        "VISIN_SPOOL_MAX_BYTES allows; later images and checkpoints are not kept until "
                        "some are sent",
                        self.training_uuid,
                        self._staged_bytes // 1024**2,
                    )
                raise SpoolFull(f"not kept: {self.training_uuid}'s waiting files fill VISIN_SPOOL_MAX_BYTES")
            self._staged_bytes += size

    def _bytes_on_disk(self) -> int:
        if not self.files.is_dir():
            return 0
        return sum(entry.stat().st_size for entry in os.scandir(self.files) if entry.is_file())

    def batches(self) -> list[Path]:
        """Claimed batches left by an earlier, interrupted sync, oldest first."""
        if not self.root.exists():
            return []
        prefix, suffix = f"{self.training_uuid}.", ".sending"
        # The stamp between the two must be all digits: run "a" must not take
        # the batches of a run named "a.b".
        found = [
            path
            for path in self.root.glob(f"{prefix}*{suffix}")
            if path.name[len(prefix) : -len(suffix)].isdigit()
        ]
        return sorted(found, key=lambda path: int(path.name[len(prefix) : -len(suffix)]))

    def claim(self) -> Path | None:
        """Turn the live file into a batch for sending. None when it is empty."""
        with self._lock:
            if not self.path.exists():
                return None
            batch = self.root / f"{self.training_uuid}.{time.time_ns()}.sending"
            try:
                os.replace(self.path, batch)
            except FileNotFoundError:  # another sync took it first
                return None
            except OSError as exc:  # Windows: the run has it open this instant
                logger.info("visin: %s is busy, leaving it for the next sync: %s", self.path.name, exc)
                return None
            return batch

    def pending(self) -> bool:
        return self.path.exists() or bool(self.batches())

    def count(self) -> int:
        """Reports not yet delivered, across the live file and any batches."""
        total = _count_lines(self.path)
        for batch in self.batches():
            total += _count_lines(batch) - len(_read_done(batch))
        return total

    def tidy(self) -> None:
        """Remove the files directory once nothing in it is still needed."""
        with contextlib.suppress(OSError):
            self.files.rmdir()


def _count_lines(path: Path) -> int:
    try:
        with open(path, encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except FileNotFoundError:
        return 0


def _done_path(batch: Path) -> Path:
    return batch.with_name(batch.name + ".done")


def _read_done(batch: Path) -> set[int]:
    try:
        text = _done_path(batch).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    return {int(line) for line in text.split() if line.isdigit()}


def _mark_done(batch: Path, index: int) -> None:
    with open(_done_path(batch), "a", encoding="utf-8") as handle:
        handle.write(f"{index}\n")


@dataclass
class SyncResult:
    """What one run's sync achieved."""

    training_uuid: str
    sent: int = 0
    rejected: list[str] = field(default_factory=list)
    remaining: int = 0
    kept_rejected: int = field(default=0, repr=False)
    stopped: bool = field(default=False, repr=False)

    @property
    def complete(self) -> bool:
        return self.remaining == 0 and not self.rejected


class _Unreachable(Exception):
    pass


def sync_spool(
    client: HttpClient,
    spool: Spool,
    *,
    drop_rejected: bool = False,
    context: DeliveryContext | None = None,
) -> SyncResult:
    """Send one run's pending reports, oldest first.

    Stops at the first failure that means the server is unreachable or
    overloaded, leaving the rest for next time. A report the server refuses
    outright is listed in ``rejected``; it stays on disk to be retried, unless
    ``drop_rejected`` is set, since a refusal leaves nothing stored and
    retrying it is harmless.
    """
    result = SyncResult(spool.training_uuid)
    context = context or DeliveryContext()
    context.files = spool.files
    batches = spool.batches()
    fresh = spool.claim()
    if fresh is not None:
        batches.append(fresh)
    try:
        for batch in batches:
            _sync_batch(client, batch, context, result, drop_rejected)
    except _Unreachable:
        result.stopped = True
    # What is left on disk, less what the server refused: those are counted
    # as rejected, and "remaining" means waiting on the server.
    result.remaining = max(spool.count() - result.kept_rejected, 0)
    spool.tidy()
    return result


def _sync_batch(
    client: HttpClient,
    batch: Path,
    context: DeliveryContext,
    result: SyncResult,
    drop_rejected: bool,
) -> None:
    done = _read_done(batch)
    kept = False
    handled = 0
    while True:
        # Read again until nothing new appears: a writer that opened the live
        # file just before it was claimed finishes its line into this batch.
        lines = batch.read_text(encoding="utf-8").splitlines()
        if len(lines) == handled:
            break
        pending = [(index, lines[index]) for index in range(handled, len(lines))]
        handled = len(lines)
        kept = _send_lines(client, batch, pending, done, context, result, drop_rejected) or kept
    if kept:
        return
    batch.unlink()
    with contextlib.suppress(FileNotFoundError):
        _done_path(batch).unlink()


def _send_lines(
    client: HttpClient,
    batch: Path,
    pending: list[tuple[int, str]],
    done: set[int],
    context: DeliveryContext,
    result: SyncResult,
    drop_rejected: bool,
) -> bool:
    """Send one pass of a batch's lines. True if a refused report was kept."""
    kept = False
    position = 0
    while position < len(pending):
        index, line = pending[position]
        position += 1
        if index in done or not line.strip():
            continue
        try:
            op = json.loads(line)
            if not isinstance(op, dict) or op.get("op") not in KINDS:
                raise ValueError(f"not a report visin knows: {line[:80]}")
        except ValueError as exc:
            # A torn last line from a process killed mid-write, or a file from
            # a newer visin. Neither will ever send, so it is not kept.
            result.rejected.append(f"line {index + 1} of {batch.name}: {exc}")
            _mark_done(batch, index)
            continue
        indices = [index]
        if op["op"] == "samples":
            body = op.get("body")
            rows = body.get("samples") if isinstance(body, dict) else None
            if (
                isinstance(rows, list)
                and rows
                and all(isinstance(row, dict) and isinstance(row.get("id"), str) for row in rows)
                and len({row["id"] for row in rows}) == len(rows)
            ):
                ids = {row["id"] for row in rows}
                while position < len(pending):
                    next_index, next_line = pending[position]
                    if next_index in done or not next_line.strip():
                        break
                    try:
                        following = json.loads(next_line)
                    except ValueError:
                        break
                    if (
                        not isinstance(following, dict)
                        or following.get("op") != "samples"
                        or following.get("training_uuid") != op.get("training_uuid")
                    ):
                        break
                    following_body = following.get("body")
                    more = following_body.get("samples") if isinstance(following_body, dict) else None
                    if (
                        not isinstance(more, list)
                        or not more
                        or len(rows) + len(more) > 2000
                        or not all(isinstance(row, dict) and isinstance(row.get("id"), str) for row in more)
                    ):
                        break
                    more_ids = {row["id"] for row in more}
                    if len(more_ids) != len(more) or ids.intersection(more_ids):
                        break
                    rows = [*rows, *more]
                    ids.update(more_ids)
                    indices.append(next_index)
                    position += 1
                op = {**op, "body": {**op["body"], "samples": rows}}
        try:
            deliver(client, op, context)
        except VisinError as exc:
            if worth_retrying_later(exc):
                logger.info("visin: server unreachable, stopping sync: %s", exc)
                raise _Unreachable() from exc
            result.rejected.append(f"{op['op']}: {exc}")
            if op["op"] == "samples":
                # A completion or evaluation following this batch would freeze an incomplete run.
                result.kept_rejected += len(indices)
                raise _Unreachable() from exc
            if drop_rejected:
                _mark_done(batch, index)
                discard_staged(op, context)
            else:
                kept = True
                result.kept_rejected += 1
            if op["op"] == "create_run" and isinstance(exc, ApiError):
                # Nothing after a refused run can land: every later report
                # names a run the server does not have.
                raise _Unreachable() from exc
            continue
        for sent_index in indices:
            _mark_done(batch, sent_index)
        discard_staged(op, context)
        result.sent += len(indices)
    return kept


def pending_runs(directory: Path | str) -> list[str]:
    """Training UUIDs with reports waiting under ``directory``, oldest first."""
    root = Path(directory) / RUNS
    if not root.exists():
        return []
    seen: dict[str, float] = {}
    for path in root.iterdir():
        if path.name.endswith(".jsonl"):
            name = path.name[: -len(".jsonl")]
        elif path.name.endswith(".sending"):
            name = path.name.rsplit(".", 2)[0]
        else:
            continue
        try:
            mtime = path.stat().st_mtime
        except FileNotFoundError:
            continue
        seen[name] = min(mtime, seen.get(name, mtime))
    return sorted(seen, key=lambda name: seen[name])

"""Where detection events go.

* HttpSink   -> POST to Findora Memory (/memory/events), in a background thread,
               with retries + exponential back-off, so detection never stalls
               and nothing is lost if the memory server restarts.
* JsonlSink  -> local backup log (data/events.jsonl) + snapshot JPEGs.
* CallbackSink -> call a Python function (used when Kavya mounts everything in
               one FastAPI app).
"""

from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from .contracts import DetectionEvent

log = logging.getLogger("findora.sinks")


class EventSink:
    def emit(self, event: DetectionEvent) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def stats(self) -> dict:
        return {}

    def close(self, timeout: float = 3.0) -> None:
        pass


class CallbackSink(EventSink):
    def __init__(self, fn: Callable[[DetectionEvent], object]):
        self.fn = fn
        self.sent = 0
        self.failed = 0

    def emit(self, event: DetectionEvent) -> None:
        try:
            self.fn(event)
            self.sent += 1
        except Exception as exc:
            self.failed += 1
            log.error("callback sink failed: %s", exc)

    def stats(self) -> dict:
        return {"type": "callback", "sent": self.sent, "failed": self.failed}


class JsonlSink(EventSink):
    """Append events to a JSON-lines file; images are written next to it as .jpg files."""

    def __init__(self, path: str | Path, save_images: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.image_dir = self.path.parent / "snapshots"
        self.save_images = save_images
        self._lock = threading.Lock()
        self.written = 0

    def emit(self, event: DetectionEvent) -> None:
        data = event.model_dump(mode="json")
        for key, suffix in (("snapshot_jpeg_b64", "snapshot"), ("crop_jpeg_b64", "crop")):
            b64 = data.pop(key, None)
            if b64 and self.save_images:
                self.image_dir.mkdir(parents=True, exist_ok=True)
                p = self.image_dir / f"{event.event_id}_{suffix}.jpg"
                p.write_bytes(base64.b64decode(b64))
                data[f"{suffix}_file"] = str(p.relative_to(self.path.parent))
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            self.written += 1

    def stats(self) -> dict:
        return {"type": "jsonl", "path": str(self.path), "written": self.written}


class HttpSink(EventSink):
    def __init__(
        self,
        url: str,
        api_key: Optional[str] = None,
        max_queue: int = 500,
        timeout: float = 10.0,
        client=None,
    ):
        import httpx

        self.url = url
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["X-API-Key"] = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._q: "queue.Queue[DetectionEvent]" = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self.sent = 0
        self.failed_attempts = 0
        self.dropped = 0
        self.last_error: Optional[str] = None
        self.recent: deque = deque(maxlen=20)
        self._thread = threading.Thread(target=self._run, name="findora-http-sink", daemon=True)
        self._thread.start()

    def emit(self, event: DetectionEvent) -> None:
        try:
            self._q.put_nowait(event)
        except queue.Full:  # keep the newest events: drop the oldest one
            try:
                self._q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self._q.put_nowait(event)

    def _post(self, event: DetectionEvent) -> bool:
        try:
            r = self._client.post(self.url, content=event.model_dump_json(), headers=self.headers)
            if r.status_code < 300:
                return True
            if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                # The server rejected the event itself — retrying will not help.
                self.last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                log.error("memory server rejected event %s: %s", event.event_id, self.last_error)
                self.dropped += 1
                return True
            self.last_error = f"HTTP {r.status_code}"
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
        return False

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                event = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            while not self._stop.is_set():
                if self._post(event):
                    self.sent += 1
                    self.recent.append(event.event_id)
                    backoff = 1.0
                    break
                self.failed_attempts += 1
                if self.failed_attempts in (1, 10) or self.failed_attempts % 50 == 0:
                    log.warning("memory server not reachable (%s) — will keep retrying", self.last_error)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)

    def stats(self) -> dict:
        return {
            "type": "http",
            "url": self.url,
            "sent": self.sent,
            "pending": self._q.qsize(),
            "failed_attempts": self.failed_attempts,
            "dropped": self.dropped,
            "last_error": self.last_error,
        }

    def flush(self, timeout: float = 5.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self._q.empty():
                return True
            time.sleep(0.05)
        return self._q.empty()

    def close(self, timeout: float = 3.0) -> None:
        self.flush(timeout)
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self._client.close()
        except Exception:  # pragma: no cover
            pass


class MultiSink(EventSink):
    def __init__(self, sinks: list[EventSink]):
        self.sinks = sinks

    def emit(self, event: DetectionEvent) -> None:
        for s in self.sinks:
            try:
                s.emit(event)
            except Exception as exc:  # one broken sink must never break the others
                log.error("sink %s failed: %s", type(s).__name__, exc)

    def stats(self) -> dict:
        return {"sinks": [s.stats() for s in self.sinks]}

    def close(self, timeout: float = 3.0) -> None:
        for s in self.sinks:
            s.close(timeout)

"""Video input: laptop webcam, phone camera over Wi-Fi, RTSP or a video file.

Phone camera options (phone and laptop on the same Wi-Fi):
  * Android  — "IP Webcam" app  -> source = http://<phone-ip>:8080/video
  * Android/iPhone — "DroidCam" -> source = http://<phone-ip>:4747/video
  * iPhone + Mac — Continuity Camera shows up as a normal webcam index (1, 2 ...)
  * Browser  — open the Findora Vision web console on the phone (no app needed)

For live sources a background thread always keeps only the *latest* frame, so
a slow CPU gives a lower FPS but never a growing delay.
"""

from __future__ import annotations

import logging
import platform
import threading
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

log = logging.getLogger("findora.sources")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}


def is_file_source(source: Union[int, str]) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in VIDEO_EXTS and Path(source).exists()


def _rotate(frame: np.ndarray, rotate: int) -> np.ndarray:
    if rotate == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotate == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotate == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class VideoSource:
    def __init__(self, source: Union[int, str], width: int = 1280, height: int = 720, flip: bool = False, rotate: int = 0):
        self.source = source
        self.width, self.height = width, height
        self.flip, self.rotate = flip, rotate
        self.is_file = is_file_source(source)
        self.is_network = isinstance(source, str) and source.split(":")[0].lower() in ("http", "https", "rtsp", "rtmp")
        self.cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_time = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.fps = 0.0
        self.file_fps = 0.0
        self.frame_count = 0

    # ------------------------------------------------------------------
    def _open(self) -> cv2.VideoCapture:
        if isinstance(self.source, int) and platform.system() == "Windows":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)  # opens much faster than MSMF on Windows
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # pragma: no cover
            pass
        return cap

    def start(self) -> "VideoSource":
        self.cap = self._open()
        if not self.cap.isOpened():
            hint = ""
            if isinstance(self.source, int):
                hint = " — is another app (Zoom/Teams/browser) using the camera? Try --source 1"
            elif self.is_network:
                hint = " — check the phone app is running, both devices are on the same Wi-Fi and the URL is right"
            raise RuntimeError(f"Could not open video source {self.source!r}{hint}")
        if self.is_file:
            self.file_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        else:
            self._thread = threading.Thread(target=self._reader, name="findora-camera", daemon=True)
            self._thread.start()
        return self

    def _post(self, frame: np.ndarray) -> np.ndarray:
        if self.flip:
            frame = cv2.flip(frame, 1)
        return _rotate(frame, self.rotate)

    def _reader(self) -> None:
        last, failures = time.time(), 0
        while not self._stop.is_set():
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if not ok or frame is None:
                failures += 1
                if failures >= 30:  # stream dropped: reconnect with a pause
                    log.warning("video source %r lost — reconnecting", self.source)
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self._stop.wait(1.0)
                    self.cap = self._open()
                    failures = 0
                else:
                    self._stop.wait(0.02)
                continue
            failures = 0
            now = time.time()
            dt = now - last
            last = now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
            with self._lock:
                self._frame = frame
                self._frame_time = now
                self._seq += 1

    def read(self, timeout: float = 5.0) -> tuple[bool, Optional[np.ndarray], float]:
        """Returns (ok, frame, timestamp_seconds). For files the timestamp is the video time."""
        if self.cap is None:
            raise RuntimeError("call start() first")
        if self.is_file:
            ok, frame = self.cap.read()
            if not ok:
                return False, None, 0.0
            pos_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            return True, self._post(frame), pos_ms / 1000.0
        end = time.time() + timeout
        seen = getattr(self, "_last_read_seq", 0)
        while time.time() < end:
            with self._lock:
                if self._frame is not None and self._seq != seen:
                    self._last_read_seq = self._seq
                    return True, self._post(self._frame), self._frame_time
            time.sleep(0.003)
        return False, None, 0.0

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()

    def __enter__(self) -> "VideoSource":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

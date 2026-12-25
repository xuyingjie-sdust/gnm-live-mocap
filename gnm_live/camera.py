"""Zero-backlog threaded webcam capture (avoids DirectShow frame queue latency on Windows)."""

from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


class ZeroLagCamera:
  """Background capture thread exposing only the freshest webcam frame."""

  def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
    self.index = int(index)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    self.cap = cv2.VideoCapture(self.index, backend)
    if not self.cap.isOpened():
      raise RuntimeError(
          f"Cannot open camera index={self.index}. Check that no other app is locking the webcam."
      )
    if sys.platform == "win32":
      self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    self.cap.set(cv2.CAP_PROP_FPS, int(fps))
    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    self.actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    self.actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    self._lock = threading.Lock()
    self._latest_frame: np.ndarray | None = None
    self._latest_ts: float = 0.0
    self._seq: int = 0
    self._running = True
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()

  def _loop(self) -> None:
    while self._running:
      ok, frame = self.cap.read()
      if ok and frame is not None:
        now = time.perf_counter()
        with self._lock:
          self._latest_frame = frame
          self._latest_ts = now
          self._seq += 1
      else:
        time.sleep(0.002)

  def read_latest(self, last_seq: int, timeout: float = 1.0) -> tuple[np.ndarray | None, float, int]:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
      with self._lock:
        if self._latest_frame is not None and self._seq != last_seq:
          return self._latest_frame.copy(), self._latest_ts, self._seq
      time.sleep(0.001)
    return None, 0.0, last_seq

  def close(self) -> None:
    self._running = False
    if self._thread.is_alive():
      self._thread.join(timeout=1.0)
    self.cap.release()

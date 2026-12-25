"""Unified real-time capture -> track -> smooth -> VMC / iFacialMocap broadcast engine."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from gnm_live.camera import ZeroLagCamera
from gnm_live.openxr_to_arkit import ARKIT_52_NAMES
from gnm_live.protocols import IFacialMocapSender, VMCSender
from gnm_live.tracker import create_tracker


@dataclass
class EngineConfig:
  mode: str = "auto"              # "auto" | "gnm_cuda" | "gnm_webgpu" | "mediapipe_cpu" | "gnm_cpu"
  camera_index: int = 0
  width: int = 640
  height: int = 480
  fps: int = 30
  mirror: bool = True
  roi_refresh: int = 2
  # Output protocols
  vmc_enabled: bool = True
  vmc_host: str = "127.0.0.1"
  vmc_port: int = 39539
  vmc_vrm_presets: bool = True
  ifm_enabled: bool = True
  ifm_host: str = "127.0.0.1"
  ifm_port: int = 49983
  # Tuning
  smoothing: float = 0.25         # 0.0 = raw, 0.8 = heavy smoothing
  head_gain: float = 1.10
  mouth_gain: float = 1.05
  brow_gain: float = 1.00
  eye_gain: float = 1.00


@dataclass
class EngineSnapshot:
  running: bool = False
  status: str = "Idle"
  mode: str = "auto"
  backend_label: str = ""
  fps: float = 0.0
  infer_ms: float = 0.0
  detected: bool = False
  arkit52: dict[str, float] = field(default_factory=dict)
  head_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
  preview_bgr: np.ndarray | None = None
  packets_sent: int = 0


class LiveMocapEngine:
  """Thread-safe real-time mocap engine consumable by both GUI and CLI."""

  def __init__(self, cfg: EngineConfig):
    self.cfg = cfg
    self._lock = threading.Lock()
    self._stop_evt = threading.Event()
    self._recenter_evt = threading.Event()
    self._thread: threading.Thread | None = None
    self._snapshot = EngineSnapshot(mode=cfg.mode)
    self._error: str | None = None

  def start(self) -> None:
    if self._thread is not None and self._thread.is_alive():
      return
    self._stop_evt.clear()
    self._error = None
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def stop(self) -> None:
    self._stop_evt.set()
    if self._thread is not None and self._thread.is_alive():
      self._thread.join(timeout=3.0)
    self._thread = None

  def recenter(self) -> None:
    self._recenter_evt.set()

  def update_live_params(self, **kwargs) -> None:
    with self._lock:
      for k, v in kwargs.items():
        if hasattr(self.cfg, k):
          setattr(self.cfg, k, v)

  def get_snapshot(self) -> tuple[EngineSnapshot, str | None]:
    with self._lock:
      snap = EngineSnapshot(
          running=self._snapshot.running,
          status=self._snapshot.status,
          mode=self._snapshot.mode,
          backend_label=self._snapshot.backend_label,
          fps=self._snapshot.fps,
          infer_ms=self._snapshot.infer_ms,
          detected=self._snapshot.detected,
          arkit52=dict(self._snapshot.arkit52),
          head_euler_deg=self._snapshot.head_euler_deg,
          preview_bgr=self._snapshot.preview_bgr,
          packets_sent=self._snapshot.packets_sent,
      )
      return snap, self._error

  def _set_status(self, text: str, running: bool = True) -> None:
    with self._lock:
      self._snapshot.status = text
      self._snapshot.running = running

  def _run(self) -> None:
    cam: ZeroLagCamera | None = None
    tracker = None
    vmc: VMCSender | None = None
    ifm: IFacialMocapSender | None = None

    try:
      with self._lock:
        mode = self.cfg.mode
        cam_idx = self.cfg.camera_index
        w, h, fps = self.cfg.width, self.cfg.height, self.cfg.fps
        roi_ref = self.cfg.roi_refresh

      self._set_status(f"Loading {mode.upper()} backend...", running=True)
      tracker, resolved_mode, backend_label = create_tracker(mode=mode, roi_refresh_interval=roi_ref)
      with self._lock:
        self._snapshot.mode = resolved_mode
        self._snapshot.backend_label = backend_label
      mode = resolved_mode

      self._set_status(f"Opening camera #{cam_idx}...", running=True)
      cam = ZeroLagCamera(index=cam_idx, width=w, height=h, fps=fps)

      vmc = VMCSender(self.cfg.vmc_host, self.cfg.vmc_port, send_vrm_presets=self.cfg.vmc_vrm_presets)
      ifm = IFacialMocapSender(self.cfg.ifm_host, self.cfg.ifm_port)

      self._set_status("LIVE", running=True)
      head_zero: np.ndarray | None = None
      smooth_head = np.zeros(3, dtype=np.float64)
      smooth_eye = np.zeros(2, dtype=np.float64)
      smooth_ak: dict[str, float] = {k: 0.0 for k in ARKIT_52_NAMES}

      last_seq = -1
      t_prev = time.perf_counter()
      ema_fps = float(fps)
      ema_ms = 12.0
      sent_cnt = 0

      while not self._stop_evt.is_set():
        frame, _ts, seq = cam.read_latest(last_seq, timeout=0.5)
        if frame is None:
          continue
        last_seq = seq

        with self._lock:
          mirror = self.cfg.mirror
          smoothing = float(self.cfg.smoothing)
          head_gain = float(self.cfg.head_gain)
          mouth_gain = float(self.cfg.mouth_gain)
          brow_gain = float(self.cfg.brow_gain)
          eye_gain = float(self.cfg.eye_gain)
          vmc_on = bool(self.cfg.vmc_enabled)
          ifm_on = bool(self.cfg.ifm_enabled)
          vmc_hp = (self.cfg.vmc_host, int(self.cfg.vmc_port))
          ifm_hp = (self.cfg.ifm_host, int(self.cfg.ifm_port))

        if (vmc.host, vmc.port) != vmc_hp:
          vmc.set_target(*vmc_hp)
        if (ifm.host, ifm.port) != ifm_hp:
          ifm.set_target(*ifm_hp)

        if self._recenter_evt.is_set():
          self._recenter_evt.clear()
          head_zero = None
          tracker.recenter_eyes()

        if mirror:
          frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        ts_ms = int(t0 * 1000)
        res = tracker.process(
            rgb, ts_ms, mouth_gain=mouth_gain, brow_gain=brow_gain, eye_gain=eye_gain
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        now = time.perf_counter()
        ema_fps = 0.85 * ema_fps + 0.15 * (1.0 / max(1e-4, now - t_prev))
        ema_ms = 0.85 * ema_ms + 0.15 * infer_ms
        t_prev = now

        alpha = max(0.10, min(1.0, 1.0 - smoothing))
        if res.detected:
          h_arr = np.asarray(res.head_euler_rad, dtype=np.float64)
          if head_zero is None:
            head_zero = h_arr.copy()
          h_rel = (h_arr - head_zero) * head_gain
          smooth_head = smooth_head + alpha * (h_rel - smooth_head)
          e_arr = np.asarray(res.eye_euler_rad, dtype=np.float64)
          smooth_eye = smooth_eye + alpha * (e_arr - smooth_eye)
          for k in ARKIT_52_NAMES:
            target_v = res.arkit52.get(k, 0.0)
            smooth_ak[k] = smooth_ak[k] + alpha * (target_v - smooth_ak[k])

          h_tuple = (float(smooth_head[0]), float(smooth_head[1]), float(smooth_head[2]))
          e_tuple = (float(smooth_eye[0]), float(smooth_eye[1]))
          if vmc_on:
            vmc.send_frame(smooth_ak, h_tuple, e_tuple)
          if ifm_on:
            ifm.send_frame(smooth_ak, h_tuple, e_tuple)
          if vmc_on or ifm_on:
            sent_cnt += 1

        # Draw clean lightweight face ROI box on preview
        vis = frame.copy()
        if res.face_box_xywh is not None:
          bx, by, bw, bh = res.face_box_xywh
          cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (95, 225, 145), 2, cv2.LINE_AA)

        with self._lock:
          self._snapshot.running = True
          self._snapshot.mode = mode
          self._snapshot.fps = round(ema_fps, 1)
          self._snapshot.infer_ms = round(ema_ms, 1)
          self._snapshot.detected = res.detected
          self._snapshot.arkit52 = dict(smooth_ak) if res.detected else {}
          self._snapshot.head_euler_deg = tuple(
              round(float(np.degrees(x)), 1) for x in smooth_head
          )
          self._snapshot.preview_bgr = vis
          self._snapshot.packets_sent = sent_cnt
    except Exception as exc:
      with self._lock:
        self._error = str(exc)
        self._snapshot.status = f"Error: {exc}"
        self._snapshot.running = False
    finally:
      if cam is not None:
        cam.close()
      if tracker is not None:
        tracker.close()
      if vmc is not None:
        vmc.close()
      if ifm is not None:
        ifm.close()
      with self._lock:
        self._snapshot.running = False
        if self._error is None:
          self._snapshot.status = "Stopped"

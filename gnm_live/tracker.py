"""Real-time facial trackers: Google GNM (GPU/CPU, 68-dim OpenXR) & MediaPipe fallback (52-dim ARKit)."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gnm_live.gpu_bootstrap import bootstrap_windows_gpu
from gnm_live.openxr_to_arkit import ARKIT_52_NAMES, openxr_to_arkit52

MP_FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def ensure_mediapipe_face_model(cache_dir: Path | None = None) -> Path:
  """Locate or download MediaPipe's lightweight 3.7 MB face_landmarker.task."""
  if cache_dir is None:
    cache_dir = Path.home() / ".cache" / "gnm-live-mocap" / "models"
  cache_dir.mkdir(parents=True, exist_ok=True)
  dst = cache_dir / "face_landmarker.task"
  if dst.is_file() and dst.stat().st_size > 1_000_000:
    return dst

  # Check common local workspace locations first before downloading
  pkg_root = Path(__file__).resolve().parent.parent
  local_candidates = [
      pkg_root / "models" / "face_landmarker.task",
      pkg_root.parent / "models" / "face_landmarker.task",
  ]
  for cand in local_candidates:
    if cand.is_file() and cand.stat().st_size > 1_000_000:
      return cand

  print(f"[GNM-Live] Downloading MediaPipe face_landmarker.task -> {dst} ...", flush=True)
  urllib.request.urlretrieve(MP_FACE_TASK_URL, str(dst))
  return dst


@dataclass
class FaceFrameResult:
  detected: bool
  arkit52: dict[str, float]
  head_euler_rad: tuple[float, float, float]
  eye_euler_rad: tuple[float, float]
  face_box_xywh: tuple[int, int, int, int] | None = None


class GNMFaceTracker:
  """Google GNM (GMR vit_large, FP32) tracker with automatic Windows WebGPU acceleration."""

  def __init__(
      self,
      accelerator: str = "gpu",
      roi_refresh_interval: int = 2,
      face_model_path: Path | None = None,
  ):
    self.accelerator = accelerator
    self.dll_loaded: str | None = None
    if accelerator == "gpu":
      self.dll_loaded = bootstrap_windows_gpu()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors.backends import tflite as tflite_backend
    from gnm.prediction.predictors.core import camera
    from gnm.prediction.predictors.core import rectangle
    from gnm.shape import gnm_numpy
    from gnm.shape.conversion.openxr import openxr_conversion
    from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (
        animation_signal_postprocessor,
    )

    mp_path = face_model_path or ensure_mediapipe_face_model()
    self._mp = mp
    self._rect_cls = rectangle.Rectangle
    self._mp_lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(mp_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
        )
    )
    self._mp_ts = 0

    # CRITICAL: enforce_f32=True prevents FP16 overflow on ViT-Large WebGPU (D3D12)
    backend_opts = tflite_backend.TFLiteOptions(
        accelerator=accelerator,
        enforce_f32=(accelerator == "gpu"),
    )
    self._gmr = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
        backend_options=backend_opts,
    )
    self._camera_mod = camera
    self._conv = openxr_conversion.OpenXRConversion.from_remote(gnm_numpy.GNMMajorVersion.V4)
    ox_gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.OPENXR_HEAD,
    )
    self._ox_names = [str(n) for n in ox_gnm.expression_names]
    self._postprocessors = [
        animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
        animation_signal_postprocessor.TonguePostprocessor(),
        animation_signal_postprocessor.EyeWinkPostprocessor(),
    ]
    self._R_flip = np.diag([1.0, -1.0, -1.0])
    self._roi_refresh = max(1, int(roi_refresh_interval))
    self._step = 0
    self._last_box = None
    self._last_xywh: tuple[int, int, int, int] | None = None
    self._eye_zero: np.ndarray | None = None

  def recenter_eyes(self) -> None:
    self._eye_zero = None

  def _detect_face_box(self, rgb_frame: np.ndarray, ts_ms: int):
    h, w = rgb_frame.shape[:2]
    if ts_ms <= self._mp_ts:
      ts_ms = self._mp_ts + 1
    self._mp_ts = ts_ms
    res = self._mp_lm.detect_for_video(
        self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame), ts_ms
    )
    if not res.face_landmarks:
      return None, None
    pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
    xy_min, xy_max = pts.min(axis=0), pts.max(axis=0)
    sz = xy_max - xy_min
    if sz[0] < 24 or sz[1] < 24:
      return None, None
    pad_x, pad_top, pad_bot = sz[0] * 0.12, sz[1] * 0.20, sz[1] * 0.08
    x0 = float(xy_min[0] - pad_x)
    y0 = float(xy_min[1] - pad_top)
    bw = float(sz[0] + 2.0 * pad_x)
    bh = float(sz[1] + pad_top + pad_bot)
    rect = self._rect_cls(
        top_left=np.array([x0, y0], dtype=np.float32),
        size=np.array([bw, bh], dtype=np.float32),
    )
    return rect, (int(x0), int(y0), int(bw), int(bh))

  def process(
      self,
      rgb_frame: np.ndarray,
      ts_ms: int,
      mouth_gain: float = 1.0,
      brow_gain: float = 1.0,
      eye_gain: float = 1.0,
  ) -> FaceFrameResult:
    h, w = rgb_frame.shape[:2]
    if self._last_box is None or (self._step % self._roi_refresh == 0):
      box, xywh = self._detect_face_box(rgb_frame, ts_ms)
      if box is None:
        self._last_box = None
        self._last_xywh = None
        return FaceFrameResult(False, {}, (0.0, 0.0, 0.0), (0.0, 0.0), None)
      self._last_box = box
      self._last_xywh = xywh
    self._step += 1

    roi = self._gmr.roi_from_box(self._last_box)
    intr = self._camera_mod.PinholeIntrinsics.from_image_sizes([(w, h)])
    pred = self._gmr.predict_from_rois([rgb_frame], [roi], camera_to_image=intr.crop([roi]))

    # Canonical rotation composition avoids ±pi axis-angle branch-cut flips
    rot = np.asarray(pred.rotations[0], dtype=np.float64)
    R_tot = (
        self._R_flip
        @ Rotation.from_rotvec(rot[0]).as_matrix()
        @ Rotation.from_rotvec(rot[1]).as_matrix()
    )
    hx, hy, hz = Rotation.from_matrix(R_tot).as_euler("xyz", degrees=False).tolist()

    el = Rotation.from_rotvec(rot[2]).as_euler("xyz", degrees=False)
    er = Rotation.from_rotvec(rot[3]).as_euler("xyz", degrees=False)
    eye_raw = 0.5 * (el + er)
    if self._eye_zero is None:
      self._eye_zero = eye_raw.copy()
    eye_rel = eye_raw - self._eye_zero

    ox = np.asarray(
        self._conv.pca_to_openxr(np.asarray(pred.expression[0], dtype=np.float32)),
        dtype=np.float32,
    )
    for pp in self._postprocessors:
      ox = np.asarray(pp.postprocess(ox), dtype=np.float32)
    ox_dict = {self._ox_names[i]: float(ox[i]) for i in range(len(self._ox_names))}
    ak = openxr_to_arkit52(ox_dict, mouth_gain=mouth_gain, brow_gain=brow_gain, eye_gain=eye_gain)
    return FaceFrameResult(
        detected=True,
        arkit52=ak,
        head_euler_rad=(float(hx), float(hy), float(hz)),
        eye_euler_rad=(float(eye_rel[0]), float(eye_rel[1])),
        face_box_xywh=self._last_xywh,
    )

  def close(self) -> None:
    self._mp_lm.close()
    if hasattr(self._gmr, "close"):
      self._gmr.close()


class MediaPipeFaceTracker:
  """Ultra-fast 30+ FPS CPU fallback using MediaPipe FaceLandmarker (52-dim ARKit)."""

  def __init__(self, face_model_path: Path | None = None):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    mp_path = face_model_path or ensure_mediapipe_face_model()
    self._mp = mp
    self._lm = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(mp_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
    )
    self._last_ts_ms = 0

  def recenter_eyes(self) -> None:
    pass

  def process(
      self,
      rgb_frame: np.ndarray,
      ts_ms: int,
      mouth_gain: float = 1.0,
      brow_gain: float = 1.0,
      eye_gain: float = 1.0,
  ) -> FaceFrameResult:
    h, w = rgb_frame.shape[:2]
    if ts_ms <= self._last_ts_ms:
      ts_ms = self._last_ts_ms + 1
    self._last_ts_ms = ts_ms
    res = self._lm.detect_for_video(
        self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame), ts_ms
    )
    if not res.face_blendshapes or not res.facial_transformation_matrixes:
      return FaceFrameResult(False, {}, (0.0, 0.0, 0.0), (0.0, 0.0), None)

    raw = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
    ak: dict[str, float] = {}
    for k in ARKIT_52_NAMES:
      v = raw.get(k, 0.0)
      if k.startswith(("jaw", "mouth", "cheekPuff", "tongue")):
        v *= mouth_gain
      elif k.startswith(("brow", "nose")):
        v *= brow_gain
      else:
        v *= eye_gain
      ak[k] = max(0.0, min(1.0, v))

    R = np.asarray(res.facial_transformation_matrixes[0][:3, :3], dtype=np.float64)
    hx, hy, hz = Rotation.from_matrix(R).as_euler("xyz", degrees=False).tolist()

    look_up = 0.5 * (ak["eyeLookUpLeft"] + ak["eyeLookUpRight"])
    look_dn = 0.5 * (ak["eyeLookDownLeft"] + ak["eyeLookDownRight"])
    look_l = 0.5 * (ak["eyeLookOutLeft"] + ak["eyeLookInRight"])
    look_r = 0.5 * (ak["eyeLookInLeft"] + ak["eyeLookOutRight"])
    eye_p = math.radians(14.0) * (look_dn - look_up)
    eye_y = math.radians(18.0) * (look_l - look_r)

    xywh = None
    if res.face_landmarks:
      pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], dtype=np.float32)
      mn, mx = pts.min(axis=0), pts.max(axis=0)
      xywh = (int(mn[0]), int(mn[1]), int(mx[0] - mn[0]), int(mx[1] - mn[1]))

    return FaceFrameResult(True, ak, (float(hx), float(hy), float(hz)), (eye_p, eye_y), xywh)

  def close(self) -> None:
    self._lm.close()

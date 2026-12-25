"""Cross-platform hardware detection & automatic backend tiering.

Supports every user out of the box with zero manual configuration:
  - Tier 1 (`gnm_cuda`):      NVIDIA CUDA GPU -> Native PyTorch BF16 + Fused SDPA + CUDAGraph
                              (~8.3 ms / 120 FPS on RTX 5070, 6.6x faster, ~930 MB VRAM)
  - Tier 2 (`gnm_webgpu`):    AMD Radeon / Intel Arc / Intel Iris / Apple Metal -> LiteRT WebGPU (FP32)
  - Tier 3 (`mediapipe_cpu`): No discrete GPU / Thin & Light Laptop -> MediaPipe CPU (~5 ms, 30+ FPS, <80 MB RAM)
  - Tier 4 (`gnm_cpu`):       CPU-only Google GNM (XNNPACK) -> ideal for offline 1-Photo -> 3D Head (.obj)
"""

from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import dataclass, field


ALL_MODES = ("auto", "gnm_cuda", "gnm_webgpu", "mediapipe_cpu", "gnm_cpu")
MODE_ALIASES = {
    "gnm_gpu": "auto_gpu",       # Prefer CUDA BF16 on NVIDIA, WebGPU on AMD/Intel/Apple
    "mediapipe": "mediapipe_cpu",
}


@dataclass
class HardwareProfile:
  os_name: str
  cpu_cores: int
  has_cuda: bool = False
  cuda_name: str = ""
  cuda_vram_gb: float = 0.0
  cuda_bf16: bool = False
  gpu_adapters: list[str] = field(default_factory=list)
  has_non_nvidia_discrete_gpu: bool = False
  has_gnm_pkg: bool = False
  has_litert_pkg: bool = False
  has_mediapipe_pkg: bool = False
  recommended_mode: str = "mediapipe_cpu"
  summary: str = ""


def _list_windows_gpus_fast() -> list[str]:
  """List installed GPU display adapters on Windows via Registry (<1 ms, zero subprocesses)."""
  if platform.system() != "Windows":
    return []
  names: list[str] = []
  try:
    import winreg
    base_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base_key) as root:
      for idx in range(16):
        sub_name = f"{idx:04d}"
        try:
          with winreg.OpenKey(root, sub_name) as sub:
            val, _ = winreg.QueryValueEx(sub, "DriverDesc")
            desc = str(val).strip()
            if desc and desc not in names:
              names.append(desc)
        except OSError:
          continue
  except Exception:
    pass
  return names


def _is_capable_non_nvidia_gpu(adapter_name: str) -> bool:
  low = adapter_name.lower()
  if "nvidia" in low or "microsoft basic" in low or "virtual" in low:
    return False
  # AMD Radeon RX / Vega / 780M / 680M, Intel Arc / Iris Xe, Apple Silicon
  capable_tokens = ("radeon", "amd", "arc", "iris", "apple", "m1", "m2", "m3", "m4")
  return any(tok in low for tok in capable_tokens)


def detect_hardware() -> HardwareProfile:
  """Probe local GPU/CPU/package capabilities in <30 ms without loading ML weights."""
  os_name = platform.system()
  cpu_cores = os.cpu_count() or 4
  has_gnm = importlib.util.find_spec("gnm") is not None
  has_litert = importlib.util.find_spec("ai_edge_litert") is not None
  has_mp = importlib.util.find_spec("mediapipe") is not None

  has_cuda = False
  cuda_name = ""
  cuda_vram_gb = 0.0
  cuda_bf16 = False

  if importlib.util.find_spec("torch") is not None:
    try:
      import torch
      if torch.cuda.is_available():
        has_cuda = True
        props = torch.cuda.get_device_properties(0)
        cuda_name = str(props.name)
        cuda_vram_gb = round(float(props.total_memory) / (1024 ** 3), 2)
        cuda_bf16 = bool(torch.cuda.is_bf16_supported())
    except Exception:
      pass

  adapters = _list_windows_gpus_fast()
  if os_name == "Darwin" and platform.machine().lower() in ("arm64", "aarch64"):
    adapters.append("Apple Silicon GPU (Metal)")

  has_non_nv = any(_is_capable_non_nvidia_gpu(a) for a in adapters)

  # Choose the fastest reliable real-time tier automatically
  if has_cuda and cuda_vram_gb >= 1.8 and has_gnm:
    rec = "gnm_cuda"
    prec = "BF16+CUDAGraph" if cuda_bf16 else "FP32+CUDAGraph"
    summary = f"Tier 1 [NVIDIA CUDA]: {cuda_name} ({cuda_vram_gb:.1f} GB, {prec}, ~0.9 GB VRAM)"
  elif has_gnm and has_litert and (has_non_nv or os_name == "Darwin"):
    rec = "gnm_webgpu"
    gpu_str = next((a for a in adapters if _is_capable_non_nvidia_gpu(a)), "WebGPU")
    summary = f"Tier 2 [Non-NVIDIA WebGPU]: {gpu_str} (Direct3D 12 / Metal FP32)"
  elif has_mp:
    rec = "mediapipe_cpu"
    summary = f"Tier 3 [Universal CPU]: {cpu_cores}-core CPU (MediaPipe 30+ FPS, <80 MB RAM, no GPU needed)"
  elif has_gnm:
    rec = "gnm_cpu"
    summary = f"Tier 4 [GNM CPU]: {cpu_cores}-core CPU (Google GNM XNNPACK)"
  else:
    rec = "mediapipe_cpu"
    summary = "No tracking backend installed (install mediapipe or gnm)"

  return HardwareProfile(
      os_name=os_name,
      cpu_cores=cpu_cores,
      has_cuda=has_cuda,
      cuda_name=cuda_name,
      cuda_vram_gb=cuda_vram_gb,
      cuda_bf16=cuda_bf16,
      gpu_adapters=adapters,
      has_non_nvidia_discrete_gpu=has_non_nv,
      has_gnm_pkg=has_gnm,
      has_litert_pkg=has_litert,
      has_mediapipe_pkg=has_mp,
      recommended_mode=rec,
      summary=summary,
  )


def resolve_mode_chain(requested_mode: str, hw: HardwareProfile | None = None) -> list[str]:
  """Resolve a user mode (or alias) into an ordered fallback chain of concrete backends."""
  req = MODE_ALIASES.get(requested_mode.strip().lower(), requested_mode.strip().lower())
  if hw is None:
    hw = detect_hardware()

  if req == "auto":
    chain: list[str] = []
    if hw.has_cuda and hw.cuda_vram_gb >= 1.8 and hw.has_gnm_pkg:
      chain.append("gnm_cuda")
    if hw.has_gnm_pkg and hw.has_litert_pkg and (hw.has_non_nvidia_discrete_gpu or hw.has_cuda or hw.os_name == "Darwin"):
      chain.append("gnm_webgpu")
    if hw.has_mediapipe_pkg:
      chain.append("mediapipe_cpu")
    if hw.has_gnm_pkg and "gnm_cpu" not in chain:
      chain.append("gnm_cpu")
    return chain or ["mediapipe_cpu"]

  if req == "auto_gpu":
    chain = []
    if hw.has_cuda and hw.cuda_vram_gb >= 1.8:
      chain.append("gnm_cuda")
    chain.append("gnm_webgpu")
    if hw.has_mediapipe_pkg:
      chain.append("mediapipe_cpu")
    return chain

  if req in ("gnm_cuda", "gnm_webgpu", "mediapipe_cpu", "gnm_cpu"):
    return [req]

  raise ValueError(f"Unknown backend mode: {requested_mode!r}. Expected one of {ALL_MODES}.")

"""Automatic Windows Direct3D12 / WebGPU DXC preloader for Google GNM (LiteRT GPU).

On Windows, LiteRT's WebGPU delegate fails with:
    DynamicLib.Open: dxcompiler.dll Windows Error: 87
unless a valid `dxcompiler.dll` is loaded into the process before LiteRT initializes.
Calling `bootstrap_windows_gpu()` once at startup resolves this automatically without
requiring users to patch site-packages or system PATH.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

_BOOTSTRAPPED = False
_LOADED_DLL_PATH: str | None = None


def _candidate_dxcompiler_paths() -> list[Path]:
  candidates: list[Path] = []

  # 1. Explicit env override
  env_path = os.environ.get("GNM_DXCOMPILER_DLL")
  if env_path:
    candidates.append(Path(env_path))

  # 2. Bundled next to frozen PyInstaller .exe or local bin/
  if getattr(sys, "frozen", False):
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend([
        exe_dir / "dxcompiler.dll",
        exe_dir / "_internal" / "dxcompiler.dll",
        exe_dir / "_internal" / "mediapipe" / "tasks" / "c" / "dxcompiler.dll",
    ])
  pkg_root = Path(__file__).resolve().parent.parent
  candidates.extend([
      pkg_root / "bin" / "dxcompiler.dll",
      pkg_root / "dxcompiler.dll",
  ])

  # 3. MediaPipe's bundled dxcompiler.dll inside current Python environment
  spec = importlib.util.find_spec("mediapipe")
  if spec and spec.submodule_search_locations:
    mp_dir = Path(spec.submodule_search_locations[0])
    candidates.extend([
        mp_dir / "tasks" / "c" / "dxcompiler.dll",
        mp_dir / "dxcompiler.dll",
    ])

  # 4. System Windows Kits fallback
  sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
  candidates.append(sys_root / "System32" / "dxcompiler.dll")
  return candidates


def bootstrap_windows_gpu() -> str | None:
  """Preload `dxcompiler.dll` on Windows so LiteRT WebGPU runs natively on NVIDIA/AMD/Intel GPUs.

  Returns:
      Absolute path to the loaded `dxcompiler.dll`, or None if not on Windows / unavailable.
  """
  global _BOOTSTRAPPED, _LOADED_DLL_PATH
  if _BOOTSTRAPPED:
    return _LOADED_DLL_PATH
  _BOOTSTRAPPED = True

  if sys.platform != "win32":
    return None

  for path in _candidate_dxcompiler_paths():
    if path.is_file():
      try:
        # Also preload dxil.dll if co-located so shader validation works cleanly
        dxil = path.parent / "dxil.dll"
        if dxil.is_file():
          try:
            ctypes.WinDLL(str(dxil))
          except OSError:
            pass
        ctypes.WinDLL(str(path))
        _LOADED_DLL_PATH = str(path)
        return _LOADED_DLL_PATH
      except OSError:
        continue
  return None

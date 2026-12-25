"""GNM Live Mocap: Real-time RTX/WebGPU facial motion capture powered by Google GNM.

Streams 52-dim Apple ARKit + VRM expressions, head pose, and eye gaze over:
  - VMC Protocol (OSC/UDP 39539) -> Warudo, VSeeFace, VNyan, Unity, Blender
  - iFacialMocap (UDP 49983)     -> VTube Studio (Live2D), Warudo, LiveLink, Blender
  - JSON/UDP API (optional)      -> Any custom Web / C# / Unreal / Godot / Python app
"""

from gnm_live.backends import HardwareProfile, detect_hardware, resolve_mode_chain
from gnm_live.engine import EngineConfig, EngineSnapshot, LiveMocapEngine
from gnm_live.head_generator import HeadGenResult, generate_head_from_media
from gnm_live.openxr_to_arkit import ARKIT_52_NAMES, arkit52_to_vrm_presets, openxr_to_arkit52

__version__ = "0.3.0"
__all__ = [
    "__version__",
    "ARKIT_52_NAMES",
    "EngineConfig",
    "EngineSnapshot",
    "HardwareProfile",
    "HeadGenResult",
    "LiveMocapEngine",
    "arkit52_to_vrm_presets",
    "detect_hardware",
    "generate_head_from_media",
    "openxr_to_arkit52",
    "resolve_mode_chain",
]


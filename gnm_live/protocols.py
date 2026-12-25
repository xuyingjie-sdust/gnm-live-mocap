"""Zero-dependency pure-Python real-time VTuber protocol senders.

1. VMCSender (Virtual Motion Capture / OSC over UDP, default 127.0.0.1:39539)
   Compatible with: Warudo, VSeeFace, VNyan, Unity EVMC4U, Blender VMC4B.
   Bundles all messages into a single atomic OSC `#bundle` datagram per frame.

2. IFacialMocapSender (iFacialMocap UDP text protocol, default 127.0.0.1:49983)
   Compatible with: VTube Studio (Live2D), Warudo, Blender iFacialMocap, Unreal LiveLink.
"""

from __future__ import annotations

import math
import socket
import struct
import time
from typing import Iterable

from scipy.spatial.transform import Rotation

from gnm_live.openxr_to_arkit import ARKIT_52_NAMES, arkit52_to_vrm_presets


def _osc_pad(b: bytes) -> bytes:
  rem = len(b) % 4
  return b if rem == 0 else b + b"\x00" * (4 - rem)


def encode_osc_message(address: str, *args: object) -> bytes:
  """Encode a standard OSC 1.0 message (supports str, int, float)."""
  addr_b = _osc_pad(address.encode("utf-8") + b"\x00")
  tags = [","]
  payload = bytearray()
  for a in args:
    if isinstance(a, bool):
      tags.append("i")
      payload.extend(struct.pack(">i", 1 if a else 0))
    elif isinstance(a, int):
      tags.append("i")
      payload.extend(struct.pack(">i", a))
    elif isinstance(a, float):
      tags.append("f")
      payload.extend(struct.pack(">f", a))
    elif isinstance(a, str):
      tags.append("s")
      payload.extend(_osc_pad(a.encode("utf-8") + b"\x00"))
    else:
      raise TypeError(f"Unsupported OSC arg type: {type(a)}")
  tag_b = _osc_pad("".join(tags).encode("ascii") + b"\x00")
  return addr_b + tag_b + bytes(payload)


def encode_osc_bundle(messages: Iterable[bytes], timetag: int = 1) -> bytes:
  """Pack multiple OSC messages into one atomic `#bundle` UDP datagram (timetag=1 means immediately)."""
  out = bytearray(b"#bundle\x00")
  out.extend(struct.pack(">Q", timetag))
  for msg in messages:
    out.extend(struct.pack(">i", len(msg)))
    out.extend(msg)
  return bytes(out)


def _euler_rad_to_unity_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
  """Convert right-handed camera-facing Euler XYZ (radians) -> Unity/VMC left-handed quaternion (x, y, z, w).

  Convention:
    - Input right-handed (+X right, +Y up, +Z toward viewer):
        rx > 0 nods down, ry > 0 turns right, rz > 0 tilts CCW.
    - Unity/VRM left-handed (+X right, +Y up, +Z forward):
        negating Y & Z angles maps cleanly to Unity's left-handed frame for VMC receivers.
  """
  q = Rotation.from_euler("xyz", [rx, -ry, -rz], degrees=False).as_quat()  # xyzw
  return float(q[0]), float(q[1]), float(q[2]), float(q[3])


class VMCSender:
  """Virtual Motion Capture (VMC) Protocol v2.x sender over UDP/OSC."""

  def __init__(self, host: str = "127.0.0.1", port: int = 39539, send_vrm_presets: bool = True):
    self.host = host
    self.port = int(port)
    self.send_vrm_presets = send_vrm_presets
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._t0 = time.perf_counter()

  def set_target(self, host: str, port: int) -> None:
    self.host = host
    self.port = int(port)

  def send_frame(
      self,
      arkit52: dict[str, float],
      head_euler_rad: tuple[float, float, float],
      eye_euler_rad: tuple[float, float] = (0.0, 0.0),
      head_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
  ) -> int:
    """Send one full VMC frame (bones + 52 ARKit + VRM presets + Apply). Returns bytes sent."""
    t_now = float(time.perf_counter() - self._t0)
    rx, ry, rz = head_euler_rad
    ep, ey = eye_euler_rad

    # Split head motion naturally across Neck (35%) and Head (65%)
    nq = _euler_rad_to_unity_quat(rx * 0.35, ry * 0.35, rz * 0.35)
    hq = _euler_rad_to_unity_quat(rx * 0.65, ry * 0.65, rz * 0.65)
    eq = _euler_rad_to_unity_quat(ep, ey, 0.0)

    msgs: list[bytes] = [
        encode_osc_message("/VMC/Ext/OK", 1),
        encode_osc_message("/VMC/Ext/T", t_now),
        encode_osc_message("/VMC/Ext/Root/Pos", "root", float(head_pos[0]), float(head_pos[1]), float(head_pos[2]), 0.0, 0.0, 0.0, 1.0),
        encode_osc_message("/VMC/Ext/Bone/Pos", "Neck", 0.0, 0.0, 0.0, *nq),
        encode_osc_message("/VMC/Ext/Bone/Pos", "Head", 0.0, 0.0, 0.0, *hq),
        encode_osc_message("/VMC/Ext/Bone/Pos", "LeftEye", 0.0, 0.0, 0.0, *eq),
        encode_osc_message("/VMC/Ext/Bone/Pos", "RightEye", 0.0, 0.0, 0.0, *eq),
    ]

    # Send all 52 Apple ARKit blendshapes (Warudo / VSeeFace / VNyan Perfect Sync!)
    for name in ARKIT_52_NAMES:
      msgs.append(encode_osc_message("/VMC/Ext/Blend/Val", name, float(arkit52.get(name, 0.0))))

    # Also send VRM 0.x/1.0 standard presets for avatars without ARKit Perfect Sync
    if self.send_vrm_presets:
      for pname, pval in arkit52_to_vrm_presets(arkit52).items():
        msgs.append(encode_osc_message("/VMC/Ext/Blend/Val", pname, float(pval)))

    msgs.append(encode_osc_message("/VMC/Ext/Blend/Apply"))

    packet = encode_osc_bundle(msgs)
    self._sock.sendto(packet, (self.host, self.port))
    return len(packet)

  def close(self) -> None:
    self._sock.close()


class IFacialMocapSender:
  """iFacialMocap UDP protocol sender (compatible with VTube Studio, Warudo, Blender, LiveLink).

  Wire format:
      `blendShapeName-int0to100|...=head#rx,ry,rz,tx,ty,tz|rightEye#rx,ry,rz|leftEye#rx,ry,rz|`
  Note: iFacialMocap uses `_L`/`_R` suffix aliases alongside camelCase on some receivers,
  while VTube Studio and Warudo natively parse standard Apple ARKit camelCase (e.g. `eyeBlinkLeft-85`).
  """

  def __init__(self, host: str = "127.0.0.1", port: int = 49983):
    self.host = host
    self.port = int(port)
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

  def set_target(self, host: str, port: int) -> None:
    self.host = host
    self.port = int(port)

  def encode_packet(
      self,
      arkit52: dict[str, float],
      head_euler_rad: tuple[float, float, float],
      eye_euler_rad: tuple[float, float] = (0.0, 0.0),
      head_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
  ) -> bytes:
    parts = []
    for name in ARKIT_52_NAMES:
      val_i = int(round(max(0.0, min(1.0, float(arkit52.get(name, 0.0)))) * 100.0))
      parts.append(f"{name}-{val_i}")

    rx_d = math.degrees(head_euler_rad[0])
    ry_d = math.degrees(head_euler_rad[1])
    rz_d = math.degrees(head_euler_rad[2])
    tx, ty, tz = head_pos

    ep_d = math.degrees(eye_euler_rad[0])
    ey_d = math.degrees(eye_euler_rad[1])

    tail = (
        f"=head#{rx_d:.2f},{ry_d:.2f},{rz_d:.2f},{tx:.4f},{ty:.4f},{tz:.4f}"
        f"|rightEye#{ep_d:.2f},{ey_d:.2f},0.00"
        f"|leftEye#{ep_d:.2f},{ey_d:.2f},0.00|"
    )
    return ("|".join(parts) + tail).encode("utf-8")

  def send_frame(
      self,
      arkit52: dict[str, float],
      head_euler_rad: tuple[float, float, float],
      eye_euler_rad: tuple[float, float] = (0.0, 0.0),
      head_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
  ) -> int:
    data = self.encode_packet(arkit52, head_euler_rad, eye_euler_rad, head_pos)
    self._sock.sendto(data, (self.host, self.port))
    return len(data)

  def close(self) -> None:
    self._sock.close()

"""Exact 68-dim Google GNM OpenXR -> 52-dim Apple ARKit + VRM Standard Expression Mapper.

Apple ARKit 52 blendshapes are the universal interchange standard across:
  - Warudo, VSeeFace, VNyan, VTube Studio (Live2D), Unreal LiveLink, Unity, Blender.
"""

from __future__ import annotations

ARKIT_52_NAMES: tuple[str, ...] = (
    # Eyes (14)
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    # Jaw (4)
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    # Mouth (23)
    "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    # Brows (5)
    "browDownLeft", "browDownRight",
    "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    # Cheeks, Nose & Tongue (6)
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
)


def _clamp01(v: float) -> float:
  if v <= 0.0:
    return 0.0
  if v >= 1.0:
    return 1.0
  return float(v)


def openxr_to_arkit52(
    ox: dict[str, float],
    mouth_gain: float = 1.0,
    brow_gain: float = 1.0,
    eye_gain: float = 1.0,
) -> dict[str, float]:
  """Convert Google GNM's 68-dim OpenXR blendshape dict into Apple ARKit 52 standard dict [0..1]."""
  g = lambda k: float(ox.get(k, 0.0))

  mg = float(mouth_gain)
  bg = float(brow_gain)
  eg = float(eye_gain)

  return {
      # Eyes (14)
      "eyeBlinkLeft": _clamp01(g("eyes_closed_l") * eg),
      "eyeBlinkRight": _clamp01(g("eyes_closed_r") * eg),
      "eyeLookDownLeft": _clamp01(g("eyes_look_down_l") * eg),
      "eyeLookDownRight": _clamp01(g("eyes_look_down_r") * eg),
      "eyeLookInLeft": _clamp01(g("eyes_look_right_l") * eg),
      "eyeLookInRight": _clamp01(g("eyes_look_left_r") * eg),
      "eyeLookOutLeft": _clamp01(g("eyes_look_left_l") * eg),
      "eyeLookOutRight": _clamp01(g("eyes_look_right_r") * eg),
      "eyeLookUpLeft": _clamp01(g("eyes_look_up_l") * eg),
      "eyeLookUpRight": _clamp01(g("eyes_look_up_r") * eg),
      "eyeSquintLeft": _clamp01(g("lid_tightener_l") * eg),
      "eyeSquintRight": _clamp01(g("lid_tightener_r") * eg),
      "eyeWideLeft": _clamp01(g("upper_lid_raiser_l") * eg),
      "eyeWideRight": _clamp01(g("upper_lid_raiser_r") * eg),
      # Jaw (4)
      "jawForward": _clamp01(g("jaw_thrust") * mg),
      "jawLeft": _clamp01(g("jaw_sideways_left") * mg),
      "jawRight": _clamp01(g("jaw_sideways_right") * mg),
      "jawOpen": _clamp01(g("jaw_drop") * mg),
      # Mouth (23)
      "mouthClose": _clamp01(g("lips_toward") * mg),
      "mouthFunnel": _clamp01(
          0.25 * (g("lip_funneler_lb") + g("lip_funneler_lt") + g("lip_funneler_rb") + g("lip_funneler_rt")) * mg
      ),
      "mouthPucker": _clamp01(0.5 * (g("lip_pucker_l") + g("lip_pucker_r")) * mg),
      "mouthLeft": _clamp01(g("mouth_left") * mg),
      "mouthRight": _clamp01(g("mouth_right") * mg),
      "mouthSmileLeft": _clamp01(g("lip_corner_puller_l") * mg),
      "mouthSmileRight": _clamp01(g("lip_corner_puller_r") * mg),
      "mouthFrownLeft": _clamp01(g("lip_corner_depressor_l") * mg),
      "mouthFrownRight": _clamp01(g("lip_corner_depressor_r") * mg),
      "mouthDimpleLeft": _clamp01(g("dimpler_l") * mg),
      "mouthDimpleRight": _clamp01(g("dimpler_r") * mg),
      "mouthStretchLeft": _clamp01(g("lip_stretcher_l") * mg),
      "mouthStretchRight": _clamp01(g("lip_stretcher_r") * mg),
      "mouthRollLower": _clamp01(0.5 * (g("lip_suck_lb") + g("lip_suck_rb")) * mg),
      "mouthRollUpper": _clamp01(0.5 * (g("lip_suck_lt") + g("lip_suck_rt")) * mg),
      "mouthShrugLower": _clamp01(g("chin_raiser_b") * mg),
      "mouthShrugUpper": _clamp01(g("chin_raiser_t") * mg),
      "mouthPressLeft": _clamp01(0.5 * (g("lip_pressor_l") + g("lip_tightener_l")) * mg),
      "mouthPressRight": _clamp01(0.5 * (g("lip_pressor_r") + g("lip_tightener_r")) * mg),
      "mouthLowerDownLeft": _clamp01(g("lower_lip_depressor_l") * mg),
      "mouthLowerDownRight": _clamp01(g("lower_lip_depressor_r") * mg),
      "mouthUpperUpLeft": _clamp01(g("upper_lip_raiser_l") * mg),
      "mouthUpperUpRight": _clamp01(g("upper_lip_raiser_r") * mg),
      # Brows (5)
      "browDownLeft": _clamp01(g("brow_lowerer_l") * bg),
      "browDownRight": _clamp01(g("brow_lowerer_r") * bg),
      "browInnerUp": _clamp01(0.5 * (g("inner_brow_raiser_l") + g("inner_brow_raiser_r")) * bg),
      "browOuterUpLeft": _clamp01(g("outer_brow_raiser_l") * bg),
      "browOuterUpRight": _clamp01(g("outer_brow_raiser_r") * bg),
      # Cheeks, Nose & Tongue (6)
      "cheekPuff": _clamp01(0.5 * (g("cheek_puff_l") + g("cheek_puff_r")) * mg),
      "cheekSquintLeft": _clamp01(g("cheek_raiser_l") * eg),
      "cheekSquintRight": _clamp01(g("cheek_raiser_r") * eg),
      "noseSneerLeft": _clamp01(g("nose_wrinkler_l") * bg),
      "noseSneerRight": _clamp01(g("nose_wrinkler_r") * bg),
      "tongueOut": _clamp01(g("tongue_out") * mg),
  }


def arkit52_to_vrm_presets(ak: dict[str, float]) -> dict[str, float]:
  """Derive standard VRM 0.x/1.0 BlendShapePreset weights so non-ARKit VRM avatars also animate cleanly."""
  g = lambda k: float(ak.get(k, 0.0))

  blink_l = g("eyeBlinkLeft")
  blink_r = g("eyeBlinkRight")
  jaw = g("jawOpen")
  pucker = g("mouthPucker")
  funnel = g("mouthFunnel")
  stretch = 0.5 * (g("mouthStretchLeft") + g("mouthStretchRight"))
  smile = 0.5 * (g("mouthSmileLeft") + g("mouthSmileRight"))
  frown = 0.5 * (g("mouthFrownLeft") + g("mouthFrownRight"))
  brow_dn = 0.5 * (g("browDownLeft") + g("browDownRight"))
  brow_in = g("browInnerUp")
  eye_wide = 0.5 * (g("eyeWideLeft") + g("eyeWideRight"))
  close_gate = _clamp01(1.0 - max(0.0, g("mouthClose") - 0.30) * 1.4)

  return {
      "Blink": _clamp01(min(blink_l, blink_r)),
      "Blink_L": _clamp01(blink_l),
      "Blink_R": _clamp01(blink_r),
      "A": _clamp01(jaw * 1.20 * close_gate),
      "I": _clamp01((stretch * 0.75 + smile * 0.25) * close_gate),
      "U": _clamp01(max(pucker * 1.10, funnel * 0.70) * close_gate),
      "E": _clamp01(jaw * stretch * 1.25 * close_gate),
      "O": _clamp01((jaw * 0.75 + funnel * 0.75) * funnel * 1.35 * close_gate),
      "Joy": _clamp01(smile * 0.90),
      "Angry": _clamp01(brow_dn * 0.85),
      "Sorrow": _clamp01(0.5 * (brow_in + frown)),
      "Fun": _clamp01(0.5 * (smile + 0.5 * (g("cheekSquintLeft") + g("cheekSquintRight")))),
      "Surprised": _clamp01(0.6 * eye_wide + 0.4 * brow_in),
  }

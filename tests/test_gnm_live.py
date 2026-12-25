"""Automated verification tests for GNM Live Mocap (mapping, VMC OSC, iFacialMocap, GPU bootstrap)."""

from __future__ import annotations

import socket
import struct
import unittest

import numpy as np

from gnm_live.backends import HardwareProfile, detect_hardware, resolve_mode_chain
from gnm_live.gpu_bootstrap import bootstrap_windows_gpu
from gnm_live.openxr_to_arkit import ARKIT_52_NAMES, arkit52_to_vrm_presets, openxr_to_arkit52
from gnm_live.protocols import IFacialMocapSender, VMCSender, encode_osc_bundle, encode_osc_message


class TestGNMLive(unittest.TestCase):
  def test_arkit52_completeness(self):
    self.assertEqual(len(ARKIT_52_NAMES), 52)
    self.assertEqual(len(set(ARKIT_52_NAMES)), 52)
    ox = {
        "jaw_drop": 0.72,
        "eyes_closed_l": 0.85,
        "eyes_closed_r": 0.10,
        "lip_corner_puller_l": 0.65,
        "lip_corner_puller_r": 0.60,
        "tongue_out": 0.90,
        "cheek_puff_l": 0.50,
        "cheek_puff_r": 0.50,
        "inner_brow_raiser_l": 0.40,
        "inner_brow_raiser_r": 0.40,
    }
    ak = openxr_to_arkit52(ox)
    self.assertEqual(set(ak.keys()), set(ARKIT_52_NAMES))
    self.assertAlmostEqual(ak["jawOpen"], 0.72, places=4)
    self.assertAlmostEqual(ak["eyeBlinkLeft"], 0.85, places=4)
    self.assertAlmostEqual(ak["tongueOut"], 0.90, places=4)
    self.assertAlmostEqual(ak["cheekPuff"], 0.50, places=4)

    vrm = arkit52_to_vrm_presets(ak)
    self.assertGreater(vrm["A"], 0.7)
    self.assertAlmostEqual(vrm["Blink_L"], 0.85, places=4)
    self.assertAlmostEqual(vrm["Blink"], 0.10, places=4)

  def test_vmc_osc_udp_roundtrip(self):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    port = rx.getsockname()[1]

    tx = VMCSender("127.0.0.1", port)
    try:
      ak = openxr_to_arkit52({"jaw_drop": 0.5, "tongue_out": 0.8})
      nbytes = tx.send_frame(ak, (0.1, -0.2, 0.05), (0.02, -0.03))
      data, _ = rx.recvfrom(65535)
      self.assertEqual(len(data), nbytes)
      self.assertTrue(data.startswith(b"#bundle\x00"))
      self.assertIn(b"/VMC/Ext/OK\x00", data)
      self.assertIn(b"/VMC/Ext/Bone/Pos\x00", data)
      self.assertIn(b"/VMC/Ext/Blend/Val\x00", data)
      self.assertIn(b"jawOpen\x00", data)
      self.assertIn(b"tongueOut\x00", data)
      self.assertIn(b"/VMC/Ext/Blend/Apply\x00", data)
      # Verify OSC 4-byte alignment on every encoded message
      msg = encode_osc_message("/VMC/Ext/Blend/Val", "jawOpen", 0.5)
      self.assertEqual(len(msg) % 4, 0)
      bnd = encode_osc_bundle([msg])
      self.assertEqual(struct.unpack(">i", bnd[16:20])[0], len(msg))
    finally:
      tx.close()
      rx.close()

  def test_ifacialmocap_udp_roundtrip(self):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    port = rx.getsockname()[1]

    tx = IFacialMocapSender("127.0.0.1", port)
    try:
      ak = openxr_to_arkit52({"jaw_drop": 0.65, "eyes_closed_l": 1.0, "tongue_out": 0.42})
      tx.send_frame(ak, (0.1745, -0.3491, 0.0), (0.0, 0.0))
      data, _ = rx.recvfrom(65535)
      text = data.decode("utf-8")
      self.assertIn("jawOpen-65", text)
      self.assertIn("eyeBlinkLeft-100", text)
      self.assertIn("tongueOut-42", text)
      self.assertIn("=head#10.00,-20.00,0.00,", text)
      self.assertIn("|rightEye#", text)
      self.assertIn("|leftEye#", text)
    finally:
      tx.close()
      rx.close()

  def test_windows_gpu_bootstrap(self):
    dll = bootstrap_windows_gpu()
    self.assertIsNotNone(dll)
    self.assertTrue(dll.lower().endswith("dxcompiler.dll"))

  def test_cross_platform_hardware_tiering(self):
    # Live probe must always succeed without crashing
    hw = detect_hardware()
    self.assertTrue(hw.recommended_mode in ("gnm_cuda", "gnm_webgpu", "mediapipe_cpu", "gnm_cpu"))
    self.assertTrue(len(hw.summary) > 10)

    # Simulated Tier 1: NVIDIA RTX PC
    nv_hw = HardwareProfile(
        os_name="Windows", cpu_cores=16, has_cuda=True, cuda_name="RTX 5070",
        cuda_vram_gb=8.0, cuda_bf16=True, has_gnm_pkg=True, has_litert_pkg=True, has_mediapipe_pkg=True,
    )
    self.assertEqual(resolve_mode_chain("auto", hw=nv_hw), ["gnm_cuda", "gnm_webgpu", "mediapipe_cpu", "gnm_cpu"])
    self.assertEqual(resolve_mode_chain("gnm_gpu", hw=nv_hw), ["gnm_cuda", "gnm_webgpu", "mediapipe_cpu"])

    # Simulated Tier 2: Non-NVIDIA AMD Radeon / Intel Arc GPU PC
    amd_hw = HardwareProfile(
        os_name="Windows", cpu_cores=12, has_cuda=False,
        gpu_adapters=["AMD Radeon RX 7800 XT"], has_non_nvidia_discrete_gpu=True,
        has_gnm_pkg=True, has_litert_pkg=True, has_mediapipe_pkg=True,
    )
    self.assertEqual(resolve_mode_chain("auto", hw=amd_hw), ["gnm_webgpu", "mediapipe_cpu", "gnm_cpu"])

    # Simulated Tier 3: Thin & Light CPU-only Laptop (No discrete GPU, no GNM installed)
    cpu_hw = HardwareProfile(
        os_name="Windows", cpu_cores=8, has_cuda=False,
        gpu_adapters=["Intel(R) UHD Graphics"], has_non_nvidia_discrete_gpu=False,
        has_gnm_pkg=False, has_litert_pkg=False, has_mediapipe_pkg=True,
    )
    self.assertEqual(resolve_mode_chain("auto", hw=cpu_hw), ["mediapipe_cpu"])

  def test_fast_cuda_roi_crop_geometry(self):
    from gnm_live.fast_gnm_cuda import FastGMRCudaEngine
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    crop, cam = FastGMRCudaEngine.crop_roi_and_intrinsics(img, (160.0, 100.0), (200.0, 240.0))
    self.assertEqual(crop.shape, (252, 252, 3))
    self.assertEqual(crop.dtype, np.uint8)
    self.assertEqual(cam.shape, (3, 3))
    self.assertEqual(cam.dtype, np.float32)
    self.assertAlmostEqual(float(cam[2, 2]), 1.0, places=5)
    self.assertGreater(float(cam[0, 0]), 500.0)


if __name__ == "__main__":
  unittest.main()

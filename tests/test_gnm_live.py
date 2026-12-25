"""Automated verification tests for GNM Live Mocap (mapping, VMC OSC, iFacialMocap, GPU bootstrap)."""

from __future__ import annotations

import socket
import struct
import unittest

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


if __name__ == "__main__":
  unittest.main()

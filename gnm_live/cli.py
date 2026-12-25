"""Command-line & GUI entrypoint for GNM Live Mocap."""

from __future__ import annotations

import argparse
import time

from gnm_live.backends import ALL_MODES, MODE_ALIASES, detect_hardware
from gnm_live.engine import EngineConfig, LiveMocapEngine


def parse_host_port(spec: str, default_port: int) -> tuple[str, int]:
  if ":" in spec:
    h, p = spec.rsplit(":", 1)
    return h.strip() or "127.0.0.1", int(p)
  return spec.strip() or "127.0.0.1", default_port


def main() -> None:
  ap = argparse.ArgumentParser(
      prog="gnm-live",
      description="Google GNM Real-Time GPU Face Mocap -> VMC (Warudo/VSeeFace/Blender) & iFacialMocap (VTube Studio)",
  )
  ap.add_argument("--headless", action="store_true", help="Run without desktop GUI window")
  ap.add_argument(
      "--mode",
      choices=ALL_MODES + tuple(MODE_ALIASES.keys()),
      default="auto",
      help="Backend: auto (recommended), gnm_cuda, gnm_webgpu, mediapipe_cpu, gnm_cpu",
  )
  ap.add_argument("--probe", action="store_true", help="Print detected GPU/CPU hardware tier and exit")
  ap.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
  ap.add_argument("--width", type=int, default=640)
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--fps", type=int, default=30)
  ap.add_argument("--no-mirror", action="store_true")
  ap.add_argument("--vmc", default="127.0.0.1:39539", help="VMC target host:port (empty to disable)")
  ap.add_argument("--ifm", default="127.0.0.1:49983", help="iFacialMocap target host:port (empty to disable)")
  ap.add_argument("--smoothing", type=float, default=0.25)
  ap.add_argument("--duration", type=float, default=0.0, help="Headless auto-stop seconds (0 = run forever)")
  ap.add_argument(
      "--generate-head",
      metavar="PHOTO_OR_VIDEO",
      default="",
      help="Generate 3D head mesh (.obj) from a photo or short video and exit",
  )
  ap.add_argument("--out", default="", help="Output directory for --generate-head")
  args = ap.parse_args()

  if args.probe:
    hw = detect_hardware()
    print(f"[GNM-Live] OS: {hw.os_name} | CPU cores: {hw.cpu_cores}")
    print(f"[GNM-Live] GPUs: {hw.gpu_adapters or (['CUDA: ' + hw.cuda_name] if hw.has_cuda else ['None detected'])}")
    print(f"[GNM-Live] Recommended: {hw.recommended_mode} -> {hw.summary}")
    return

  if args.generate_head:
    from gnm_live.head_generator import generate_head_from_media
    accel = "cpu" if args.mode in ("gnm_cpu", "mediapipe_cpu") else ("webgpu" if args.mode == "gnm_webgpu" else "auto")
    res = generate_head_from_media(
        args.generate_head,
        output_dir=args.out or None,
        accelerator=accel,
        progress_cb=lambda msg: print(f"[GNM-3D] {msg}", flush=True),
    )
    print(
        f"[GNM-3D] Done in {res.elapsed_s}s ({res.frames_used} frame(s), "
        f"{res.num_vertices} verts, {res.num_triangles} tris):\n"
        f"  Neutral mesh: {res.neutral_obj}\n"
        f"  Posed mesh:   {res.posed_obj}\n"
        f"  Parameters:   {res.params_json}",
        flush=True,
    )
    return

  vmc_en = bool(args.vmc.strip())
  ifm_en = bool(args.ifm.strip())
  vmc_h, vmc_p = parse_host_port(args.vmc, 39539) if vmc_en else ("127.0.0.1", 39539)
  ifm_h, ifm_p = parse_host_port(args.ifm, 49983) if ifm_en else ("127.0.0.1", 49983)

  cfg = EngineConfig(
      mode=args.mode,
      camera_index=args.camera,
      width=args.width,
      height=args.height,
      fps=args.fps,
      mirror=not args.no_mirror,
      vmc_enabled=vmc_en,
      vmc_host=vmc_h,
      vmc_port=vmc_p,
      ifm_enabled=ifm_en,
      ifm_host=ifm_h,
      ifm_port=ifm_p,
      smoothing=args.smoothing,
  )

  if not args.headless:
    from gnm_live.gui import launch_gui
    launch_gui(cfg)
    return

  engine = LiveMocapEngine(cfg)
  print(f"[GNM-Live] Starting headless mode={cfg.mode} camera={cfg.camera_index}", flush=True)
  if vmc_en:
    print(f"[GNM-Live]   -> VMC (OSC/UDP):      {vmc_h}:{vmc_p}", flush=True)
  if ifm_en:
    print(f"[GNM-Live]   -> iFacialMocap (UDP): {ifm_h}:{ifm_p}", flush=True)

  engine.start()
  t0 = time.perf_counter()
  try:
    while True:
      time.sleep(1.0)
      snap, err = engine.get_snapshot()
      if err:
        raise RuntimeError(err)
      print(
          f"[GNM-Live] {snap.status} | {snap.fps:4.1f} fps ({snap.infer_ms:4.1f} ms) | "
          f"face={snap.detected} | pkts={snap.packets_sent}",
          flush=True,
      )
      if args.duration > 0 and (time.perf_counter() - t0) >= args.duration:
        break
  except KeyboardInterrupt:
    pass
  finally:
    engine.stop()
    print("[GNM-Live] Stopped cleanly.", flush=True)


if __name__ == "__main__":
  main()

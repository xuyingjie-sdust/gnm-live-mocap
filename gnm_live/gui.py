"""Zero-dependency Dark Desktop GUI for GNM Live Mocap (built with Tkinter + OpenCV).

Designed for one-click end users (Warudo / VSeeFace / VTube Studio / Blender)
and ready to package into a standalone Windows .exe via PyInstaller.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from gnm_live import __version__
from gnm_live.backends import ALL_MODES, detect_hardware
from gnm_live.engine import EngineConfig, LiveMocapEngine

MONITOR_KEYS = (
    ("jawOpen", "Jaw Open / 张嘴"),
    ("mouthSmileLeft", "Smile L / 微笑左"),
    ("mouthSmileRight", "Smile R / 微笑右"),
    ("mouthPucker", "Pucker / 嘟嘴"),
    ("eyeBlinkLeft", "Blink L / 眨眼左"),
    ("eyeBlinkRight", "Blink R / 眨眼右"),
    ("browInnerUp", "Brow Up / 挑眉"),
    ("cheekPuff", "Cheek Puff / 鼓腮"),
    ("tongueOut", "Tongue Out / 吐舌"),
)


def _bgr_to_ppm_bytes(bgr: np.ndarray, target_w: int, target_h: int) -> bytes:
  resized = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
  rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
  header = f"P6 {target_w} {target_h} 255\n".encode("ascii")
  return header + rgb.tobytes()


class GNMLiveApp:
  def __init__(self, initial_cfg: EngineConfig | None = None):
    self.cfg = initial_cfg or EngineConfig()
    self.engine: LiveMocapEngine | None = None

    self.root = tk.Tk()
    self.hw = detect_hardware()
    self.root.title(f"GNM Live Mocap v{__version__} — 6.6x CUDA BF16 / AMD-Intel WebGPU / Universal CPU")
    self.root.geometry("920x630")
    self.root.minsize(860, 580)
    self.root.configure(bg="#111625")

    self._setup_style()
    self._build_ui()
    self.root.protocol("WM_DELETE_WINDOW", self._on_close)
    self._poll_ui()

  def _setup_style(self) -> None:
    style = ttk.Style(self.root)
    try:
      style.theme_use("clam")
    except tk.TclError:
      pass
    bg = "#111625"
    card = "#1a2238"
    fg = "#e8f0ff"
    accent = "#3d8bfd"
    style.configure(".", background=bg, foreground=fg, font=("Segoe UI", 9))
    style.configure("Card.TFrame", background=card, relief="flat")
    style.configure("Card.TLabel", background=card, foreground=fg)
    style.configure("Muted.TLabel", background=card, foreground="#8fa4c8", font=("Segoe UI", 8))
    style.configure("Title.TLabel", background=bg, foreground="#ffffff", font=("Segoe UI", 13, "bold"))
    style.configure("Card.TCheckbutton", background=card, foreground=fg)
    style.configure("Accent.TButton", background=accent, foreground="#ffffff", font=("Segoe UI", 10, "bold"), padding=6)
    style.map("Accent.TButton", background=[("active", "#5a9eff")])
    style.configure("TProgressbar", troughcolor="#25304d", background="#59c3ff", thickness=10)

  def _build_ui(self) -> None:
    # Header bar
    top = ttk.Frame(self.root, padding=(14, 10, 14, 6))
    top.pack(fill="x")
    ttk.Label(top, text="GNM Live Mocap", style="Title.TLabel").pack(side="left")
    self.lbl_status = ttk.Label(top, text="Ready — click Start Capture", foreground="#79e8a8")
    self.lbl_status.pack(side="right")

    main = ttk.Frame(self.root, padding=(14, 4, 14, 14))
    main.pack(fill="both", expand=True)

    # Left column: Live Camera Preview + 68-dim ARKit Meters
    left = ttk.Frame(main)
    left.pack(side="left", fill="both", expand=True, padx=(0, 12))

    cam_card = ttk.Frame(left, style="Card.TFrame", padding=8)
    cam_card.pack(fill="x")
    self.preview_w, self.preview_h = 480, 320
    self.canvas = tk.Canvas(
        cam_card, width=self.preview_w, height=self.preview_h,
        bg="#0b0f1a", highlightthickness=0,
    )
    self.canvas.pack()
    self._photo = None
    self._canvas_img_id = None
    self._canvas_txt_id = self.canvas.create_text(
        self.preview_w // 2, self.preview_h // 2,
        text="Camera Preview\n(Click 'Start Capture' to begin)",
        fill="#6f85aa", font=("Segoe UI", 11), justify="center",
    )

    meter_card = ttk.Frame(left, style="Card.TFrame", padding=10)
    meter_card.pack(fill="both", expand=True, pady=(10, 0))
    ttk.Label(meter_card, text="Live ARKit 52 Blendshapes (Powered by Google GNM)", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 6))

    self.meters: dict[str, ttk.Progressbar] = {}
    grid = ttk.Frame(meter_card, style="Card.TFrame")
    grid.pack(fill="both", expand=True)
    for i, (key, label) in enumerate(MONITOR_KEYS):
      r, c = divmod(i, 3)
      cell = ttk.Frame(grid, style="Card.TFrame", padding=(4, 2))
      cell.grid(row=r, column=c, sticky="ew")
      grid.columnconfigure(c, weight=1)
      ttk.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w")
      bar = ttk.Progressbar(cell, maximum=100.0, value=0.0)
      bar.pack(fill="x", pady=(2, 4))
      self.meters[key] = bar

    # Right column: Controls + Protocols + Tuning
    right = ttk.Frame(main, width=360)
    right.pack(side="right", fill="y")
    right.pack_propagate(False)

    # Action Buttons
    act = ttk.Frame(right, style="Card.TFrame", padding=10)
    act.pack(fill="x")
    self.btn_start = ttk.Button(act, text="▶ Start Capture", style="Accent.TButton", command=self._toggle_start)
    self.btn_start.pack(fill="x", pady=(0, 6))
    self.btn_gen = ttk.Button(act, text="✨ Photo/Video → 3D Head (.obj)", command=self._generate_3d_head)
    self.btn_gen.pack(fill="x", pady=(0, 6))
    row_btn = ttk.Frame(act, style="Card.TFrame")
    row_btn.pack(fill="x")
    ttk.Button(row_btn, text="Re-center Head", command=self._recenter).pack(side="left", fill="x", expand=True, padx=(0, 4))
    self.var_mirror = tk.BooleanVar(value=self.cfg.mirror)
    ttk.Checkbutton(row_btn, text="Mirror", variable=self.var_mirror, style="Card.TCheckbutton", command=self._sync_params).pack(side="right")

    # Engine & Camera Card
    eng_card = ttk.Frame(right, style="Card.TFrame", padding=10)
    eng_card.pack(fill="x", pady=(8, 0))
    ttk.Label(eng_card, text="Engine & Camera", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 6))

    r1 = ttk.Frame(eng_card, style="Card.TFrame")
    r1.pack(fill="x", pady=2)
    ttk.Label(r1, text="Backend:", style="Card.TLabel", width=9).pack(side="left")
    self.var_mode = tk.StringVar(value=self.cfg.mode)
    ttk.Combobox(
        r1, textvariable=self.var_mode, state="readonly",
        values=ALL_MODES,
    ).pack(side="right", fill="x", expand=True)
    ttk.Label(eng_card, text=self.hw.summary, style="Muted.TLabel", wraplength=335).pack(anchor="w", pady=(2, 2))

    r2 = ttk.Frame(eng_card, style="Card.TFrame")
    r2.pack(fill="x", pady=2)
    ttk.Label(r2, text="Camera #:", style="Card.TLabel", width=9).pack(side="left")
    self.var_cam = tk.IntVar(value=self.cfg.camera_index)
    ttk.Spinbox(r2, from_=0, to=8, textvariable=self.var_cam, width=6).pack(side="left")
    ttk.Label(r2, text="  (Stop to switch)", style="Muted.TLabel").pack(side="left")

    # Output Protocols Card
    proto_card = ttk.Frame(right, style="Card.TFrame", padding=10)
    proto_card.pack(fill="x", pady=(8, 0))
    ttk.Label(proto_card, text="Output Protocols (Real-Time UDP)", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 6))

    self.var_vmc = tk.BooleanVar(value=self.cfg.vmc_enabled)
    ttk.Checkbutton(proto_card, text="VMC Protocol (Warudo / VSeeFace / Blender)", variable=self.var_vmc, style="Card.TCheckbutton", command=self._sync_params).pack(anchor="w")
    rv = ttk.Frame(proto_card, style="Card.TFrame")
    rv.pack(fill="x", pady=(2, 6))
    self.var_vmc_host = tk.StringVar(value=self.cfg.vmc_host)
    self.var_vmc_port = tk.StringVar(value=str(self.cfg.vmc_port))
    ttk.Entry(rv, textvariable=self.var_vmc_host, width=16).pack(side="left", fill="x", expand=True, padx=(0, 4))
    ttk.Entry(rv, textvariable=self.var_vmc_port, width=8).pack(side="right")

    self.var_ifm = tk.BooleanVar(value=self.cfg.ifm_enabled)
    ttk.Checkbutton(proto_card, text="iFacialMocap (VTube Studio / Live2D / Warudo)", variable=self.var_ifm, style="Card.TCheckbutton", command=self._sync_params).pack(anchor="w")
    ri = ttk.Frame(proto_card, style="Card.TFrame")
    ri.pack(fill="x", pady=(2, 0))
    self.var_ifm_host = tk.StringVar(value=self.cfg.ifm_host)
    self.var_ifm_port = tk.StringVar(value=str(self.cfg.ifm_port))
    ttk.Entry(ri, textvariable=self.var_ifm_host, width=16).pack(side="left", fill="x", expand=True, padx=(0, 4))
    ttk.Entry(ri, textvariable=self.var_ifm_port, width=8).pack(side="right")

    # Tuning Sliders Card
    tune_card = ttk.Frame(right, style="Card.TFrame", padding=10)
    tune_card.pack(fill="both", expand=True, pady=(8, 0))
    ttk.Label(tune_card, text="Live Calibration & Smoothing", style="Card.TLabel", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(0, 4))

    self.sliders: dict[str, tk.DoubleVar] = {}
    for key, label, lo, hi, init in (
        ("smoothing", "Smoothing", 0.0, 0.80, self.cfg.smoothing),
        ("head_gain", "Head Rotation", 0.3, 2.0, self.cfg.head_gain),
        ("mouth_gain", "Mouth / Jaw", 0.5, 1.8, self.cfg.mouth_gain),
        ("brow_gain", "Eyebrows", 0.5, 1.8, self.cfg.brow_gain),
        ("eye_gain", "Eyes / Blink", 0.5, 1.5, self.cfg.eye_gain),
    ):
      row = ttk.Frame(tune_card, style="Card.TFrame")
      row.pack(fill="x", pady=2)
      ttk.Label(row, text=label, style="Card.TLabel", width=13).pack(side="left")
      var = tk.DoubleVar(value=init)
      val_lbl = ttk.Label(row, text=f"{init:.2f}", style="Muted.TLabel", width=5)
      val_lbl.pack(side="right")

      def _on_slide(_v, vr=var, lb=val_lbl):
        lb.config(text=f"{vr.get():.2f}")
        self._sync_params()

      ttk.Scale(row, from_=lo, to=hi, variable=var, command=_on_slide).pack(side="left", fill="x", expand=True, padx=4)
      self.sliders[key] = var

  def _parse_port(self, text: str, default: int) -> int:
    try:
      p = int(text.strip())
      return p if 1 <= p <= 65535 else default
    except ValueError:
      return default

  def _build_current_config(self) -> EngineConfig:
    return EngineConfig(
        mode=self.var_mode.get(),
        camera_index=int(self.var_cam.get()),
        mirror=bool(self.var_mirror.get()),
        vmc_enabled=bool(self.var_vmc.get()),
        vmc_host=self.var_vmc_host.get().strip() or "127.0.0.1",
        vmc_port=self._parse_port(self.var_vmc_port.get(), 39539),
        ifm_enabled=bool(self.var_ifm.get()),
        ifm_host=self.var_ifm_host.get().strip() or "127.0.0.1",
        ifm_port=self._parse_port(self.var_ifm_port.get(), 49983),
        smoothing=float(self.sliders["smoothing"].get()),
        head_gain=float(self.sliders["head_gain"].get()),
        mouth_gain=float(self.sliders["mouth_gain"].get()),
        brow_gain=float(self.sliders["brow_gain"].get()),
        eye_gain=float(self.sliders["eye_gain"].get()),
    )

  def _sync_params(self) -> None:
    if self.engine is None:
      return
    c = self._build_current_config()
    self.engine.update_live_params(
        mirror=c.mirror,
        vmc_enabled=c.vmc_enabled, vmc_host=c.vmc_host, vmc_port=c.vmc_port,
        ifm_enabled=c.ifm_enabled, ifm_host=c.ifm_host, ifm_port=c.ifm_port,
        smoothing=c.smoothing, head_gain=c.head_gain,
        mouth_gain=c.mouth_gain, brow_gain=c.brow_gain, eye_gain=c.eye_gain,
    )

  def _toggle_start(self) -> None:
    if self.engine is not None:
      self.engine.stop()
      self.engine = None
      self.btn_start.config(text="▶ Start Capture")
      self.lbl_status.config(text="Stopped", foreground="#a0b4d4")
      return
    cfg = self._build_current_config()
    self.engine = LiveMocapEngine(cfg)
    self.engine.start()
    self.btn_start.config(text="■ Stop Capture")

  def _recenter(self) -> None:
    if self.engine is not None:
      self.engine.recenter()

  def _generate_3d_head(self) -> None:
    src = filedialog.askopenfilename(
        title="Select Portrait Photo or Video for 3D Head Generation",
        filetypes=[
            ("Photo or Video", "*.jpg *.jpeg *.png *.webp *.mp4 *.mov *.avi *.mkv"),
            ("All Files", "*.*"),
        ],
    )
    if not src:
      return
    accel = "cpu" if self.var_mode.get() in ("gnm_cpu", "mediapipe_cpu") else "auto"
    self.btn_gen.config(state="disabled", text="Generating 3D Head...")

    def _worker() -> None:
      try:
        from gnm_live.head_generator import generate_head_from_media
        res = generate_head_from_media(
            src,
            accelerator=accel,
            progress_cb=lambda msg: self.root.after(
                0, lambda m=msg: self.lbl_status.config(text=f"[3D Gen] {m}", foreground="#7cc4ff")
            ),
        )
        def _ok():
          self.btn_gen.config(state="normal", text="✨ Photo/Video → 3D Head (.obj)")
          self.lbl_status.config(
              text=f"3D Head exported ({res.num_vertices} verts, {res.elapsed_s}s)",
              foreground="#79e8a8",
          )
          messagebox.showinfo(
              "3D Head Generated!",
              f"Exported in {res.elapsed_s}s ({res.num_vertices} vertices, {res.num_triangles} triangles):\n\n"
              f"Neutral: {res.neutral_obj}\nPosed: {res.posed_obj}\nParams: {res.params_json}",
          )
        self.root.after(0, _ok)
      except Exception as exc:
        def _fail():
          self.btn_gen.config(state="normal", text="✨ Photo/Video → 3D Head (.obj)")
          self.lbl_status.config(text=f"3D Gen Error: {exc}", foreground="#ff7b7b")
          messagebox.showerror("3D Head Generation Failed", str(exc))
        self.root.after(0, _fail)

    threading.Thread(target=_worker, daemon=True).start()

  def _poll_ui(self) -> None:
    if self.engine is not None:
      snap, err = self.engine.get_snapshot()
      if err:
        self.lbl_status.config(text=f"Error: {err[:60]}", foreground="#ff7b7b")
        self.btn_start.config(text="▶ Start Capture")
        self.engine = None
      else:
        if snap.status == "LIVE":
          det = "LOCKED" if snap.detected else "NO FACE"
          tag = snap.backend_label or snap.mode.upper()
          self.lbl_status.config(
              text=f"LIVE [{tag}] {snap.fps:.1f} FPS ({snap.infer_ms:.1f}ms) | {det} | Pkts: {snap.packets_sent}",
              foreground="#79e8a8" if snap.detected else "#ffd166",
          )
        else:
          self.lbl_status.config(text=snap.status, foreground="#7cc4ff")

        if snap.preview_bgr is not None:
          ppm = _bgr_to_ppm_bytes(snap.preview_bgr, self.preview_w, self.preview_h)
          self._photo = tk.PhotoImage(data=ppm, format="PPM")
          if self._canvas_img_id is None:
            self._canvas_img_id = self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
            self.canvas.itemconfigure(self._canvas_txt_id, state="hidden")
          else:
            self.canvas.itemconfigure(self._canvas_img_id, image=self._photo)

        for key, bar in self.meters.items():
          bar["value"] = snap.arkit52.get(key, 0.0) * 100.0

    self.root.after(33, self._poll_ui)

  def _on_close(self) -> None:
    if self.engine is not None:
      self.engine.stop()
      self.engine = None
    self.root.destroy()

  def run(self) -> None:
    self.root.mainloop()


def launch_gui(initial_cfg: EngineConfig | None = None) -> None:
  app = GNMLiveApp(initial_cfg=initial_cfg)
  app.run()

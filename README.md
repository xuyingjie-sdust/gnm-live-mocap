<p align="center">
  <img src="docs/assets/hero_banner.png" alt="GNM Live Mocap — 6.61x Faster CUDA BF16 & 4-Tier Cross-Platform Facial Mocap" width="100%"/>
</p>

<h1 align="center">GNM Live Mocap</h1>

<p align="center">
  <b>Why pay $1,000 for an iPhone just to blink in 3D?</b><br/>
  Physics says RGB pixels are enough. Turn any $15 webcam into a <b>120 FPS (8.3 ms) 68-dim studio facial mocap rig &amp; 1-photo 3D head generator</b> — with <b>6.6x faster CUDA BF16 + CUDAGraph</b> on NVIDIA and <b>full zero-config support for AMD / Intel / Apple GPUs &amp; CPU-only laptops</b>.<br/>
  <a href="README_CN.md">简体中文文档</a>
</p>

---

> ### First Principles: Delete the $1,000 iPhone Tax — And Run on ANY Hardware
> For 6 years, VTubers have been forced to choose between blurry webcam tracking or buying a \$1,000 iPhone for Apple ARKit. Even Google's official GNM LiteRT WebGPU runtime left 85% of modern GPU compute idle (54.7 ms, ~2.2 GB VRAM, 10s shader cold-start).
>
> **v0.3.0 rewrites the inference runtime from first principles:**
> - **6.61× Faster (`54.66 ms → 8.27 ms`, `120.9 FPS`)**: Direct TFLite-to-PyTorch **BF16 + 78 Fused LayerNorms + 43 FlashAttention SDPA + Whole-Graph `CUDAGraph`** (`2,025 ops → 831 ops`).
> - **>55% Less VRAM & 50% Smaller Cache (`~2.2 GB → 929 MB` VRAM, `1,872 MB → 936 MB` disk)** with **virtually identical output (`OpenXR68 MAE = 0.00151`, `cos = 0.99974`)**.
> - **No NVIDIA GPU? Covered out of the box!** Automatic 4-tier hardware routing seamlessly powers **AMD Radeon / Intel Arc / Apple Metal (WebGPU)** and **CPU-only ultrabooks (`<80 MB` RAM, 30–60 FPS)** with zero configuration (`--mode auto`).

---

## Verified RTX 5070 Ablation & End-to-End Benchmarks (GMR `vit_large`)

<p align="center">
  <img src="docs/assets/benchmark_ablation.png" alt="RTX 5070 Ablation & VRAM Benchmarks" width="100%"/>
</p>

| Optimization Stage / Runtime | Model Latency | Throughput | Speedup | Peak VRAM | Disk Cache | OpenXR68 MAE vs Official |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Official LiteRT CPU (XNNPACK) | ~1,600 ms | 0.6 FPS | 1× | CPU | 1,872 MB | 0.0000 |
| 2. Official LiteRT WebGPU (FP32) | 54.66 ms | 18.3 FPS | 29× | ~2,200 MB | 1,872 MB | 0.0000 (ref) |
| 3. Ours — Native CUDA BF16 + CUDAGraph (Unfused, 2,025 ops) | 12.23 ms | 81.8 FPS | 4.45× vs WebGPU | 941.6 MB (-57%) | 936 MB (-50%) | 0.0014 |
| **4. Ours — `gnm_cuda` BF16 + Fused 78 LN & 43 FlashAttention + CUDAGraph (831 ops)** | **8.27 ms** | **120.9 FPS** | **6.61× vs WebGPU (193× vs CPU)** | **928.7 MB (-58%)** | **936 MB (-50%)** | **0.00151 (identical!)** |

> **Real-World Live Webcam End-to-End (Face ROI + GMR + OpenXR68 + Postprocess):** dropped from **`59.5 ms`** (official WebGPU, ~16 FPS bottleneck) down to **`13.3 ms`** (**75 FPS capacity** — effortlessly saturates 30/60 FPS webcams while leaving >80% of the GPU free for 3D rendering/streaming!). *(Tip: in dim rooms, laptop webcam auto-exposure may cap camera input `In` to ~20 FPS; normal room lighting unlocks full 30/60 FPS.)*

---

## Universal Hardware Matrix (`--mode auto`, NVIDIA & Non-NVIDIA!)

<p align="center">
  <img src="docs/assets/architecture_diagram.png" alt="System Architecture & 4-Tier Cross-Platform Hardware Router" width="100%"/>
</p>

| Tier | Backend Mode | Target Hardware | Real-Time Speed | Memory | 1-Photo 3D Head `.obj` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tier 1** | `gnm_cuda` | **NVIDIA RTX 20/30/40/50** (CUDA) | **~8.3 ms (120 FPS)** | **~0.93 GB VRAM** | **~0.1s / frame (6.6×)** |
| **Tier 2** | `gnm_webgpu` | **AMD Radeon RX / Intel Arc / Iris Xe / Apple Silicon** | **~20–55 ms (WebGPU FP32)** | Shared / GPU | Supported (WebGPU) |
| **Tier 3** | `mediapipe_cpu` | **Any CPU-Only / Thin Laptop (No GPU needed!)** | **~5 ms (30–60 FPS)** | **<80 MB RAM** | Auto uses Tier 4 |
| **Tier 4** | `gnm_cpu` | **CPU-Only PC (Offline High-Precision)** | ~1.6 s / frame | ~2 GB RAM | **~2–4s per photo!** |

> Run `gnm-live --probe` anytime to inspect your detected hardware tier.

---

## Key Capabilities

1. **Real-Time Facial Mocap Bridge (VMC + iFacialMocap)**
   - **VMC Protocol (OSC/UDP `39539`)**: Native plug-and-play for **Warudo**, **VSeeFace**, **VNyan**, **Unity EVMC4U**, **Blender VMC4B** (streams 52 ARKit Perfect Sync + 13 VRM presets).
   - **iFacialMocap (UDP `49983`)**: Native plug-and-play for **VTube Studio (Live2D)**, **Warudo**, **Unreal LiveLink**, **Blender**.
2. **Zero-Config Automatic Hardware Tiering & Fallback**
   - Automatically selects `gnm_cuda` → `gnm_webgpu` (with auto Windows `dxcompiler.dll` bootstrap & `enforce_f32=True`) → `mediapipe_cpu` (calibrated anti-chatter ARKit 52).
3. **1-Photo / Short-Video → 3D Head `.obj` Generator**
   - Drop any selfie or short clip to reconstruct a production-topology **3D head mesh** (`17,821` vertices, `35,324` triangles, with UVs) exporting `head_neutral.obj`, `head_posed.obj`, and `head_params.json`.
   - Accelerated **6.6×** on NVIDIA CUDA, and works on **AMD / Intel / Apple GPUs and CPU-only laptops** too!
4. **3 Ways to Run**
   - **Standalone Dark Desktop GUI** (`gnm-live` or double-click `launch_gui.bat`)
   - **Zero-Overhead Headless CLI** (`gnm-live --headless`)
   - **5-Line Python SDK** (`from gnm_live import LiveMocapEngine, generate_head_from_media, detect_hardware`)

---

## Foolproof 5-Step Quick Start (Zero Configuration)

### Step 1: Install (One-Time)
Requires **Python 3.12+**:
```bash
pip install -e .
```
- **NVIDIA / AMD / Intel / Apple GPU users** who want full 68-dim Google GNM: also install [Google GNM](https://github.com/google/gnm) (and CUDA PyTorch on NVIDIA to unlock the **6.61× CUDA BF16 engine**).
- **CPU-only / Thin laptop users**: you're already done! `pip install -e .` alone runs the `<80 MB` RAM, 30–60 FPS CPU tracker out of the box.

### Step 2: Check Your Detected Hardware Tier (Optional)
```bash
gnm-live --probe
```

### Step 3: Launch the Desktop App
- **Windows**: double-click **[launch_gui.bat](launch_gui.bat)**.
- **CLI / Linux / macOS**: run `gnm-live` (or `gnm-live --headless --mode auto` for headless streaming).

### Step 4: Click `▶ Start Capture` (Leave `Backend = auto`)
- First launch on NVIDIA compiles the `1.87 GB` FP32 TFLite graph into a `936 MB` BF16 cache in ~2s; every subsequent launch loads in **0.19s**.
- Sit naturally facing your webcam and click **`Re-center Head`** once to zero your neutral pose.

### Step 5: Connect Your VTuber / 3D App (Plug & Play)
Both VMC (`39539`) and iFacialMocap (`49983`) stream simultaneously by default:

| Receiver App | Protocol | Default Port | Where to Enable |
| :--- | :--- | :--- | :--- |
| **Warudo** | VMC or iFacialMocap | `39539` / `49983` | Face Tracking → *iFacialMocap (`49983`)* or *VMC Receiver (`39539`)* |
| **VSeeFace** | VMC | `39539` | General Settings → Enable *VMC protocol receiver* (`39539`) |
| **VTube Studio (Live2D)** | iFacialMocap | `49983` | Settings → *3rd Party PC Clients / iFacialMocap* (`49983`) |
| **Blender (VMC4B)** | VMC | `39539` | Install VMC4B add-on → Listen on `39539` |

### Quick Troubleshooting (FAQ)
- **Camera busy / cannot open?** Close Zoom/WeChat/OBS webcam sources, or switch `Camera #` from `0` to `1`.
- **Camera shows ~20 FPS at night even though inference is 13 ms?** Laptop webcams lower frame rate in dim light due to auto-exposure; turn on a desk lamp to unlock full 30/60 FPS.
- **No NVIDIA GPU?** Keep `Backend = auto` — AMD/Intel/Apple GPUs run `gnm_webgpu` automatically, and CPU-only laptops fall back seamlessly to `mediapipe_cpu` (`<80 MB` RAM).
- **1-Photo / Video → 3D Head `.obj`**: click **`✨ Photo/Video → 3D Head (.obj)`** in the GUI or run:
  ```bash
  gnm-live --generate-head selfie.jpg --out ./my_3d_head
  ```

---

## Beyond VTubing: High-Value Real-World Applications

1. **Indie Game & Film Facial Animation Pipeline**: Replace \$5,000+ mocap rigs with a \$15 webcam feeding 68-dim animation curves straight into Blender / Unity / Unreal at 120 FPS capacity.
2. **Ultra-Low-Bandwidth 3D Telepresence**: Transmit ~5 KB/s of 68-dim expression parameters instead of multi-Mbps video streams for real-time 3D avatar conferencing.
3. **Embodied AI & Humanoid Robotics**: 120 FPS human facial expression perception and imitation-learning data capture on a single laptop GPU.
4. **Quantitative Behavioral & Medical Research**: Continuous 68-dim OpenXR muscle-group readouts for micro-expression analysis and facial-nerve rehabilitation symmetry tracking.

---

## Python SDK

```python
from gnm_live import EngineConfig, LiveMocapEngine, detect_hardware, generate_head_from_media

print(detect_hardware().summary)

# 1. Generate a 3D head mesh from a single selfie (CUDA BF16 / WebGPU / CPU auto)
head = generate_head_from_media("selfie.jpg", output_dir="./my_head")
print(head.neutral_obj, head.num_vertices)

# 2. Stream real-time 52-dim ARKit facial mocap over VMC & iFacialMocap
engine = LiveMocapEngine(EngineConfig(mode="auto", vmc_port=39539, ifm_port=49983))
engine.start()
```

---

## Packaging Standalone Windows `.exe`

```powershell
.\scripts\build_exe.ps1
```

---

## License

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Commercial use permitted. No copyrighted 3D character models are bundled.

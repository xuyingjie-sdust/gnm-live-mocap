<h1 align="center">GNM Live Mocap</h1>

<p align="center">
  <b>Why pay $1,000 for an iPhone just to blink in 3D?</b><br/>
  Physics says RGB pixels are enough. Turn any $15 webcam + GPU into a <b>68-dim studio facial mocap rig &amp; 1-photo 3D head generator</b> — powered by Google GNM.<br/>
  <a href="README_CN.md">简体中文文档</a>
</p>

---

> ### First Principles: Delete the $1,000 iPhone Tax
> For 6 years, VTubers have been forced to choose between blurry webcam tracking or buying a \$1,000 iPhone just to get Apple ARKit blendshapes. That makes zero sense from first principles.
>
> **The best hardware is no hardware.** We unlocked Google's brand-new **GNM (`GMR vit_large`, 68-dim OpenXR)** natively on Windows GPUs (**30x faster than CPU**), eliminated every Windows LiteRT WebGPU/FP32 trap, and built a zero-dependency bridge straight into your existing VTuber stack — plus **1-photo → 3D head `.obj` mesh generation**.

---

## Benchmarks & Comparison

| Feature | Standard Webcam (MediaPipe / OpenSeeFace) | iPhone ARKit (iFacialMocap) | **GNM Live Mocap (Ours)** |
| :--- | :---: | :---: | :---: |
| Extra Hardware Required | None | **\$700–\$1,200 iPhone** | **None (\$15 webcam + GPU)** |
| Expression Dimensions | ~52 (noisy lips/eyelids) | 52 ARKit | **68 OpenXR → 52 ARKit + 13 VRM** |
| Tongue Out / Cheek Puff / Subtle Winks | Weak / Missing | Yes | **Yes (Native GNM)** |
| Windows RTX GPU Speedup | CPU | iPhone NPU | **30x faster than CPU (~52 ms on RTX 5070)** |
| 1-Photo / Video → 3D Head `.obj` | No | No | **Built-in (17,821 verts + UVs)** |
| License | Mixed | Proprietary / Paid | **Apache 2.0 (Commercial Friendly)** |

---

## Key Capabilities

1. **Real-Time Facial Mocap Bridge (VMC + iFacialMocap)**
   - **VMC Protocol (OSC/UDP `39539`)**: Native plug-and-play for **Warudo**, **VSeeFace**, **VNyan**, **Unity EVMC4U**, **Blender VMC4B** (streams both 52 ARKit Perfect Sync shapes and 13 VRM presets).
   - **iFacialMocap (UDP `49983`)**: Native plug-and-play for **VTube Studio (Live2D)**, **Warudo**, **Unreal LiveLink**, **Blender**.
2. **Automatic Windows GPU Bootstrap**
   - Automatically locates and preloads `dxcompiler.dll` (solving LiteRT's `Windows Error: 87`) and enforces `enforce_f32=True` (solving ViT-Large FP16 overflow on D3D12 WebGPU).
3. **1-Photo / Short-Video → 3D Head `.obj` Generator**
   - Drop any selfie or short clip to reconstruct a production-topology **3D head mesh** (`17,821` vertices, `35,324` triangles, with UVs) in seconds — exporting `head_neutral.obj`, `head_posed.obj`, and `head_params.json`.
   - Multi-frame median identity fusion for video inputs.
4. **3 Ways to Run**
   - **Standalone Dark Desktop GUI** (`gnm-live` or double-click `launch_gui.bat`)
   - **Zero-Overhead Headless CLI** (`gnm-live --headless`)
   - **5-Line Python SDK** (`from gnm_live import LiveMocapEngine, generate_head_from_media`)

---

## Architecture

```text
  Webcam / Photo / Video
           │
           ▼
  Google GNM V4 (GMR vit_large FP32 on WebGPU / D3D12 — 30x GPU Speedup)
    ├─ Auto dxcompiler.dll bootstrap (Windows)
    ├─ Real-Time Mode ──► 68 OpenXR ──► 52 Apple ARKit + 13 VRM Presets
    │                       ├──► VMC (OSC/UDP :39539)      -> Warudo / VSeeFace / Blender
    │                       └──► iFacialMocap (UDP :49983) -> VTube Studio / Live2D / Warudo
    └─ 3D Head Mode   ──► 253-dim Identity Fusion ──► head_neutral.obj + head_posed.obj
```

---

## Quick Start

### 1. Install
Requires **Python 3.12+** and [Google GNM](https://github.com/google/gnm):
```bash
pip install -e .
```

### 2. Standalone Desktop GUI (Capture + 3D Head Generator)
```bash
gnm-live
# or on Windows, double-click: launch_gui.bat
```

### 3. Headless CLI Streaming
```bash
gnm-live --headless --mode gnm_gpu --vmc 127.0.0.1:39539 --ifm 127.0.0.1:49983
```

### 4. Generate a 3D Head `.obj` from a Photo or Video
```bash
gnm-live --generate-head selfie.jpg --out ./my_3d_head
```

### 5. Connect to Your VTuber App
| Receiver App | Protocol | Default Port | Setup |
| :--- | :--- | :--- | :--- |
| **Warudo** | VMC or iFacialMocap | `39539` / `49983` | Add VMC Receiver (`39539`) or iFacialMocap (`49983`) |
| **VSeeFace** | VMC | `39539` | Settings → General → Enable *VMC protocol receiver* (`39539`) |
| **VTube Studio (Live2D)** | iFacialMocap | `49983` | Settings → *3rd Party PC Clients / iFacialMocap* (`49983`) |
| **Blender (VMC4B)** | VMC | `39539` | Install VMC4B add-on → Listen on `39539` |

---

## Python SDK

```python
from gnm_live import EngineConfig, LiveMocapEngine, generate_head_from_media

# 1. Generate a 3D head mesh from a single selfie
head = generate_head_from_media("selfie.jpg", output_dir="./my_head")
print(head.neutral_obj, head.num_vertices)

# 2. Stream real-time 52-dim ARKit facial mocap over VMC & iFacialMocap
engine = LiveMocapEngine(EngineConfig(mode="gnm_gpu", vmc_port=39539, ifm_port=49983))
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

<p align="center">
  <img src="docs/assets/hero_banner.png" alt="GNM Live Mocap — 6.61x 提速 CUDA BF16 与全硬件实时面捕" width="100%"/>
</p>

<h1 align="center">GNM Live Mocap</h1>

<p align="center">
  <b>为了在 3D 里眨个眼，凭什么要花 6000 块买 iPhone？</b><br/>
  一颗 50 元摄像头就能跑出 <b>120 FPS（8.3 ms）68 维电影级实时面捕 + 一张照片生成 3D 人头模型</b><br/>
  <b>NVIDIA 显卡实测提速 6.61 倍 + 显存直降 58%</b>，同时提供 <b>AMD / Intel / Apple 显卡与纯 CPU 轻薄本全套零配置方案</b>！<br/>
  <a href="README.md">English README</a>
</p>

---

> ### 第一性原理：干掉 6000 元“iPhone 面捕税”，并且不挑硬件
> 官方 Google GNM 的 LiteRT WebGPU 推理虽然比 CPU 快，但在 RTX 显卡上仍被通用 D3D12 Shader 与强制 FP32 拖慢在 54.7 ms（仅 18 FPS、占用约 2.2 GB 显存）。
>
> **v0.3.0 从底层重写了推理引擎：**
> - **速度暴涨 6.61 倍（`54.66 ms → 8.27 ms`，`120.9 FPS`）**：直接将 TFLite 计算图编译为原生 PyTorch **BF16 Tensor Core + 78 组算子融合 LayerNorm + 43 组 FlashAttention SDPA + 全图 `CUDAGraph`**（`2,025` 算子压缩至 `831` 算子，零 Python 调度开销）。
> - **显存直降 58%、磁盘缓存减半（`~2.2 GB → 928.7 MB` 显存，`1,872 MB → 936 MB` 权重）**，且精度几乎完全一致（**68 维 OpenXR 平均误差仅 `0.00151`，余弦相似度 `0.99974`**）。
> - **没有 NVIDIA 显卡也能丝滑用！** 内置 **四档硬件自动分级（`--mode auto`）**：自动适配 **AMD Radeon / Intel Arc / Apple Metal（WebGPU）** 以及 **无独显轻薄本纯 CPU（`<80 MB` 内存，30–60 FPS）**，永不崩溃！

---

## 实测消融实验与端到端对比（RTX 5070, GMR `vit_large`）

<p align="center">
  <img src="docs/assets/benchmark_ablation.png" alt="RTX 5070 消融实验与显存对比图" width="100%"/>
</p>

| 优化阶段 / 推理后端 | 模型单帧耗时 | 吞吐帧率 | 加速比 | 峰值显存 | 模型缓存 | 68 维 OpenXR 误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ① 官方 LiteRT CPU (XNNPACK) | ~1,600 ms | 0.6 FPS | 1× | CPU | 1,872 MB | 0.0000 |
| ② 官方 LiteRT WebGPU (FP32) | 54.66 ms | 18.3 FPS | 29× | ~2,200 MB | 1,872 MB | 0.0000（基准） |
| ③ 自研 CUDA BF16 + CUDAGraph（未融合, 2,025 算子） | 12.23 ms | 81.8 FPS | 较 WebGPU 快 4.45× | 941.6 MB (-57%) | 936 MB (-50%) | 0.0014 |
| **④ 自研 `gnm_cuda`（BF16 + 78 LN & 43 FlashAttention 融合 + CUDAGraph, 831 算子）** | **8.27 ms** | **120.9 FPS** | **较 WebGPU 快 6.61×（较 CPU 快 193×）** | **928.7 MB (-58%)** | **936 MB (-50%)** | **0.00151（效果不变）** |

> **真实摄像头端到端实测（含人脸 ROI 定位 + GMR 推理 + OpenXR68 解码与后处理）**：从优化前的 **`59.5 ms`**（仅 ~16 FPS）直降至 **`13.3 ms`**（**75 FPS 吞吐能力**，轻松吃满 30/60 FPS 摄像头，同时给 3D 渲染与直播推流留出充足 GPU 余量）。*（注：暗光环境下部分笔记本摄像头自动曝光会将输入帧率降到 ~20 FPS，正常补光即可锁满 30/60 FPS。）*

---

## 全硬件兼容矩阵（NVIDIA + 非 NVIDIA 显卡 + 纯 CPU）

<p align="center">
  <img src="docs/assets/architecture_diagram.png" alt="系统架构与四档跨平台硬件自适应路由图" width="100%"/>
</p>

| 档位 | 模式名 | 适用硬件 | 实时面捕性能 | 显存 / 内存开销 | 一键生成 3D 人头 `.obj` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tier 1** | `gnm_cuda` | **NVIDIA RTX 20/30/40/50 显卡** | **~8.3 ms (120 FPS)** | **~0.93 GB 显存** | **极速（提速 6.6×）** |
| **Tier 2** | `gnm_webgpu` | **AMD Radeon / Intel Arc / 锐炬核显 / Apple Silicon** | **WebGPU FP32 加速** | GPU / 共享显存 | 支持（WebGPU） |
| **Tier 3** | `mediapipe_cpu` | **无独显轻薄本 / 纯 CPU 电脑** | **~5 ms (30–60 FPS)** | **<80 MB 内存** | 自动调用 Tier 4 |
| **Tier 4** | `gnm_cpu` | **纯 CPU 离线高精度重建** | ~1.6 s / 帧 | ~2 GB 内存 | **约 2–4 秒生成 1 张照片！** |

> 随时运行 `gnm-live --probe` 即可查看本机自动识别的硬件档位。

---

## 核心功能

1. **双标准协议零依赖推流（免改模型，即插即用）**
   - **VMC 协议（UDP `39539`）**：原生直连 **Warudo / VSeeFace / VNyan / Unity / Blender**（同时推送 52 维 ARKit 完美同步 + VRM 13 项基础表情）。
   - **iFacialMocap 协议（UDP `49983`）**：原生直连 **VTube Studio (Live2D) / Warudo / Unreal / Blender**。
2. **四档硬件自动降级（零配置开箱即用）**
   - 启动默认 `--mode auto`：自动按 `gnm_cuda` → `gnm_webgpu`（自动修复 Windows `dxcompiler.dll` 与 FP32 溢出）→ `mediapipe_cpu`（抗抖动校准 52 维 ARKit）依次回退。
3. **1 张照片 / 短视频 → 3D 人头模型（`.obj`）**
   - 丢进一张自拍或几秒视频，生成 **17,821 顶点、35,324 三角面、自带 UV** 的 `head_neutral.obj` / `head_posed.obj` 与 253 维身份参数 JSON，**NVIDIA 提速 6.6 倍，无独显电脑也能纯 CPU 生成！**
4. **三种用法随心选**
   - **独立深色桌面软件**：双击 [launch_gui.bat](launch_gui.bat)（或运行 `gnm-live`）。
   - **无界面命令行**：`gnm-live --headless` 或 `gnm-live --generate-head selfie.jpg`。
   - **Python SDK 接口**：5 行代码接入你自己的工具链。

---

## 防呆式上手教程（5 步跑起来，小白也能一次成功）

### 第 1 步：准备环境（仅首次需要）
1. 安装 **Python 3.12+**（安装时务必勾选 *Add Python to PATH*）。
2. 打开命令行，进入本项目文件夹并安装依赖：
   ```bash
   pip install -e .
   ```
   - 如果你的电脑有 **NVIDIA / AMD / Intel / Apple 显卡**，想要跑完整 68 维 Google GNM，再按 [Google GNM 官方文档](https://github.com/google/gnm) 安装 `gnm`（NVIDIA 显卡另装 CUDA 版 PyTorch 即可自动激活 **6.61× 极速引擎**）。
   - 如果你是 **纯 CPU 轻薄本 / 不想折腾 GNM**，上面那一句 `pip install -e .` 已经够了！程序会自动启用 `<80 MB` 内存的 30–60 FPS 纯 CPU 模式。

### 第 2 步：测一下自己的电脑会自动走哪一档（可选）
```bash
gnm-live --probe
```
它会直接告诉你本机识别到的显卡和推荐档位（例如 `Tier 1 [NVIDIA CUDA]`、`Tier 2 [Non-NVIDIA WebGPU]` 或 `Tier 3 [Universal CPU]`）。

### 第 3 步：一键启动桌面端
- **Windows 用户**：直接双击文件夹里的 **[launch_gui.bat](launch_gui.bat)**。
- **命令行用户**：直接输入 `gnm-live` 回车。

### 第 4 步：点一下开始（什么都不用改！）
1. 右侧 `Backend` 默认是 **`auto`**，不用动（程序会自动帮你选本机最快且最稳的方案；想手动切换也可以在下拉框里选 `gnm_cuda` / `gnm_webgpu` / `mediapipe_cpu` / `gnm_cpu`）。
2. 点蓝色按钮 **`▶ Start Capture`**：
   - 第一次用 NVIDIA `gnm_cuda` 时，会自动把 `1.87 GB` 模型编译缓存成 `936 MB` BF16（耗时约 2 秒），**以后每次启动仅需 0.19 秒秒开！**
   - 看到左侧预览框出现你的画面和绿色人脸框、下方表情条跟着你眨眼/张嘴动起来，就成功了！
3. 坐正面向屏幕，点一下 **`Re-center Head`** 归零头部基准姿态。

### 第 5 步：连上你的虚拟主播软件（即插即用，免改模型）
本软件默认**同时**向本地发 VMC（`39539`）和 iFacialMocap（`49983`），去下游软件里把接收开关打开就行：

| 下游软件 | 使用协议 | 默认端口 | 在下游软件里点哪里 |
| :--- | :--- | :--- | :--- |
| **Warudo** | VMC 或 iFacialMocap | `39539` / `49983` | 角色面捕设置 → 选 *iFacialMocap (`49983`)* 或添加 *VMC 接收器 (`39539`)* |
| **VSeeFace** | VMC | `39539` | 常规设置 → 勾选 *VMC 协议接收*，端口填 `39539` |
| **VTube Studio (Live2D)** | iFacialMocap | `49983` | 设置 → 摄像头/面捕 → 勾选 *第三方 PC 客户端 / iFacialMocap*，端口 `49983` |
| **Blender (VMC4B)** | VMC | `39539` | 安装 VMC4B 插件 → 监听端口 `39539` |

---

### 常见新手问题（防踩坑 FAQ）
- **Q1：提示“摄像头打不开 / 被占用”怎么办？**
  把微信视频、腾讯会议、OBS 摄像头源或浏览器网页先关掉；如果电脑插了多个摄像头，把界面右侧的 `Camera #` 从 `0` 改成 `1` 再点 Start。
- **Q2：晚上不开灯时怎么帧率显示 20 FPS 左右，但推理才 13 ms？**
  这是笔记本摄像头的**暗光自动曝光降帧**（显卡 13 ms 就干完活了，在干等摄像头吐下一帧）。把台灯打开或屏幕调亮一点，立刻回到满血 30/60 FPS！
- **Q3：我没有 NVIDIA 显卡（是 AMD 显卡 / MacBook / 轻薄本）能用吗？**
  完全能用！`Backend` 保持 `auto` 即可：AMD/Intel/Apple 显卡自动走 WebGPU 跑 68 维 GNM，纯 CPU 轻薄本自动切 30–60 FPS 极速轻量模式（`<80 MB` 内存）。
- **Q4：怎么用一张自拍或短视频生成 3D 人头 `.obj`？**
  在桌面端直接点 **`✨ Photo/Video → 3D Head (.obj)`** 选文件，或者运行：
  ```bash
  gnm-live --generate-head selfie.jpg --out ./my_3d_head
  ```

---

## 除了虚拟主播，GNM + 底层极速引擎还能用在哪里？

1. **游戏开发与独立影视实时面捕管线**：用 50 元摄像头替代动辄数万元的头盔/iPhone 阵，实时直连 Blender / Unity / Unreal 录制 68 维表情动画。
2. **超低带宽远程会议与实时数字人通信**：不传几 Mbps 的高清视频流，只传每秒几 KB 的 68 维表情与姿态系数，即可在接收端高保真重建实时说话表情。
3. **具身智能与拟人机器人交互**：为机器人提供 120 FPS 实时人类表情感知与微表情模仿数据采集接口。
4. **科研与医疗定量分析**：将面部肌肉动作分解为可量化的 68 维 OpenXR 连续曲线，用于微表情识别、心理情绪评估或面神经康复对称性量化追踪。

---

## 打包 Windows 绿色一键版（`.exe`）

```powershell
.\scripts\build_exe.ps1
```

---

## 开源协议

基于 **Apache License 2.0**（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)），允许个人、开源与商业分发，不含任何第三方版权角色模型。

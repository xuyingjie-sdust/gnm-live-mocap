<h1 align="center">GNM Live Mocap</h1>

<p align="center">
  <b>为了在 3D 里眨个眼，凭什么要花 6000 块买 iPhone？</b><br/>
  从第一性原理出发，一颗 50 元摄像头 + 显卡就足够跑出 <b>68 维电影级实时面捕 + 一张照片生成 3D 人头模型</b>（基于 Google 最新 GNM）<br/>
  <a href="README.md">English README</a>
</p>

---

> ### 第一性原理：干掉 6000 元“iPhone 面捕税”
> 过去六年，虚拟主播一直被迫二选一：要么忍受普通摄像头糊成一团的嘴型，要么花几千块买 iPhone 跑 ARKit。从物理学第一性原理看，RGB 像素里的信息完全足够，差的只是算力和模型。
>
> **最好的硬件，就是不需要额外硬件。** 我们在 Windows 上解锁了 Google 最新开源的 **GNM (`GMR vit_large`, 68 维 OpenXR)** 原生 GPU 加速（**比 CPU 快 30 倍**），彻底踩平 LiteRT WebGPU 与 FP32 溢出坑，零依赖直连全网主流 2D/3D 虚拟主播软件，并内置 **照片/视频一键生成 3D 人头 `.obj`**！

---

## 实测对比

| 能力 | 普通摄像头面捕 (MediaPipe) | iPhone ARKit | **GNM Live Mocap (本项目)** |
| :--- | :---: | :---: | :---: |
| 额外硬件成本 | 无 | **¥5000–¥9000 iPhone** | **无（普通摄像头 + 显卡）** |
| 表情维度 | 52 维（嘴唇/微表情偏糊） | 52 维 ARKit | **68 维 OpenXR → 52 维 ARKit + 13 项 VRM** |
| 吐舌 / 鼓腮 / 单眼微眨 | 弱 / 缺失 | 支持 | **原生支持** |
| Windows GPU 加速 | CPU | iPhone 芯片 | **原生 WebGPU/D3D12，较 CPU 提速 30 倍** |
| 照片/视频生成 3D 人头 `.obj` | 不支持 | 不支持 | **内置（17,821 顶点 + UV，导入 Blender 即用）** |
| 开源协议 | 不一 | 闭源收费 | **Apache 2.0（可商用）** |

---

## 核心功能

1. **双标准协议零依赖推流（免改模型，即插即用）**
   - **VMC 协议（UDP `39539`）**：原生直连 **Warudo / VSeeFace / VNyan / Unity / Blender**（同时推送 52 维 ARKit 完美同步 + VRM 13 项基础表情）。
   - **iFacialMocap 协议（UDP `49983`）**：原生直连 **VTube Studio (Live2D) / Warudo / Unreal / Blender**。
2. **Windows GPU 开箱即用**
   - 自动定位并预加载 `dxcompiler.dll`（修复 `Windows Error: 87`），自动强制 `enforce_f32=True`（修复 ViT-Large FP16 溢出）；核显机器可一键切换 30 FPS MediaPipe 模式。
3. **1 张照片 / 短视频 → 3D 人头模型（`.obj`）**
   - 丢进一张自拍或几秒视频，几秒生成 **17,821 顶点、35,324 三角面、自带 UV** 的 `head_neutral.obj`（标准中性人头）与 `head_posed.obj`（带表情人头）及 253 维身份参数 JSON，视频模式自动多帧中位数融合去噪！
4. **三种用法随心选**
   - **独立深色桌面软件**：双击 [launch_gui.bat](launch_gui.bat)（未来直接打包成绿色 `.exe`）。
   - **无界面命令行**：`gnm-live --headless` 或 `gnm-live --generate-head selfie.jpg`。
   - **Python SDK 接口**：5 行代码接入你自己的工具链。

---

## 快速上手

### 1. 安装
需要 **Python 3.12+** 且已安装 [Google GNM](https://github.com/google/gnm)：
```bash
pip install -e .
```

### 2. 启动独立桌面端（实时面捕 + 一键生成 3D 人头）
```bash
gnm-live
# Windows 下直接双击：launch_gui.bat
```

### 3. 命令行一键生成 3D 人头 `.obj`
```bash
gnm-live --generate-head selfie.jpg --out ./my_3d_head
```

### 4. 对接主流虚拟主播软件
| 下游软件 | 使用协议 | 默认端口 | 开启方式 |
| :--- | :--- | :--- | :--- |
| **Warudo** | VMC 或 iFacialMocap | `39539` / `49983` | 添加 VMC 接收器 (`39539`) 或 iFacialMocap (`49983`) |
| **VSeeFace** | VMC | `39539` | 常规设置 → 勾选 *VMC 协议接收* (`39539`) |
| **VTube Studio (Live2D)** | iFacialMocap | `49983` | 设置 → 第三方 PC 客户端 / iFacialMocap (`49983`) |
| **Blender (VMC4B)** | VMC | `39539` | 安装 VMC4B 插件 → 监听 `39539` |

---

## 打包 Windows 绿色一键版（`.exe`）

```powershell
.\scripts\build_exe.ps1
```

---

## 开源协议

基于 **Apache License 2.0**（详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)），允许个人、开源与商业分发，不含任何第三方版权角色模型。

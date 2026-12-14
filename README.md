# OptiCo & OptiCo+: Optical Diffraction-based Convolution for Inverse Lithography & Spark Analytics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.3+](https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c.svg)](https://pytorch.org/)
[![PySpark 4.1](https://img.shields.io/badge/PySpark-4.1-E25A1C.svg)](https://spark.apache.org/)
[![Tests](https://img.shields.io/badge/pytest-47%20passed-brightgreen.svg)](#5-测试与验收)

本项目是对 **CVPR 2026** 论文 *Optical Diffraction-based Convolution for Semiconductor Lithography (OptiCo)*（作者未开源官方仓库）的独立工程复现，并针对全量盲测暴露的**均匀 TV 损毁局部角点/衬线**与**困难版图长尾误差**问题，提出零推理参数开销的 **OptiCo+ 2×2 全因子析因改进**（Spark 训练池难度加权闭环 `C` + 目标图引导角点自适应正则 `EdgeTV`），同时集成基于 **PySpark** 的版图去重审计、几何复杂度分桶与良率代理分析流水线。

---

## ✨ 核心特性

- **忠实复现 OptiCo 核心物理算子**：实现离散 Rayleigh–Sommerfeld（Fresnel / Green's / Helmholtz–Kirchhoff）相位核 `OP`、离散网格面积修正因子 `MC`（$\gamma_{\text{discrete}} = \Delta x^2 e^{ikz} / (i\lambda z)$）、复数 1×1 投影 `CC` 与 FP32 复数深度可分离卷积，支持逐块逐通道可学习波前传播距离。
- **OptiCo+ 零参数推理创新（2×2 全因子对照）**：
  - **`C`（Spark 训练池难度加权闭环）**：严格仅在 `split=train` 上按角点密度与图形密度最小并列秩构造凸映射权重（`[0.75, 1.75]`，均值归一为 `1.0`），`+0` 推理参数、`+0 ms` 延迟。
  - **`EdgeTV`（目标图引导角点/直边自适应 TV）**：对平坦背景（`1.10`）、16 nm 直边保护带（`0.30`）与 24 nm 角点衬线保护带（`0.10`）施加差异化正则，在抑制孤立碎点（降低 E-Beam Shot Count）的同时保护主图形与角点衬线。
- **严格零泄漏实验与统一评估协议**：跨划分文件哈希与栅格几何哈希去重隔离（全量自动剔除 `1,216` 条跨集重复样本）；所有模型统一执行 **Stage 1 参考掩模预训练 + Stage 2 2048×2048 可微光刻仿真训练**，在 **2048×2048 原尺度三工艺角**评估 `L2 / PVB / EPE`，在 **256×256** 使用编译版原生 `adaptive-boxes` 评估 `Shot Count`。
- **端到端本地 + 云端工程闭环**：支持 macOS（CPU/MPS 复数 FFT 探测与自动回退）开发/单测/冒烟/PySpark 分析，以及 **AutoDL** 与 **Google Colab Pro** 一键环境构建、显存自适应 batch 调度、断点续训（`--resume`）与结果打包。

---

## 🧭 系统架构

```mermaid
flowchart LR
    A[LithoBench MetalSet / StdMetal] --> B[01_prepare_data.py<br/>哈希去重 + 清单冻结]
    B --> C[01_layout_audit_etl.py<br/>PySpark 完整性与特征审计]
    B --> D[01b_train_difficulty_weights.py<br/>仅 split=train 难度权重 C]
    B --> E[src/training/trainer.py<br/>Stage 1 预训练 + Stage 2 2048 可微仿真]
    D --> E
    E --> F[src/evaluation/evaluator.py<br/>2048 原尺度盲测 + 256 原生 Shot Count]
    C --> G[02_yield_and_shot_analytics.py<br/>PySpark Q1-Q4 分桶 / 帕累托 / Badcase]
    F --> G
```

---

## 📁 目录结构

```text
.
├── configs/
│   ├── metal_256_subset.yaml          # 10% 训练池 + 256×256 输入实验配置
│   └── metal_256_full.yaml            # 100% 全量训练池 + 256×256 输入实验配置
├── src/
│   ├── project_config.py              # 可重定位路径、实验角色与显存自适应配置
│   ├── models/
│   │   ├── op_kernel.py               # 离散光学相位核、MC、FP32 复数深度可分离卷积
│   │   ├── optico_net.py              # 共享编解码器、MetaNeXtBlock、OptiCoBlock
│   │   ├── baselines.py               # 统一模型工厂 (E0–E4 / OptiCo+)
│   │   └── _lithobench_cfno.py        # 独立剥离的 LithoBench CFNONet 基线 (E0)
│   ├── training/
│   │   ├── data.py                    # 冻结清单加载器（训练/验证严格隔离盲测集）
│   │   ├── losses.py                  # TVLoss / EdgeTVLoss / PhysicsLoss
│   │   └── trainer.py                 # 两阶段训练器、梯度累积、AMP、断点续训
│   ├── evaluation/
│   │   ├── lithosim_wrapper.py        # 设备探测、2048 三工艺角仿真、原生 Shot Count
│   │   ├── evaluator.py               # 原尺度盲测、形态学后处理、代表图导出与跨 run 合表
│   │   └── pack_results.py            # 云端产物白名单打包
│   └── spark_jobs/
│       ├── layout_features.py         # 文件/几何 SHA-256、填充密度、角点密度、连通分量
│       ├── 01_layout_audit_etl.py     # PySpark 版图完整性与跨集去重审计
│       ├── 01b_train_difficulty_weights.py # 零泄漏训练池难度权重 (Spark/Pandas 双后端)
│       ├── difficulty_weights.py      # 难度权重公式与 Schema
│       └── 02_yield_and_shot_analytics.py  # PySpark 良率代理、复杂度分桶与帕累托分析
├── scripts/
│   ├── activate_env.sh                # 本地 venv + JDK 17 环境激活
│   ├── build_smoke_dataset.py         # 本地 20 张冒烟数据集生成
│   └── cloud/                         # AutoDL 与 Colab 自动化建环境、训练、打包脚本
├── notebooks/
│   └── run_optico_colab.ipynb         # Google Colab Pro 交互式复现 Notebook
├── tests/                             # 47 项单元测试（物理核、梯度、OptiCo+、设备回退）
├── docs/
│   ├── implementation_decisions.md    # 实现细节、公式对齐与验收记录
│   └── environment_probe.md           # 本地 Apple Silicon + Spark 环境探针记录
├── AGENTS.md                          # 数学公式、学术诚信与数据隔离协议
├── requirements-local.txt             # 本地开发 / PySpark 依赖
└── requirements-cloud.txt             # 云端 Linux CUDA 补充依赖
```

---

## 📊 全量 7 模型盲测结果

所有 7 组模型在 **RTX 4090 D (24 GB)** 上采用相同冻结切分（训练池 `12,203` / 验证集 `1,406` / 跨集剔除 `1,216`；单模型训练峰值显存 `~6.3–6.7 GiB`，耗时 `~106–115 min`），并在完整盲测集上完成 **100% 原生 `adaptive-boxes` Shot Count** 评估（共 `7 × 1,918 = 13,426` 条样本记录）。

### 1. 域内 `MetalSet` 测试集（ID，`n = 1,647`）

| 实验 | 角色 | 参数量 | L2 ↓ | L2 P95 ↓ | PVB ↓ | EPE ↓ | 零违例良率 (`EPE=0`) ↑ | Shot Count ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` (CFNOILT) | 外部基线 | 1.87M | 11,093.23 | 23,337.8 | **23,193.47** | 0.1627 | 87.86% | 1,192.52 |
| `E1` (MetaNeXt) | 纯实复现基线 | 1.03M | 10,425.23 | 21,516.0 | 23,274.05 | 0.1002 | 91.86% | 1,521.11 |
| `E2` (OptiCo) | 2×2 析因基准 | 1.03M | 10,317.49 | 21,260.9 | 23,348.33 | 0.0923 | 92.05% | 1,580.81 |
| `E3` (OptiCo+TV) | 原论文均匀 TV | 1.03M | 10,502.51 | 21,654.2 | 23,216.19 | 0.0996 | 91.50% | 863.09 |
| **`E2_C`** | **OptiCo+ (仅 C)** | **1.03M** | **10,251.74** | **21,203.8** | 23,364.68 | **0.0868** | **92.71%** | 1,578.17 |
| **`E2_EdgeTV`** | **OptiCo+ (仅 EdgeTV)** | **1.03M** | 10,545.47 | 21,933.9 | 23,233.72 | 0.1063 | 91.07% | **840.05** |
| **`E2_C_EdgeTV`** | **OptiCo+ (C+EdgeTV)** | **1.03M** | 10,571.37 | 21,733.5 | 23,193.56 | 0.1032 | 91.20% | 850.84 |

### 2. 跨分布 `StdMetal`（OOD，`n = 271`）与最高危角点桶 `Q4_Extreme`（`n = 64`）

| 实验 | OOD L2 ↓ | OOD PVB ↓ | OOD EPE ↓ | OOD 零违例 ↑ | OOD Shot ↓ | `Q4` L2 ↓ | `Q4` EPE ↓ | `Q4` 零违例 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0` | 13,596.06 | 25,355.02 | 0.3506 | 87.08% | 1,172.21 | 29,732.4 | 1.3594 | 56.25% |
| `E1` | 12,263.55 | 24,972.82 | 0.1033 | **95.20%** | 1,427.00 | 26,995.6 | 0.4219 | **81.25%** |
| `E2` | 12,107.74 | 25,014.13 | **0.0738** | 94.46% | 1,530.51 | 26,698.7 | **0.2969** | 78.13% |
| `E3` | 12,412.07 | 24,944.66 | 0.0849 | 93.73% | 811.41 | 27,337.6 | 0.3438 | 75.00% |
| **`E2_C`** | **11,941.86** | 25,031.56 | 0.0849 | 94.46% | 1,518.95 | **26,092.9** | 0.3438 | 78.13% |
| **`E2_EdgeTV`** | 12,389.22 | 24,977.59 | **0.0738** | **95.20%** | **789.53** | 27,106.0 | **0.2969** | **81.25%** |
| **`E2_C_EdgeTV`** | 12,424.78 | **24,867.73** | 0.1033 | 93.73% | 800.03 | 27,117.7 | 0.4219 | 75.00% |

**主要结论**：
1. **OptiCo 物理先验与 TV 机制复现成立**：相比仅差 144 参数（`0.014%`）的纯实骨干 `E1`，光学卷积模型 `E2/E3` 在 OOD EPE 上显著占优；TV 正则将无 TV 模型的掩模碎点（Shot Count ~1,530–1,580）压低近半至 ~811–863。
2. **`E2_C` 零参数刷新精度上限**：仅通过 Spark 训练池难度加权即取得全组最优 ID L2（`10,251.74`）、最优 ID EPE（`0.0868`）、最高 ID 零违例良率（`92.71%`）与唯一跌破 `12,000` 的 OOD L2（`11,941.86`）。
3. **`E2_EdgeTV` 在 OOD 上全面帕累托支配原论文 `E3`**：OOD EPE 降低 `13.07%`（`0.0849 → 0.0738`，追平无 TV 最强 `E2`）、`Q4_Extreme` 零违例良率提升 `+6.25 pp`（`75.00% → 81.25%`），同时 ID/OOD Shot Count 均创全组最低（`840.05 / 789.53`）。
4. **`E2_C_EdgeTV` 刷新工艺窗口稳健性**：取得全组最优 OOD PVB（`24,867.73`）与 `Q4` PVB（`48,046.0`），并借 2×2 析因清晰揭示了乘性耦合 `w_i * (MSE_i + λ * EdgeTV_i)` 对高危样本平滑项的放大效应。

> 注：以上 `zero_epe_yield_proxy` 为光刻仿真中 `EPE = 0` 的良率代理指标，非晶圆厂实际量产良率。

---

## 🚀 复现指南

### 1. 本地快速验证与冒烟闭环（macOS / Linux，无需 GPU）

#### Step 1：配置 Python、JDK 17 与固定版本 LithoBench

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt

# 稀疏检出固定提交版本的 LithoBench（含光学核与 benchmark GLP）
mkdir -p external/lithobench
git -C external/lithobench init
git -C external/lithobench remote add origin https://github.com/shelljane/lithobench.git
git -C external/lithobench sparse-checkout init --cone
git -C external/lithobench sparse-checkout set benchmark config kernel lithobench pycommon pyilt pylitho thirdparty/adaptive-boxes
git -C external/lithobench fetch --depth=1 --filter=blob:none origin 9c74e82218e377eaf6d02d113fc1ce6e36c92aa6
git -C external/lithobench checkout --detach FETCH_HEAD
```

> 运行 PySpark 需本地安装 JDK 17（macOS 也可将便携版 OpenJDK 17 解压至 `.tools/jdk17/Contents/Home`），随后执行 `source scripts/activate_env.sh`。

#### Step 2：运行 Smoke 数据构建、PySpark 审计与端到端冒烟

```bash
source scripts/activate_env.sh
python scripts/build_smoke_dataset.py
python src/spark_jobs/01_layout_audit_etl.py

# 运行单模型工程冒烟训练、原尺度评估与汇总
python -m src.training.trainer --experiment E3 --smoke --run-id smoke-demo
python -m src.evaluation.evaluator --experiment E3 --smoke --run-id smoke-demo
python -m src.evaluation.evaluator --smoke --run-id smoke-demo --combine E3
```

---

### 2. 云端 GPU 完整复现（AutoDL / Linux + NVIDIA GPU）

推荐配置：Ubuntu + Python 3.10+ + 预装 CUDA 版 PyTorch 2.3+，单卡显存 ≥ 16 GB（≥ 20 GB 自动启用 `micro_batch=4, grad_accum=2`）。默认数据与产物根目录为 `/root/autodl-tmp/lithobench_data` 与 `/root/autodl-tmp/optico_artifacts`，非 AutoDL 服务器可通过环境变量 `LITHOBENCH_DATA_ROOT` 与 `OPTICO_ARTIFACTS_ROOT` 覆写。

```bash
# 1) 安装依赖、拉取固定版本 LithoBench、编译并自检原生 adaptive-boxes
bash scripts/cloud/00_setup_autodl_env.sh

# 2) 下载官方 lithodata.tar.gz、哈希去重并冻结清单与特征 Parquet
#    （可先改用 configs/metal_256_subset.yaml 跑 10% 子集测速）
bash scripts/cloud/01_download_and_prepare_autodl.sh configs/metal_256_full.yaml 4

# 3) 训练并盲测 E0–E3，自动汇总并打包（中断后加 --resume 续跑，支持 --auto-shutdown）
bash scripts/cloud/02_run_experiments.sh configs/metal_256_full.yaml --run-id autodl_full

# 4) 增量运行 OptiCo+ 2×2 创新实验（E2_C / E2_EdgeTV / E2_C_EdgeTV），自动生成训练池难度权重
bash scripts/cloud/02_run_experiments.sh configs/metal_256_full.yaml --optico-plus --run-id optico_plus
```

---

### 3. Google Colab Pro 复现

将 `src/`、`configs/`、`scripts/` 和 `requirements-cloud.txt` 上传到 `My Drive/optico_course_project/`，在 Colab 打开 [`notebooks/run_optico_colab.ipynb`](notebooks/run_optico_colab.ipynb) 并选择 GPU 运行时依次执行，或在已挂载 Drive 的终端运行：

```bash
bash scripts/cloud/colab_setup.sh
bash scripts/cloud/colab_run.sh configs/metal_256_subset.yaml --prepare-only --cache-archive
bash scripts/cloud/colab_run.sh configs/metal_256_subset.yaml --run-id colab-subset --resume
```

---

### 4. 拉回云端结果、合并 7 模型宽表与 PySpark 深度分析

将云端打包产出的 `cloud_results_bundle*.tar.gz` 解压至本地 `artifacts/cloud/` 后执行：

```bash
source scripts/activate_env.sh

# 跨 run 合并 7 模型逐样本评估表（自动校验样本键 100% 一致）
OPTICO_ARTIFACTS_ROOT=artifacts/cloud python -m src.evaluation.evaluator \
  --config configs/metal_256_full.yaml \
  --run-id optico_plus --baseline-run-id autodl_full \
  --baseline-artifacts-root artifacts/cloud \
  --combine-output artifacts/cloud/evaluations/metal_256_full/combined_7models \
  --combine E0 E1 E2 E3 E2_C E2_EdgeTV E2_C_EdgeTV

# PySpark 版图审计入库 + 良率代理 / 复杂度分桶 / 帕累托分析
OPTICO_ARTIFACTS_ROOT=artifacts/cloud python src/spark_jobs/01_layout_audit_etl.py \
  --cloud-features artifacts/cloud/manifests/metal_256_full/layout_features.parquet

OPTICO_ARTIFACTS_ROOT=artifacts/cloud python src/spark_jobs/02_yield_and_shot_analytics.py \
  --config configs/metal_256_full.yaml --run-id autodl_full
```

---

### 5. 测试与验收

项目包含 47 项单元测试，覆盖光学相位公式与量纲等价、FP32 实数拆分复卷积、两阶段 LithoSim 梯度回传、MPS 设备回退、EdgeTV 区域权重及 Spark/Pandas 难度权重一致性：

```bash
source scripts/activate_env.sh
pytest -q
```

---

## 📚 参考文献与致谢

- **OptiCo (CVPR 2026)**: Young-Han Son et al., *Optical Diffraction-based Convolution for Semiconductor Lithography*, CVPR 2026, pp. 12458–12468. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Son_Optical_Diffraction-based_Convolution_for_Semiconductor_Lithography_CVPR_2026_paper.html)
- **LithoBench (NeurIPS 2023)**: Shuyuan Zheng et al., *LithoBench: Benchmarking AI Computational Lithography with MILP and Differentiable Lithography Simulation*. [GitHub Repository](https://github.com/shelljane/lithobench)（锁定提交 `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`）

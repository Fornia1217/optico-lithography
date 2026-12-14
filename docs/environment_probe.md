# OptiCo Phase 1 本地实测

日期为 2026-11-28。样本与仿真仅用于环境、接口和数值路径验证。

## 环境

| 项目 | 实测 |
| --- | --- |
| 系统 | macOS 27.0（26A428），Apple Silicon arm64，16 GiB 内存 |
| Python | 3.13.7，项目虚拟环境 `.venv`，`pip check` 通过 |
| 核心包 | PyTorch 2.15.0、NumPy 2.5.5、OpenCV 4.14.0.94、PySpark 4.1.4、PyArrow 26.0.1、Streamlit 1.67.0 |
| Java | 系统起初无 JDK。安装 macOS aarch64 的 Eclipse Temurin 17.0.21.1+2 至 `.tools/jdk17`，已按 Adoptium API 提供的 SHA-256 校验 |
| Spark | 新建真实 `SparkSession`，master 为 `local[*]`，分区 Parquet 写入成功 |
| LithoBench | `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`，浅克隆及稀疏检出 |
| 上游资源 | `kernel/kernels/` 8 个张量，`kernel/scales/` 3 个张量。GLP 数分别为 ICCAD2013 10、StdMetal 271、StdContact 165 |

## 可微光刻探针

- `pytest tests/test_lithosim_device.py` 共 4 项通过。测试使用上游 `config/lithosimple.txt` 和 24 个光学核，输入为 batch 1 的 128×128 连续掩模。
- 实机选择 MPS。复数张量构造、`fft2`、`ifft2` 和反向检查均通过，光刻模拟一路在 MPS 执行。三路输出形状一致、全有限且落在 [0, 1]。标称胶图损失传回掩模的 16,384 个梯度元素均非零、有限。
- 单测另行强制探针失败，验证仿真局部转 CPU 后把结果传回 MPS，连续掩模仍收到有限非零梯度。
- 从 ICCAD2013 取 1 张开发样本，走通 256×256 掩模至 2048×2048 指标和 256×256 矩形计数代理。EPE 用 20 张开发版图及平移后的图像与固定提交的上游 EPE 实现逐张对照，内外侧计数一致。原生 adaptive-boxes 计数未验收。

## 版图审计

`data/smoke/manifest.csv` 含 ICCAD2013 与 StdMetal 各 10 张。Spark 落盘 20 条，完整性失败、重复样本 ID、文件哈希重复组与栅格几何哈希重复组均为 0。结果见 [审计 JSON](../artifacts/audit/layout_audit.json) 与 [Parquet 目录](../artifacts/parquet/layout_catalog/)，按 `dataset` 和 `split` 分区。

用本地小型文件夹测试了云端脚本的多进程提取、全量与子集清单共享验证集、训练与验证无交集，以及输出 CSV 回读真实 Spark 的路径。AutoDL、正式全集、原生 Shot Count 和模型训练尚未实跑。

## 原始记录与来源

本地诊断日志保存在 `.tools/pip-install.log`、`.tools/pytest-lithosim.log`、`.tools/spark-smoke.log`、`.tools/epe-parity.log` 和 `.tools/cloud-fixture.log`。JDK 校验值为 `2a88ccb044a8fb00957be93245da6357c11b55717511509d147cbcc5d93b2109`。[Temurin 发布页](https://github.com/adoptium/temurin17-binaries/releases/tag/jdk-17.0.21.1%2B2) · [LithoBench 固定提交](https://github.com/shelljane/lithobench/tree/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6)

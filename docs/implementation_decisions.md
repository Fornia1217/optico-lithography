# Phase 2A 实现细节与验收

2026-11-28。论文复现依据为正文 Eq. 6–15、Section 4.5、Appendix A/C/E 及 LithoBench 固定提交 `9c74e82218e377eaf6d02d113fc1ce6e36c92aa6`。[论文与补充材料](https://openaccess.thecvf.com/content/CVPR2026/html/Son_Optical_Diffraction-based_Convolution_for_Semiconductor_Lithography_CVPR_2026_paper.html) · [上游源码](https://github.com/shelljane/lithobench/tree/9c74e82218e377eaf6d02d113fc1ce6e36c92aa6)

## 模型与参数量

| 版本 | 瓶颈与训练目标 | 默认可训练参数 |
| --- | --- | ---: |
| E0 | 官方 CFNONet 架构，项目两阶段训练，TV 为 0 | 1,867,073 |
| E1 | 纯实 Vanilla MetaNeXt，TV 为 0 | 1,034,065 |
| E2 | OP、CC、MC，TV 为 0 | 1,034,209 |
| E3 | OP、CC、MC，TV 为 0.001 | 1,034,209 |
| E4 | 默认 Green’s 核，其余同 E3，可用 YAML 改核型、尺寸和权重约束 | 1,034,209 |

- E1–E4 共用 3 层 stride-2 卷积、4 个瓶颈块、3 层转置卷积及每级 3×3 精细卷积和最终 Sigmoid。编码器、解码器激活用 GELU，模板归一化用 BatchNorm。E1 的门控 MLP 隐藏宽度为 403，E2–E4 为 256。E1 与 E3 相差 144 个可训练参数，约 0.014%。同一随机种子下共享的编码器和解码器按相同顺序初始化。
- Eq. 8 用四次实数分组卷积计算复特征。标准权重的实部和虚部用对称均匀分布初始化。标准分支默认逐块逐通道学习 `z = z0 * exp(clamp(offset, -6, 6))`，支持逐层和固定波前。严格标量模式只学习实数缩放，物理核固定。`none` 使 Q 为 1，保留普通复数 depthwise 卷积。
- MC 按 `dx² exp(ikz)/(iλz)` 施加。Green’s 核吸收 `(z/r)² exp(ik(r-z))`；Helmholtz–Kirchhoff 额外乘 `1+i/(kr)`，与 Appendix A 的传播项等价。核与 MC 共享当前波前；CC 与 MC 启用而 OP 关闭时使用固定初始 MC。单个乘法分支关闭时按单位因子处理。OP、CC 均关闭时走纯实骨干。默认虚部直接更新，解码接收实部。
- E0 从固定版本提取了带 MIT 声明的独立 CFNONet 模型代码，避免导入上游训练模块时预加载评估器。频域支路插值网格随输入设为 32×32 或 128×128。E0 云端运行使用当前项目训练器和 E0 架构，整个前向为 FP32，并登记上游来源。
- Phase PNG 使用真实核参数的包裹相位。瓶颈钩子抓取逐层实部和虚部，代表图使用末层跨通道平均幅值。E0 抓取官方空间支路输出。

## 训练、清单和盲测

- Stage 1 做参考掩模均值 MSE。Stage 2 双线性上采样连续掩模，复用 `LithoSim.nominal()` 的上游自定义反向，计算均值 MSE 与逐方向 TV 均值之和。训练仿真仅算标称角，评估算三个工艺角。正式训练使用 2048×2048 模拟网格。光学模块禁用 autocast，实数用 float32，FFT 与相位复数用 complex64。
- CUDA 默认开启 E1–E4 AMP。每阶段重新创建 Adam，Stage 2 完成第 4 轮后按 0.1 衰减。梯度累积按每个窗口实际样本数加权，尾窗口照常更新。每轮保存模型、优化器、调度器、scaler、日志和来源元数据。续训从轮次边界继续，按阶段和轮次重建洗牌。最佳权重以各模型的 Stage 2 验证目标最小值选取。
- 仍使用 Phase 1 的 `manifest_dir/<config_stem>/train_manifest.csv`、`validation_manifest.csv` 和 `layout_features.csv`。新增的 `split_audit.json` 固定清单哈希和切分配置。独立数据准备任务匹配文件哈希与栅格几何哈希。当验证样本与测试重合或训练样本与验证/测试重合时，从相应训练侧清单排除，并保留目录行及排除 ID。新增的 `layout_features.parquet` 复用同一份几何台账字段。训练进程仅打开冻结的训练与验证清单；云端先冻结 E0–E3（及选择的 E4）权重，再读取最终测试。
- 输入先对齐 1024 工作网格，再平均池化至 256。评估目标使用档案里的版图像素或上游居中 GLP 栅格；若档案目标网格较小，按最近邻投影至 2048 网格，并在结果保留原始目标尺寸。

## 评估与云端产物

- 推理耗时只测单图模型前向，先预热 5 次，计时两端同步 CUDA 或 MPS。结果同时记录模型和仿真设备、回退状态、掩模尺寸和 checkpoint 路径。L2/PVB/EPE 在 2048×2048，Shot Count 在 256×256，沿用 Phase 1 仿真包装。
- Table 6 的实现选择是在原尺度二值掩模上先做 3×3 方形开运算，再做闭运算。宽表同时保留处理前、处理后和 `after - before` 差值。原生和代理计数各有独立的可空字段及差值。每个模型最多选 30 张代表图，ID/OOD 交替，组内按原始 EPE、PVB 降序和样本 ID 排序。
- 云端 00 对 adaptive-boxes 的临时构建副本应用 SciPy `mode(keepdims=True)` 修复，并顺序执行上游原有的 4 个候选矩形搜索。计数调用上游 `proc.decompose`，每个样本按稳定种子计数，处理前后共用同一随机种子。原生口径代表上游矩形分解输出。C helper 编译并验证可加载；上游 ShotCounter 本身走 `proc.decompose`。正式云端入口要求原生计数可用。
- `nvidia-smi` 每秒采样整卡已用显存，另在训练日志保留 PyTorch 逐轮峰值分配。打包使用明确文件清单，保留每组最佳权重、日志、几何 Parquet、指标与精选图。只有所有实验、评估和打包成功，并明确传入 `--auto-shutdown`，脚本才调用关机。

## 本地工程验收

- `pytest -q tests/test_optico_model.py tests/test_lithosim_device.py` 共 **20 项通过**。覆盖核公式与单位等价、实数复卷积、FP32、E0 的 1024 前向、E0–E4 的 256 前向与逐参数非零有限梯度、TV、形态学、尾窗口梯度累积和 MPS 回退。
- `phase2a-verified` 用两张 ICCAD2013 开发版图训练、一张独立开发版图验证。GLP 没有参考掩模，Stage 1 使用可追踪的 3×3 扩张夹具。Stage 2 用相同光学核在 128×128 做连通性验证，沿用连续掩模和标称仿真，最近邻映射目标。该缩尺配置只验收代码，所有输出角色为 `engineering_smoke`。
- E3 两阶段各 1 轮、各 1 次优化器更新。从 Stage 1 检查点继续后，Stage 2 的训练/验证日志与首次相同。独立 ICCAD2013 与 StdMetal 各 1 张完成 2048×2048 原尺度评估、256×256 原生计数、开闭后处理、CSV/Parquet 与图表导出。两条冒烟记录的预测掩模均为空，符合这里只执行少量更新的验收范围。原生 adaptive-boxes 在隔离路径编译加载，并以 L 形掩模验证两个矩形的分解。
- 另在 MPS 对一张开发版图执行了 2048×2048 标称仿真反向，未使用 TV。256×256 连续掩模的 65,536 个梯度元素均为有限非零值，结果见 `.tools/phase2a-native-grid.log`。
- 用本地小型 tar 验证了解压、校验、进程池特征生成、真实 Spark 读取云端式 Parquet 和结果包名单。AutoDL CUDA、真实 Google Drive 全量下载、整卡显存采样和关机留待实例执行。
- 实测来源 [两阶段日志](../artifacts/runs/smoke/metal_256_full/phase2a-verified/E3/training.jsonl) · [冒烟结果 Parquet](../artifacts/smoke/evaluations/metal_256_full/phase2a-verified/per_sample_metrics.parquet) · [冒烟可视化](../artifacts/smoke/evaluations/metal_256_full/phase2a-verified/E3/figures/) · [测试日志](../.tools/pytest-phase2a.log)

## OptiCo+ 2×2 析因设计（2026-11-30）

以 E2 为析因基准，分别切换训练样本难度加权 C 和角点自适应 EdgeTV。E3 提供同强度的均匀 TV 对照。正式训练共用 E2 的 OptiCoNet 和两轮等权参考掩模 MSE 预训练，四个析因档位均为 1,034,209 个可训练参数。C 和 EdgeTV 只进入训练损失，使用同一个推理网络和原尺度评估协议。

| 实验 | C | Stage 2 TV | `lambda_tv` | 等权验证目标 |
| --- | --- | --- | ---: | --- |
| E2 | 关闭 | uniform | 0 | MSE |
| E2_C | 开启 | uniform | 0 | MSE |
| E2_EdgeTV | 关闭 | edge_adaptive | 0.001 | MSE + 0.001 × EdgeTV |
| E2_C_EdgeTV | 开启 | edge_adaptive | 0.001 | MSE + 0.001 × EdgeTV |
| E3 | 关闭 | uniform | 0.001 | MSE + 0.001 × TV |

- EdgeTV 以模型输入目标图的严格 `>0.5` 二值结果引导，先取 3×3 形态学梯度，再扩张半径 2 像素的边带。角点复用几何特征的零填充 2×2 顶角判据，含对角接触，再扩张半径 3 像素。两种半径对应 2048 原尺度的 16 nm、24 nm。平坦、直边、角点区固定为 1.10、0.30、0.10，角点覆盖边带。固定背景权重用于保留对孤立碎点的抑制，较低的边角权重用于保护主图形轮廓和衬线。各方向以两个相邻像素的权重均值乘连续掩模的绝对差，分别取空间均值后相加。引导图权重在无梯度模式计算，采用固定权重尺度。
- C 用训练池内的角点与图形密度最小并列秩，按 0.7 和 0.3 合成难度分数。原始权重为 `0.75 + (1.75 - 0.75) * score**1.5`，再除以训练池均值。角点密度获得较高比重，超线性指数提高高难度样本的相对权重。难度标签依分数在 0.25、0.50、0.75 切分，阈值归入左侧区间。加权目标是逐样本权重乘标称 MSE 与 TV 合成项后的样本均值。梯度累积按窗口实际样本数归约。逐样本前向固定时，梯度对微批划分数学等价。原有 BatchNorm 的训练统计随微批划分计算。
- 独立的 `01b_train_difficulty_weights` 要求 `split_audit.passed` 为布尔真，并核对冻结训练清单 SHA-256。分位秩和权重只使用 `split=train`、样本 ID 一对一匹配且布局哈希一致的行。预处理对混合台账的非训练分区只做 ID 唯一性检查，训练器消费独立的训练权重 CSV 和审计 JSON，复核划分、ID、超参以及训练清单和权重表的哈希。C 只用于 Stage 2 优化，验证与检查点选择恒等权。创新检查点登记 TV 模式、EdgeTV 超参及权重 SHA-256，续跑复核这组字段。
- 真实本地 PySpark 4.1.4 与 Pandas 在回传全量清单的 12,203 个训练样本上生成相同分位标签，权重最大绝对差为 6.22×10⁻¹⁵。Spark 全池均值为 0.999999999999996，最小值 0.667365，最大值 1.556692。Q1–Q4 样本数依次为 3,293、3,209、3,053、2,648，平均权重为 0.711968、0.872120、1.106794、1.390035。审计见 [Spark](../artifacts/optico_plus/weights/spark/metal_256_full/train_difficulty_weights_audit.json) 和 [Pandas](../artifacts/optico_plus/weights/pandas/metal_256_full/train_difficulty_weights_audit.json)。
- 本地 `optico-plus` 冒烟使用两张训练、单张验证和两张评估夹具。每阶段跑一轮，Stage 2 缩尺到 128×128，评估保留 2048×2048 与 256×256 原生 Shot Count。三组合并为 6 条工程记录。训练产物独立留存，历史全量与子集的八个 E0–E3 检查点均可加载。见 [测试日志](../artifacts/optico_plus/pytest.log) 和 [冒烟合表](../artifacts/smoke/optico_plus/smoke/evaluations/metal_256_full/optico-plus/per_sample_metrics.csv)。

### AutoDL 增量运行和回传

AutoDL 新实例先同步更新后的项目，然后使用 `00_setup_autodl_env.sh` 和 `01_download_and_prepare_autodl.sh configs/metal_256_full.yaml` 准备 CUDA、原生 adaptive-boxes、原图和冻结清单。已有正式数据与清单的实例可直接运行 02。RTX 4090 D 沿用显存检测，默认触发微批 4、累积 2。02 自动生成缺失的训练权重，按所选实验训练、盲测、合表和出包。增量包名为 `cloud_results_bundle_optico_plus.tar.gz`。遇到实例中断时，使用相同 run ID 和 `--resume`；需要另行打包时，给 03 指定新的 `--bundle-name`。

在本地项目根目录设置 SSH 信息后，下面的命令启动远端增量作业，拉回归档，再与已回传的 `autodl_full` 合表。合表复核各实验的评估样本集合，保留各行的原始 run ID。

```bash
export AUTODL_HOST=root@你的SSH域名 AUTODL_PORT=你的SSH端口 AUTODL_PROJECT=远端项目路径
(
  set -e
  source scripts/activate_env.sh
  mkdir -p artifacts/optico_plus
  optico_import=$(mktemp -d artifacts/optico_plus/import.XXXXXX)
  optico_bundle=cloud_results_bundle_optico_plus.tar.gz
  ssh -p "$AUTODL_PORT" "$AUTODL_HOST" \
    "cd $(printf '%q' "$AUTODL_PROJECT") && bash scripts/cloud/02_run_experiments.sh configs/metal_256_full.yaml --optico-plus --run-id optico_plus"
  scp -P "$AUTODL_PORT" "$AUTODL_HOST:/root/autodl-tmp/$optico_bundle" "$optico_import/"
  tar -xzf "$optico_import/$optico_bundle" -C "$optico_import"
  OPTICO_ARTIFACTS_ROOT="$optico_import/optico_artifacts" python -m src.evaluation.evaluator \
    --config configs/metal_256_full.yaml --run-id optico_plus --baseline-run-id autodl_full \
    --baseline-artifacts-root artifacts/cloud --combine-output "$optico_import/combined" \
    --combine E0 E1 E2 E3 E2_C E2_EdgeTV E2_C_EdgeTV
  printf '合表目录 %s\n' "$optico_import/combined"
)
```

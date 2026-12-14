# OptiCo 课设工程规范

本文件适用于项目根目录及全部子目录。项目以 CVPR 2026 OptiCo 正文 Eq. 6–15、Appendix A/C/E 与 LithoBench 参考实现为依据，完成逆光刻掩模优化复现、组件消融和 PySpark 版图分析。论文、上游实现与本项目协议有出入时，以以下项目协议执行，在 `docs/` 登记来源、差异、影响范围与验证方法。

## 1. 学术诚信与数据隔离

- 严禁编造、硬编码或通过插值伪造训练损失、L2/MSE、PVB、EPE、Shot Count 或耗时。缺测写「未测」并记录原因。玩具算例仅用于测试。
- 严禁将论文表格数值填入本项目实测栏。所有汇总表必须区分【原论文报告值（标注分辨率/全量条件）】、【外部基线实测值】、【本项目复现/消融实测值】。论文值关联表号、页码、数据集及条件。每个实测值精确关联本项目内生成它的日志或 CSV 路径与运行 ID；若经聚合，关联输入文件和聚合方法。
- 严禁在训练、超参调整、阈值选择、早停或检查点选择时读取 `MetalSet` 测试划分或 `StdMetal` OOD 集。训练与调参只接入冻结的训练/验证清单。沿用固定版本的上游训练与测试边界，从上游训练池内部确定性留出验证；上游 `loadersILT()` 变量名为 `valset` 的对象实际来自 `maskopt()` 测试划分，禁止直接用于本项目训练验证。上游 GLP 测试入口与数据包测试划分分别登记，按实际清单标记。
- 使用样本 ID、划分和文件哈希登记完整性、重复与跨集交集。测试资产的读取与哈希审计仅由独立审计/最终评估流程执行，训练作业只消费冻结的训练侧清单和通过状态。发现跨集泄漏时记录并在有效跑分前处理受影响样本，保留审计证据。
- 冻结 E1–E3 的数据、预算、预处理、检查点选择规则和评估协议后进行最终测试。子集分母为留出验证后的可训练池，记录原始训练池、验证集、实际训练集及测试集样本数。报告论文的全量条件时保留作者口径。

## 2. OptiCo 数学与架构

### OP 核与复数卷积

- Algorithm 1 默认 `N=11`，`center=(N-1)/2`，`x=torch.arange(N)-center`、`y=torch.arange(N)-center`，`X, Y = torch.meshgrid(x, y, indexing='ij')`。菲涅尔核为 `Q = torch.exp(1j * alpha * (X**2 + Y**2))`，其中 `alpha = k / (2 * z)`、`k = 2*pi / lambda`。如将网格索引换算为物理坐标，将有效网格间距乘入 X/Y 或等价地折入 alpha，采用同一套长度单位。
- 256×256 配置以 193 nm ArF DUV 波长作参考，2048 nm 视野经 8 倍编码器下采样后瓶颈网格间距为 64 nm，有效传播距离初始化为 265 nm。此时中心至轴向边缘相位约 6.29 rad，最大轴向相邻相位差约 2.26 rad，`abs(gamma_discrete)` 约 0.080。265 nm 是项目初始化量。
- 支持固定物理常数初始化，以及逐层/逐通道的可学习波前。通过正值参数化约束有效 `z`（或从正值 alpha 反求 `z`），使核与 MC 在同一次前向中使用一致的 `k`、`lambda`、`z`。在 `docs/` 登记初值、单位、网格间距、参数共享粒度及其来源。
- 支持 Fresnel、Green's function 和无核退化。Green's function 按 Appendix A 的相位与距离衰减实现。如复用 Fresnel 的 MC，令 `r = sqrt(X**2 + Y**2 + z**2)`、`Q_green = (z/r)**2 * exp(1j*k*(r-z))`，使 MC 与核的乘积等价于附录公式。无核消融可令 `Q=1` 保留普通复数卷积；关闭 OP 模块则绕过该卷积，两种操作须登记。
- Eq. 6–8 标准模式使用 `W_eff = Q * (W_r + 1j * W_i)`，按通道进行 depthwise 复数卷积（`groups=C`）。严格受限模式使用 `W_eff = lambda_alpha * Q`，以可学习标量缩放物理核，固定核形时锁定波前参数。`lambda_alpha` 独立于光学波长和 TV 权重。
- 记 `A = Re(W_eff)`、`B = Im(W_eff)`，使用实数 `F.conv2d` 组合 `(conv(U_r,A) - conv(U_i,B)) + 1j * (conv(U_r,B) + conv(U_i,A))`。这里 Eq. 7–8 的 `W_r,W_i` 对应有效核的实部与虚部。用 `(U_r,U_i)` 表示复特征，保持尺寸、分组、步长和填充一致。

### 实数-复数双域残差块

- 瓶颈内多个 `OptiCoBlock` 连续传递 `(U_r,U_i)`。首块接实编码器时用同形状零张量初始化 `U_i`。
- Eq. 9 的实部 MetaNeXt 使用 `Y_back = W_3(DWConv(W_1(Norm(U_r))) * GELU(W_2(Norm(U_r)))) + U_r`，其中 `*` 为逐元素门控。
- Eq. 10 的 `ComplexConv1D (CC)` 用两层 `1x1 Conv2d` (`V_r,V_i`) 将 `Y_back` 按像素投影为复数特征。
- Eq. 11 使用 `Y_phase = gamma * (CC(Y_back) * OP_conv(U))`，括号内为复数逐元素乘法，`gamma` 取离散 `Multiply Constants (MC)`，即 `gamma_discrete = (dx**2) * exp(1j * k * z) / (1j * wavelength * z)`。必须乘网格面积微元 `dx * dy`，方格取 `dx = dy = kernel_grid_spacing`。采用一致长度单位时量纲抵消，随当前波前参数同步计算。OP、MC、CC 独立开关；关闭 MC 时取单位因子，单个乘法分支关闭时以单位因子绕过，OP 与 CC 均关闭时采用纯实骨干。
- Eq. 12 模板选 `Y_out_r = Y_back + Re(Y_phase)`、`Y_out_i = Im(Y_phase)`。可选虚部恒等残差 `U_i + Im(Y_phase)` 时须登记，并在同组消融中固定策略。瓶颈末尾默认取实部，送入上采样解码器，经 `Sigmoid` 输出连续掩模。编码器宽度、瓶颈深度、归一化、出口投影等工程选择须登记，并在对照间固定共享部分。

## 3. E1–E3 两阶段可微训练

- 上游 `lithobench/ilt/cfnoilt.py` 的 `CFNOILT.train()` 在 `l2loss >= l2lossRef` 时用 `mse(mask,label)`，另一分支为 `mse(mask,mask)`。该分支逻辑仅作为 E0 来源差异记录，E1–E3 严禁沿用。
- Stage 1 按 Appendix E.2.1 Eq. 25，使用来自 `pixelILT` 的参考掩模优化 `L_pretrain = MSE(M,M_ref)`，MetalSet 默认 2 epochs。
- Stage 2 按 Appendix E.2.1 Eq. 26 和正文 Eq. 13–15，将连续预测掩模 `M` 输入可微 `LithoSim`，以标称胶图 `g(M)` 优化 `L_final = MSE(g(M),R*) + lambda_tv * TV(M)`。主损失保持连续模拟、设备转移及反向传播的完整计算图。禁止先二值化、`detach`、`no_grad` 或以监督掩模损失替代模拟误差。
- MetalSet Stage 2 默认 8 epochs，两阶段默认有效 batch size 8（`micro_batch_size * grad_accum_steps = 8`）、Adam 初始学习率 `1e-3`。Stage 2 在完成 4 个 epoch 后用 `StepLR(step_size=4, gamma=0.1)` 衰减，第 5 个 epoch 使用衰减后的学习率。预算调整逐运行记录。
- 模板使用像素均值 MSE，TV 取水平与垂直相邻差的绝对值均值之和并记录归约口径。E1 为纯实 Vanilla MetaNeXt，E2 为带 OP/CC/MC 且 `lambda_tv=0` 的模型，E3 开启 TV。E0 为外部 CFNOILT，记录权重或训练来源；E1–E3 以同一训练流程控制变量。
- 256×256 输入按 Appendix B.4 从 1024×1024 使用不重叠 4×4 平均池化获得，目标与参考掩模遵循一致的空间映射。Stage 2 默认将连续预测可微上采样到 2048×2048，匹配原尺度目标及模拟器。缩小模拟网格的实验须验证光学核配置与物理坐标映射，并记录协议差异。

## 4. 评估与设备兼容

- 256×256 和 1024×1024 模型统一在 2048×2048 原始网格评估，按 1 nm 像素间距计，每像素面积 1 nm²。先以双线性插值（`align_corners=False`）放大连续掩模，再严格按 `>0.5` 二值化。给 LithoBench `evalRaw()` 或其等价包装传入已在原网格的二值掩模，复用相同模拟器、`Basic` 和 `EPEChecker` 的 `scale=1` 口径。上游内部默认近邻插值，与本项目指定的预处理差异须随结果标明。
- L2 为二值标称胶图与目标图的像素平方误差之和。PVB 为两个工艺角二值胶图不一致的像素数。按上游边缘采样和容差输出 `EPE_in`、`EPE_out` 与总和，单位为违例计数。训练 MSE 均值与测试 L2 求和分别记录。
- Shot Count 使用同一原尺度二值掩模，复用 LithoBench `shots()` 的最近邻重采样计数口径，显式指定 `shape=(256,256)`，对应论文 Table 6。L2、PVB、EPE 仍使用 2048×2048。C++ 扩展无法编译时使用纯 Python 矩形分解或形态学复杂度代理，以独立字段（如 `shot_count_proxy`）记录方法与分辨率。原生计数缺测时留空。可在 ICCAD2013 单列上游近邻预处理对照。
- 记录逐样本推理耗时，使用单图批次、预热、单调计时器和设备同步，标明实际设备、预热次数、计时边界与 CPU 回退。若统计插值、模拟和指标计算耗时，单独记录评估耗时。
- 设备自动探测顺序为 `cuda → mps → cpu`，项目代码禁止硬编码 `.cuda()`。在实际设备和 dtype 上探测 `torch.fft.fft2`、`complex64` 及训练路径反向传播支持；MPS 不支持时，仅将相关算子、输入和必要的光学核移到 CPU，保留 autograd 并将结果移回原设备。记录回退和测试结果。

## 5. 工程分工与可追溯性

- `configs/` 保存原始与解析后配置规范，随机种子用于 Python、NumPy、PyTorch、数据划分及加载器，保存实际样本清单和训练步数。固定 `external/lithobench/` 的上游提交，登记模拟器配置和光学核来源。
- `src/models/` 管理模型与消融；`src/training/` 管理可微训练和损失；`src/evaluation/` 管理原尺度评估与计时。`tests/` 覆盖复卷积数值、形状、两阶段梯度、插值/阈值边界、MPS 回退及 PySpark 作业。
- `src/spark_jobs/` 完成版图台账、去重审计、图形密度/周长/角点特征、Parquet 落盘及逐样本指标关联，用固定分桶规则分析光刻质量和可制造性。`app/` 的 Streamlit 看板消费已落盘数据。模拟合格率应写明规则并标为良率代理。
- `artifacts/` 保存清单、Parquet、日志、权重、逐样本评估 CSV 和图表，并按运行 ID 留存。`docs/` 保存环境实测、复现细节、实验报告与 5 页 PPT 素材。每次运行记录配置版本、来源版本、设备、样本数、种子及产物路径。

## 6. 本地与云端职责

- Mac 运行开发、单测、小样本冒烟、PySpark 分析和 Streamlit 展示。完整数据下载、全量特征提取及大规模训练在 Linux NVIDIA GPU 执行，支持 Google Colab Pro 和 AutoDL。使用 `requirements-local.txt` 与 `requirements-cloud.txt`；云端沿用基础镜像的 CUDA PyTorch。
- 使用 `LITHOBENCH_DATA_ROOT` 与 `OPTICO_ARTIFACTS_ROOT` 覆盖项目相对默认路径 `data/` 与 `artifacts/`。AutoDL 开工前将两者导向数据盘，默认约定为 `/root/autodl-tmp/lithobench_data` 和 `/root/autodl-tmp/optico_artifacts`。完整数据与大权重必须在数据盘，项目代码禁止写死本机绝对路径。Colab 将原始数据解压到 VM 本地 SSD，并将检查点、日志、评估和打包产物写入已挂载的 Drive。
- 仿真在本地以 micro batch 1 验证前向与反向。训练变更 micro batch 时同步调整梯度累积，登记实际参数更新步数。Smoke Dataset 只服务开发、单测与显式 `--smoke` 的工程训练/评估验收。冒烟必须使用独立产物路径和划分标记，禁止用于正式训练、调参或实测表。

- 两端的有效批量均为 8。Colab 按显存覆写 micro batch 和梯度累积，CUDA 的 DataLoader 自动使用 pinned memory，并在有 workers 时复用进程。CUDA 训练的原尺度仿真按单图控制 FFT 内存，保持微批次的样本均值与梯度累积口径。跨 GPU 续跑时逐轮记录加载参数，逐图记录评估设备。

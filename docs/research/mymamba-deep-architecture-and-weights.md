# 远程 `MyMamba` 保留模块架构、`experiments/` 代码结构与权重格式深度调研报告

- **调研对象**：`15498:~/autodl-tmp/MyMamba`（严格只读访问；所有 PyTorch 权重检查均以 `CUDA_VISIBLE_DEVICES=""`、`map_location="cpu"` 运行于 `/root/autodl-tmp/package/mymamba/bin/python`，未申请 GPU 显存，未干扰在跑任务 `experiments/run_defended_prefix.py`）
- **关联议题**：Research Ticket #6（承接 Ticket #4 粗盘点 [mymamba-coarse-inventory.md](file:///d:/MyFile/SharedFolder/Website-Fingerprinting-Attack/docs/research/mymamba-coarse-inventory.md) 与 Ticket #7 架构决策 [0001-self-contained-model-directories.md](file:///d:/MyFile/SharedFolder/Website-Fingerprinting-Attack/docs/adr/0001-self-contained-model-directories.md)、[0002-unified-training-framework-over-isolated-experiments.md](file:///d:/MyFile/SharedFolder/Website-Fingerprinting-Attack/docs/adr/0002-unified-training-framework-over-isolated-experiments.md)，为 Ticket #8 迁移实施提供精确接口与权重不变式依据）
- **调研日期**：2026-12-21（远程文件系统基准时间）
- **排除边界**：严格跳过 `model/CUMUL/`、`run_configs/CUMUL/`、早中期 Mamba 探索线（`Mamba3*`、`*_MC`、`MambaPrint_MP`、`MambaCNNDownAlign`、`CountMamba_MC`、`layer/*_MC.py` 等）、`dataset/tor/`、`dataset/ConvertTor2MyInput.py`、`tests/test_tor_*.py`、根目录 `*_COMMANDS*.txt`、`demo_stepwise.py`、`experiments/shutdown_after_batch.py`、`experiments/cleanup_residuals_*.json`、`experiments/*/reports/*/source_snapshot/`、`experiments/*/provenance/`、`distributed` 软链、`.claude/`、`CLAUDE.md`。

---

## 第一部分：旧版主干与保留外围模块接口分析

### 1.1 `run.py`（464 行）

- **职责**：旧版统一 CLI 入口，解析 `argparse` 参数，固定设备环境（`CUDA_VISIBLE_DEVICES="0"`、`cudnn.benchmark=True`、`allow_tf32=True`），设置多种子循环（`itr_seed = args.seed * ii`），通过 `get_setting(args, ii)` 生成实验目录名，调用 `resolve_checkpoint(args, setting)` 加载已有权重，并调度 `Exp_Classification` 执行 `train()` 与测试。
- **核心问题与迁移改造点**：
  1. **参数严重膨胀**：`run.py` 中 L178–L275 堆砌了大量专属于被排除模型（`Mamba3*`、`*_MC`、`MambaPrint_MP`）的 CLI 参数（如 `--ln_groups_MC`、`--readout_MC`、`--prefix_sampling_mode_MC`、`--downsample_MC`、`--attention_MC`、`--readout_MP` 等）以及硬编码的 `FIXED_SECONDS_MODELS_MC` / `run_test_MC` / `util.run_manifest_MC` 调用（L366–L425）。新仓应全部剥离这些探索期参数，仅保留通用训练/数据/评估参数与保留模型所需少量配置。
  2. **隐式 `Exp` 分派缺失**：旧版 `run.py` L401 硬编码 `Exp = Exp_Classification`，从未接入 `Exp_Holmes`（旧版 Holmes 需单独脚本或手动切换）。按 Ticket #7 蓝图，新仓仅保留单一 `exp/exp_classification.py` + 轻量模型钩子，彻底统一入口。
  3. **默认 `data` 选项受限**：旧版 `--data` 仅声明 `choices=['MTAF', 'IncrementalMTAF']`（L32），未包含 `HolmesTAF` 或新仓的 `ExactTimePrefix` 数据集类型；新仓应与 `data_provider/data_factory.py` 的注册表保持单一事实来源。

> 来源：`15498:~/autodl-tmp/MyMamba/run.py`（L1–L464）。

---

### 1.2 `exp/`：`exp_basic.py`、`exp_classification.py`、`exp_holmes.py`

#### `exp/exp_basic.py`（46 行）
- 在 `Exp_Basic.__init__` 中硬编码 `self.model_dict`（原含 24 个模型，其中 14 个为需剥离的探索模型，10 个为保留旧版模型含 `MultiTabRF`，不含 `STMWF`）。
- 构造函数立即执行 `self.model = self._build_model().to(self.device)`。新仓建议改为从 `model/__init__.py` 动态/统一注册 11 个保留模型（`MultiTabRF` 作为 `RF` 变体）。

#### `exp/exp_classification.py`（520 行）
- **隐式契约（需特别注意）**：`_build_model()`（L32–L45）先调用 `self._get_data(flag='TRAIN')`，**依赖 `Dataset.__init__` 反向写回 `args.num_class`、`args.num_tabs`、`args.seq_len`、`args.wtcm_num_rows`**，然后再实例化 `self.model_dict[self.args.model](self.args)`。即使在 `is_training=False` 时，也会先构造一次 `TRAIN` Dataset 仅为了填充 `args` 元信息。新仓应改为显式读取数据集元数据字典（如 `dataset.metadata`）而非静默修改 `args`。
- **训练循环（`train()`, L54–L290）**：
  - 支持 AMP（`torch.amp.autocast('cuda')` + `GradScaler('cuda')`）、梯度累积（`gradient_accumulation_steps`）、梯度裁剪（`clip_grad_norm_`）、`EarlyStopping`（单标签监控 `F1`，多标签监控 `AP@{num_tabs}`）和 `LearningRateScheduler`。
  - **模型前向签名**：调用 `self.model(batch_x, padding_mask, batch_index=i)`（验证/测试调用 `self.model(batch_x, padding_mask)`）。
  - **探索期污染**：L113–L125 存在 `MambaPrint` 和 `*_MC` 的 `feature_mask_MP` / `feature_mask_MC` 硬编码分支；L416–L520 的 `fixed_seconds_test_MC` 依赖 `data_provider.tail_flush_MC` 和 `CountMamba_MC`。新仓应删除 `fixed_seconds_test_MC` 与 `MambaPrint`/`*_MC` 分支，但保留 `CountMambaCNN` 所需的 `feature_mask` 多位置 K50 监督钩子。
- **保存/加载格式**：`EarlyStopping.save_checkpoint` 直接执行 `torch.save(model.state_dict(), checkpoint_path)`（保存纯 `OrderedDict`）；`run.py` 通过 `resolve_checkpoint` 使用 `torch.load(load_path)` 直接 `exp.model.load_state_dict(state_dict)`。

#### `exp/exp_holmes.py`（251 行）与退役吸收清单
`exp_holmes.py` 与 `exp_classification.py` 存在 **4 处精确差异**，均可通过轻量钩子（如 `Model` 可选协议或 `exp` 策略钩子）完全吸收到单一 `exp_classification.py` 中，从而退役 `exp_holmes.py`：

| 差异点 | `exp_holmes.py` 实现细节 | 新仓吸收位置 |
| --- | --- | --- |
| 1. 测试期仍需 `train_data` | `_build_model()` 在训练与测试模式下都加载 `TRAIN` 数据集，用于计算类别质心（L37–L45） | `exp_classification.py`：当模型声明 `requires_prototypes = True`（或实现 `fit_prototypes` 钩子）时，在 `vali()`/`test()` 前构建训练集原型 |
| 2. 输出为 embedding 而非 logits | 模型输出 `(B, 128)`（`EMB_SIZE=128`），训练损失直接为 `SupConLoss(embeddings, label.view(-1))`（L93–L94），无时间步采样 | `util/get_criterion.py`（或模型 `compute_loss` 钩子）直接返回 `SupConLoss` |
| 3. 质心构建与余弦相似度分类 | `_build_centroids()` 用不打乱的 `train_data` DataLoader 遍历样本，调用 `util/get_prototype.py` 的 `build_centroids`（L2 归一化后按类求均值再 L2 归一化），再用 `classify_by_centroid` 计算 `emb_norm @ centroids.T`（余弦相似度矩阵，可视为等效 logits） | 将 `build_centroids` / `classify_by_centroid` 吸收为 `Holmes` 模型的评估钩子（输出 `(B, num_class)` 余弦相似度作为 logits，即可**直接复用**统一的 `util/get_metrics.py`、`dump_probs` 和 `early_stage_test`，无需单独 `holmes_metrics`） |
| 4. 仅支持单标签 | `if self.num_tabs != 1: raise ValueError(...)`（L42） | 在 `Holmes.Model.__init__` 中校验 |

> 来源：`15498:~/autodl-tmp/MyMamba/exp/exp_basic.py`、`exp/exp_classification.py`、`exp/exp_holmes.py`、`util/get_prototype.py`。

---

### 1.3 `data_provider/` 模块审计

- **`data_provider/data_factory.py`（107 行）**：
  - 注册 `data_dict = {'MTAF': MTAFLoader, 'HolmesTAF': HolmesTAFLoader, 'IncrementalMTAF': IncrementalMTAFLoader}`。
  - `custom_collate_fn` 将 `(features, labels, masks)` 堆叠为 `(X, targets, padding_masks)`。
  - `DataLoader` 配置：`drop_last=(flag in ['train', 'TRAIN'])`（仅训练丢弃尾批，验证/测试保留全量），`pin_memory=True`，`persistent_workers=(num_workers > 0)`，`prefetch_factor=12`。
  - **可移除的 `_MC` 分支**：L41–L44（`pareto_window_MC` 导入 `mtaf_window_MC.py`）、L75–L90（`collate_train_crop_MC`，硬编码仅限被排除的 `MambaCNN`）、L93（`tail_flush_npz_MC`）。
- **`data_provider/data_loader.py`（485 行）**：
  - 包含 3 个核心 `Dataset`：`MTAFLoader`（支持 `.h5` 与 `.npz`，输出 `X:(L,C)`、`y`、`mask:(L,)`）、`IncrementalMTAFLoader`（流式增量 H5 加载器）、`HolmesTAFLoader`（加载 `(N, 3, 2, 2000)` TAF H5）。
  - **重要发现**：`MTAFLoader.__getitem__` 中仍保留了在线 `use_time_shift`、在线 `num_aug > 1` 随机前缀截断、以及 `early_test_percent` 截断。按新仓 4 阶段流水线，在线随机前缀截断应与 `experiments/` 的**精确原始时间前缀缓存**（`TimePrefixDataset` / `ATOMDataset` / `CanonicalPrefixDataset`）统一，保证 `data_provider/` 为纯只读加载层。
- **`tail_flush_MC.py` 与 `mtaf_window_MC.py` 依赖核查**：
  - 全局 `grep`（排除 `*_MC.py`）确认：两文件仅被 `exp/exp_classification.py:426`（`fixed_seconds_test_MC`）、`data_provider/data_factory.py:42`（`pareto_window_MC`）、`data_provider/data_loader.py:214,236`（`tail_flush_npz_MC`）及 `tests/test_data_factory_tail_batch.py:35-36`（mock patch）引用。
  - **11 个保留模型均不依赖这两个文件**，可随 `_MC` 探索线彻底删除。

> 来源：`15498:~/autodl-tmp/MyMamba/data_provider/data_factory.py`、`data_provider/data_loader.py` 及 `grep` 核查。

---

### 1.4 `util/` 全部 16 个文件审计与分类

| 文件名 | 行数 | 功能摘要 | 保留模型/框架引用 | 硬编码模型名 | 迁移处置建议 |
| --- | --- | --- | --- | --- | --- |
| `auxiliary_test.py` | 185 | 训练进度/输出分布/NaN/零梯度/显存诊断打印 | `exp_classification.py`、`exp_holmes.py`、`tests/test_countmamba_training_recovery.py` | 无 | **保留并精简**（移除仅用于旧 Mamba3 的 `ffn_clamp_perepoch`、`print_gating_values_perepoch`、`print_cls_token_stats_perepoch`） |
| `dump_probs.py` | 23 | 导出测试集预测概率与标签到 `.npz` | `exp_classification.py` | 无 | **保留**（供 `scripts/` 论文画图与 PR-AUC 表使用） |
| `get_checkpoint.py` | 52 | 解析 checkpoint 路径、加载权重、从 `test_results.txt` 正则提取历史最佳 `F1`/`AP@K` | `run.py` | 无 | **保留并升级**（需支持 `weights_only=True` 与解包 `best.pt` 字典格式） |
| `get_criterion.py` | 22 | 按 `args.model` 和 `num_tabs` 返回损失函数（`Holmes` → `SupConLoss`；`num_tabs>1` → `MultiLabelSoftMarginLoss`；单标签 → `LabelSmoothingCrossEntropy` 或 `CrossEntropyLoss`） | `exp_classification.py`、`exp_holmes.py` | `Holmes` | **保留**（需补充 `STMWF` 的 `BCEWithLogitsLoss` 或交由模型钩子提供） |
| `get_loss.py` | 110 | `get_train_loss`（支持多标签 smoothing、CountMamba 3D 输出 K50 随机位置采样、`MambaPrint`/`_MC` 掩码采样）与 `get_test_loss` | `exp_classification.py` | `MambaPrint`、`CountMamba` | **保留并重构**（删除 `feature_mask_MP` 与 `_MC` 探索分支；保留通用的 `feature_mask` valid-only K50 监督，统一 `CountMamba` 与 `CountMambaCNN`） |
| `get_metrics.py` | 270 | `get_metrics`、`metric_{accuracy,recall,precision,f1,tpr,fpr,p_ap}`、`micro_pr_curve`、`micro_average_precision`、`reliability_curve`、`expected_calibration_error` | `exp_classification.py`、`util/get_prototype.py`、`run_configs/plot_*.py` | 无 | **保留**（核心评估库；可吸收 `experiments/CountMambaCNN_ATOM18/atom18/util/training.py` 的快速向量化混淆矩阵计算，与 `experiments/tests/test_single_label_confusion_metrics.py` 对齐） |
| `get_optimizer.py` | 240 | 构建优化器（`AdamW`/`Adam`/`RAdam`/`Adamax`/`RMSprop`）、`_should_not_decay`（bias/1D/norm/`_no_weight_decay` 不衰减）与可选分层学习率衰减（LRD） | `exp_classification.py`、`exp_holmes.py` | **硬编码 24 个模型名**（含全部探索模型） | **保留并重构**（移除 14 个探索模型分支；改为仅保留 11 个模型或由模型提供 `no_weight_decay()` / `layer_id()` 协议，默认 `use_layer_decay=False` 时无需硬编码模型名） |
| `get_prototype.py` | 62 | `build_centroids`、`classify_by_centroid`、`holmes_metrics` | `exp_holmes.py` | `Holmes` | **吸收进 `model/Holmes/`**（作为 Holmes 专属原型分类辅助模块，不再留在全局 `util/`） |
| `get_setting.py` | 114 | 根据 `args.model` 拼接 checkpoint/results 目录名 `setting` | `run.py`、3 个 `tests/test_countmamba*.py` | **硬编码 23 个模型名**（含全部探索模型） | **保留并重构**（清理 14 个探索模型分支，补充 `STMWF`，统一目录命名模板） |
| `guard_layer.py` | 81 | 逐层 NaN/Inf 调试守卫装饰器 | **0 处保留代码引用**（仅被旧 Mamba3 探索代码使用） | 无 | **删除** |
| `learning_rate.py` | 127 | `EarlyStopping` 与 `LearningRateScheduler`（`cosine`/`custom`/`constant`，含 `cosine_hold_until_MC`） | `exp_classification.py`、`exp_holmes.py` | 无 | **保留并精简**（移除 `cosine_hold_until_MC` 探索逻辑） |
| `output_redirection.py` | 31 | `TeeOutput` 将 stdout 同时输出到终端与 `process.txt` | `run.py` | 无 | **保留** |
| `print_args.py` | 38 | 打印训练参数摘要 | `run.py` | `Mamba3CM`（注释与分支） | **保留并清理**（移除 `Mamba3CM` 专属打印段） |
| `result.py` | 69 | 格式化打印与写入 `test_results.txt` / `result_classification.txt` | `exp_classification.py`、`exp_holmes.py` | 无 | **保留** |
| `run_manifest_MC.py` | 621 | 记录 `_MC`/`_MP` 运行配置快照与 git 状态 | `run.py:415`、2 个 `tests/test_countmamba*.py` | 大量 `*_MC`/`Mamba3*`/`MambaPrint` | **删除**（新仓由干净的 `exp` 配置落盘替代，不保留 621 行 `_MC` manifest 逻辑） |
| `str2bool.py` | 9 | `argparse` 布尔参数解析 | `run.py`、`dataset/convert*WTCM.py` | 无 | **保留** |

> 来源：`15498:~/autodl-tmp/MyMamba/util/*.py` 及跨目录 `grep` 核查。

---

### 1.5 `dataset/defense/` 6 种防御实现审计

所有 6 种防御均作用于**原始 trace 文本文件**（每行 `timestamp\tsigned_length`，tab 分隔，文件名 `{class}-{instance}`），不依赖 PyTorch 或任何模型代码，可直接平迁至新仓顶层 `defense/`：

| 防御 | 入口文件 | 输入 / 输出格式 | 外部依赖 | 关键特性与迁移注意 |
| --- | --- | --- | --- | --- |
| **FRONT** | `dataset/defense/front/main.py`（262 行）+ `constants.py` + `config.ini` | 目录 `raw-data/` → 目录 `FRONT/`（888 字节 dummy 包，无时延） | `numpy`, `pandas`, `matplotlib`, `configparser`, `multiprocessing` | 使用相对路径导入 `constants` 与 `config.ini`（原需 `cd` 到目录运行），迁移后应支持包内相对导入或 `Path(__file__).parent` |
| **RegulaTor** | `dataset/defense/regulartor/regulator_sim.py` + `defense_utils.py` | 目录 `raw-data/` → 目录 `RegulaTor/`（指数衰减下载速率调节，有带宽与时延开销） | `numpy`, 标准库 | 同上，需确保 `defense_utils` 包内导入不依赖 CWD |
| **Tamaraw** | `dataset/defense/tamaraw/tamaraw.py`（326 行）+ `constants.py` + `overheads.py` | 目录 `raw-data/` → `.cell` 文件（固定速率与长度填充） | `numpy`, `tqdm`, 标准库 | 输出为 `.cell` 格式（配套 `dataset/convert_tamaraw.py` 解析） |
| **TrafficSilver** | `dataset/defense/trafficsilver/simulator.py`（574 行）+ `multipath.py` + `circuits_latencies_new.txt` | 目录 `raw-data/` → `BD`/`RB`/`BWR` 三种分流目录（`--s in_and_out` / `round_robin` / `batched_weighted_random`） | `numpy`, `tqdm`, `natsort`, `noise` | 依赖同目录数据文件 `circuits_latencies_new.txt` 与第三方库 `natsort`、`noise`（需在 `requirements.txt` 显式列出或隔离为可选依赖） |
| **WTF-PAD** | `dataset/defense/wtfpad/main.py`（158 行）+ `adaptive.py` + `histograms.py` + `pparser.py` + `constants.py` + `overheads.py` + `config.ini` | 目录 `raw-data/` → 目录 `WTFPAD/`（自适应直方图插入 dummy 包，无时延） | `numpy`, `scipy`, `tqdm`, `configparser` | 需包内导入并定位 `config.ini` |
| **LAD** | `dataset/defense/lad/main.py`（283 行）+ `test_lad.py`（138 行） | `fit`（仅从 `TRAIN_trace_ids.txt` 拟合有符号包长 top-k 频次表 `lad_profile.json`）+ `apply`（支持 `insert` / `split`，固定 seed、确定性每 trace 哈希种子 `sha256(defense_seed + NUL + raw_basename)`） | **纯 Python 标准库**（`argparse`, `bisect`, `collections`, `concurrent.futures`, `hashlib`, `json`, `pathlib`, `random`） | 实现最规范且自带完整 `unittest`（`test_lad.py`）；`experiments/shared_prefix/defended.py` 与 `experiments/CountMambaCNN_ATOM18/atom18/data/defended.py` 均对其 SHA-256 哈希做严格认证 |

> 来源：`15498:~/autodl-tmp/MyMamba/dataset/defense/{front,lad,regulartor,tamaraw,trafficsilver,wtfpad}/`。

---

### 1.6 `dataset/` 与 `experiments/` 前缀协议及离线增强逻辑

旧版与 `experiments/` 存在两套数据准备体系，新仓 `dataset/` 需清晰分层承载：

1. **旧版通用与分模型转换器（`dataset/`）**：
   - 通用脚本：`convertDF2NPZ.py`（raw zip → NPZ）、`combine_npz.py`（合并闭集+开集 NPZ）、`convertDF2MTAF.py`（17 通道 MTAF H5，含 numba 加速）、`convertARES2MTAF.py`（12 通道多标签 MTAF H5）、`convertDF2WTCM.py` / `convertARES2WTCM.py`（多尺度 WTCM H5）、`convert_tamaraw.py`（`.cell` → 2 通道 H5）。
   - 9 个分模型子目录（`dataset/{ARES,AWF,CountMamba,DF,Holmes,RF,TMWF,TikTok,VarCNN}/`）：每个目录含 `generate_df_datasets.py` + `convertNPZ2H5.py`（另 `dataset/CountMamba/test_tam.h5` 为历史遗留测试文件，迁移时勿复制）。其中 `AWF`/`TikTok`/`VarCNN`/`ARES`/`TMWF` 的特征转换器仍为 5 个早期基线的权威数据源。
2. **新版精确原始时间前缀共同源协议（`experiments/DF/df/data/common_prefix.py` 与 `experiments/shared_prefix/defended.py`）**：
   - **无防御协议 `undefended-first5000-native-exact-time-v2`**（定义于 `common_prefix.py`，207 行）：固定 DF 95 类、split seed `2026`（84,674 / 10,528 / 10,528）、文件原始顺序前 5000 条记录、原始 `float64` 时间戳；`cutoff(min, max, p) = min + (p/100)*(max - min)`（`p=100` 取精确 `max`）；共同源 H5 存储 `records:(N,5000,2) float64`、`y`、`last_indexs`、`min_times`、`record_counts`、`source_trace_id`、`parent_trace_id`，并附带 `split_manifest.json` 与 `dataset_manifest.json` 的全链路 SHA-256 校验。
   - **有防御协议 `defended-first5000-native-exact-time-v1`**（定义于 `experiments/shared_prefix/defended.py`）：覆盖 `BD`/`RB`/`BWR`/`WTF-PAD`/`RegulaTor`/`LAD`，以既有 ATOM18 缓存为锚点逐条认证 `archive_member`、`split`、`class_id` 及 LAD `lad_profile.json`（seed0、TRAIN-only top-700、insert 20%）。
   - **各模型原生特征缓存器**：`experiments/{DF,RF,CountMamba,STMWF}/.../data/feature_cache.py` 与 `experiments/CountMambaCNN_ATOM18/atom18/data/{representation,time_index,prepare_df,defended}.py` 均从共同原始源按 `p%` 原始时间截断后再提取原生特征，彻底消除旧版在分桶/降采样后再按列截断带来的时间错位。
3. **Holmes 离线 RF 代理 + DeepLiftShap 增强（`experiments/Holmes/holmes/prepare.py` + `local_sources/prepare_augmentation.py` + `RF_model.py`）**：
   - **流程**：① 从共同原始源 `TRAIN.h5` / `VALID.h5` 分块提取 2×1000 RF 时序直方图特征；② 训练 `RF_model` 代理分类器并保存最佳权重（`RF_IS/max_f1.pth`）；③ 使用 `captum.attr.DeepLiftShap` 在代理模型上计算每类有效时间区间（effective ranges）；④ 为每条 `TRAIN` 样本生成 `num_aug` 个增强前缀副本 + 1 条完整副本，流式转为 `(3, 2, 2000) float32` 的 Holmes TAF H5；⑤ `TEST.h5` 额外内嵌 `records:(N,5000,2) float64` 供评测期精确时间过滤后现场转 TAF。
   - **注意**：`prepare.py` 使用 `multiprocessing.get_context('spawn')` 避免在 CUDA 初始化后 fork 死锁，且明确区分 `taf_origin='keep_zero'` 与历史偏移诊断。

> 来源：`15498:~/autodl-tmp/MyMamba/dataset/*.py`、`experiments/DF/df/data/common_prefix.py`、`experiments/shared_prefix/defended.py`、`experiments/Holmes/holmes/prepare.py`、`experiments/Holmes/holmes/local_sources/prepare_augmentation.py`。

---

### 1.7 `scripts/` 与 `tests/` 候选清单与分类

#### `scripts/` 候选（来自 `run_configs/`）
| 源文件 | 行数 | 用途 | 处置 |
| --- | --- | --- | --- |
| `run_configs/compute_pr_auc_table.py` | ~120 | 基于 `probs_dump/` 计算各方法 PR-AUC 汇总表 | **迁入 `scripts/`** |
| `run_configs/compute_incremental_table.py` | ~150 | 增量流式推理结果汇总表 | **迁入 `scripts/`**（去硬编码 `ConvMamba` 别名或可配置化） |
| `run_configs/rank_incremental_thresholds.py` | ~120 | 在 VALID 上筛选增量推理置信度阈值 | **迁入 `scripts/`** |
| `run_configs/incremental_inference.py` | ~200 | 逐时间步增量推理导出 `probs_dump/incremental/` | **迁入 `scripts/`**（适配 `CountMambaCNN.step()` / `CountMamba`） |
| `run_configs/plot_early_stage_accuracy.py` | 91 | 论文早阶段准确率曲线图 | **迁入 `scripts/`** |
| `run_configs/plot_incremental_thresholds.py` | 195 | 增量推理阈值四联图 | **迁入 `scripts/`** |
| `run_configs/plot_multitab_pr.py` | 102 | 闭集/开集 2~5 tab PR 曲线 | **迁入 `scripts/`** |
| `run_configs/plot_per_class_f1_boxplot.py` | 137 | Undefended/BWR/RegulaTor 逐类 F1 箱线图 | **迁入 `scripts/`** |
| `run_configs/plot_undefended_pr.py` / `plot_undefended_pr_logerror.py` | 119 / ~120 | 固定 recall 下 `1-precision` 对数错误率图 | **迁入 `scripts/`**（合并去重） |
| `run_configs/dump_bwr_regulator_probs.sh`、`convmamba_early_stage_train.log`、`generated_run.{py,sh}` | — | 一次性脚本/日志/自动生成产物 | **丢弃** |

#### `tests/` 候选分类（非 Tor 测试，区分长生命周期可复用测试 vs 一次性脚本）
| 测试文件 | 行数 | 测试内容 | 分类与迁移建议 |
| --- | --- | --- | --- |
| `dataset/defense/lad/test_lad.py` | 138 | LAD 拟合/插入/拆分/确定性哈希单元测试 | **长生命周期 → 迁入 `tests/test_defense_lad.py`** |
| `tests/test_countmamba_cnn.py` | ~330 | CountMambaCNN 前向形状、因果一致性、与 `Mamba3` stand-in 的结构回归 | **长生命周期 → 重构后迁入 `tests/`**（移除对 `util.run_manifest_MC` 的测试段） |
| `tests/test_countmamba_cnn_causal.py` | 160 | CountMambaCNN 因果前缀注意力与 `step()` 流式推理等价性测试 | **长生命周期 → 重构后迁入 `tests/`**（移除 `run_manifest_MC` 导入） |
| `experiments/tests/test_single_label_confusion_metrics.py` | 50 | 单标签混淆矩阵与 macro-F1/Precision/Recall 数值一致性 | **长生命周期 → 迁入 `tests/`** |
| `experiments/shared_prefix/test_defended.py` | 338 | 共同有防御原始时间前缀源 + LAD profile 契约与哈希校验 | **长生命周期 → 迁入 `tests/`**（适配新 `dataset/` 路径） |
| `experiments/CountMambaCNN_ATOM18/tests/test_defended.py` | 191 | ATOM18 18 通道表示、`NativeTimeIndex` 与 `ATOMDataset` 单元测试 | **长生命周期 → 迁入 `tests/`** |
| `experiments/DF/tests/test_defended_native_sources.py` | 303 | DF/RF/CountMamba/STMWF 有防御原生特征适配器契约测试 | **长生命周期 → 迁入 `tests/`** |
| `experiments/Holmes/tests/test_defended_source.py` | 325 | Holmes 离线增强与 TAF `prepare` 契约测试 | **长生命周期 → 迁入 `tests/`** |
| `tests/test_data_factory_tail_batch.py` | 51 | 验证 `drop_last` 仅用于 TRAIN（但 mock 了 `mtaf_window_MC`） | **简化重构 → 迁入 `tests/`**（去掉 `mtaf_window_MC` patch） |
| `tests/test_countmamba_training_recovery.py` | 99 | 针对旧版 `run.py` AST 与训练恢复的专项测试 | **一次性/绑定旧版 → 丢弃**（新仓重写对应测试） |
| `experiments/tests/test_baseline_runtime.py`、`test_run_defended_prefix.py`、`test_runtime_optimizations.py`、`experiments/CountMambaCNN_ATOM18/tests/{smoke_defended_cuda,test_defended_cli,test_defense_launcher}.py` | — | 绑定 `experiments/` 隔离 CLI 与批量编排器的专项测试 | **仅作参考，不直接迁入**（其中 `smoke_defended_cuda.py` 的 CUDA 冒烟思路可沉淀为新仓可选 GPU smoke test） |

> 来源：`15498:~/autodl-tmp/MyMamba/run_configs/`、`tests/`、`experiments/tests/`、`experiments/*/tests/`、`experiments/shared_prefix/test_defended.py`。

---

## 第二部分：11 个保留模型自包含拆解评估

### 2.1 总览表：权威来源、外部依赖、输入输出契约与训练配方

| # | 模型名 | 权威源码位置 | 外部 / 第三方依赖 | 构造签名 | 输入张量 `(shape, dtype)` | `forward` 输出格式 | 原生训练配方（优化器 / LR / 调度 / 损失 / Batch / Epochs / Patience） | `exp_classification.py` 所需钩子 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **AWF** | `model/AWF/AWF.py`（60 行） | 仅 `torch` | `Model(args)`（读 `seq_len=3000`, `num_class`） | `(B, 3000, 1)`, `float32` | `(B, C)` logits | RMSprop, lr=`8e-4`, constant, CE / MultiLabelSoftMargin, bs=128, ep=150, pat=50 | 无（标准分类） |
| 2 | **TikTok** | `model/TikTok/TikTok.py`（85 行） | 仅 `torch` | `Model(args)`（读 `seq_len=5000`, `num_class`） | `(B, 5000, 1)`, `float32` | `(B, C)` logits | Adamax, lr=`2e-3`, constant, CE / MultiLabelSoftMargin, bs=128, ep=150, pat=50 | 无（标准分类） |
| 3 | **VarCNN** | `model/VarCNN/VarCNN.py`（108 行） | 仅 `torch` | `Model(args)`（读 `seq_len=5000`, `num_class`） | `(B, 5000, 2)`, `float32`（dir + time） | `(B, C)` logits | Adam, lr=`1e-3`, constant, CE / MultiLabelSoftMargin, bs=128, ep=150, pat=50 | 无（标准分类） |
| 4 | **ARES** | `model/ARES/ARES.py`（156 行） | `torch`, `numpy`, `einops`, `timm`（`DropPath`, `Mlp`, `trunc_normal_`） | `Model(args)`（读 `seq_len=10000`, `num_tabs`, `num_class`） | `(B, 10000, 1)`, `float32` | `(B, C)` logits（注意：`forward` 含 `np.random.randint(0, 2501)` + `torch.roll`） | Adam, lr=`5e-4`, constant, CE / MultiLabelSoftMargin, bs=80, ep=150, pat=50 | 无（标准分类；注：建议确认评测时是否保留原生随机 `roll`） |
| 5 | **TMWF** | `model/TMWF/TMWF.py`（161 行） | 仅 `torch`, `copy` | `Model(args)`（读 `seq_len=30720`, `num_tabs`, `num_class`） | `(B, 30720, 1)`, `float32` | `(B, C)` logits（对 `num_tabs` 个 query 输出取 `mean(dim=1)`） | Adam, lr=`5e-4`, constant, CE / MultiLabelSoftMargin, bs=128, ep=150, pat=50 | 无（标准分类） |
| 6 | **DF** | `experiments/DF/df/model/DF/DF.py`（73 行，与 `model/DF/DF.py` 字节一致） | 仅 `torch` | `Model(args)`（读 `seq_len=5000`, `num_class`） | `(B, 5000, 1)`, `float32` | `(B, C)` logits | Adam, lr=`2e-3`, constant, CE, bs=128, ep=150, pat=50, `num_aug=50`（在线时间前缀采样） | 无（标准分类） |
| 7 | **RF**（含 `MultiTabRF`） | `experiments/RF/rf/model/RF/RF.py`（97 行，与 `model/RF/RF.py` 字节一致） | 仅 `torch`, `math` | `Model(args)` / `MultiTabModel(args)`（读 `num_class`） | `(B, 1800, 2)`, `float32`（TAM 直方图） | `(B, C)` logits | Adam, lr=`5e-4`, constant, CE / MultiLabelSoftMargin, bs=200, ep=150, pat=50, `num_aug=50` | 无（标准分类；**结论：`MultiTabRF` 仅 10 行子类，应直接作为 `model/RF/` 内部变体**，按 `args.num_tabs > 1` 或显式 `MultiTabModel` 导出） |
| 8 | **Holmes** | `experiments/Holmes/holmes/model/Holmes/Holmes.py`（151 行，与 `model/Holmes/Holmes.py` 字节一致） | `torch`, `math`；训练期 `pytorch_metric_learning`（`SupConLoss`）；离线数据准备期 `captum`（`DeepLiftShap`） | `Model(args)`（无 `num_class` 依赖，固定 `EMB_SIZE=128`） | `(B, 3, 2, 2000)`, `float32`（TAF） | `(B, 128)` **L2 未归一化 embedding** | AdamW, lr=`5e-4`, constant, `SupConLoss(temperature=0.1)`, bs=256, ep=150, pat=50, `num_aug=1`（依赖离线增强 H5） | **原型评估钩子**：训练损失为 `SupConLoss`；验证/测试前遍历 `train_loader` 构建类别原型，输出余弦相似度 `(B, C)` |
| 9 | **CountMamba** | `experiments/CountMamba/countmamba/model/CountMamba/CountMamba.py`（621 行，与 `model/CountMamba/CountMamba.py` 字节一致） | `torch`, `numpy`, `math`, `einops`, `timm`（`DropPath`）, `mamba_ssm`（`RMSNormGated`, `mamba_split_conv1d_scan_combined`）, `causal-conv1d` | `Model(args)`（读 `wtcm_num_rows=8`, `seq_len=2700`, `num_class`, `num_tabs`, `num_aug`, `early_stage`） | `(B, 2700, 8)`, `float32` + `mask:(B, 2700) bool` | eval / 单位置：`(B, C)`；train & `num_aug>1`：`(B, L_out=450, C)` | AdamW, lr=`2e-3`, wd=`0.01`, cosine, `LabelSmoothingCrossEntropy(0.1)`, bs=200, ep=150, pat=50, `num_aug=50`（3D 输出随机采 K50 位置） | **多位置 K50 监督钩子**：3D 输出 `(B, L_out, C)` 按下采样 `padding_mask` 采样 K50 有效位置计算 CE |
| 10 | **CountMambaCNN** | `experiments/CountMambaCNN_ATOM18/atom18/model/countmambacnn.py`（278 行）+ `atom18/layers/*.py`（8 文件） | `torch`, `numpy`, `math`, `einops`, `timm`（`DropPath`）, `mamba_ssm`（`RMSNormGated`, `mamba3_siso_combined`）, `triton` | `Model(args)`（读 `seq_len=8192`, `wtcm_num_rows=18`, `num_class=95`, `dropout=0.1`, `droppath=0.2`, `num_aug=50`, `num_tabs=1`, `count_pre_ln=True`, `count_attention_pools='16,4'`） | `(B, 8192, 18)`（ATOM18; 旧版 MTAF 为 17）, `float32` + `mask:(B, 8192) bool`（严格左对齐非空前缀掩码） | eval：`(B, C)`；train & `num_aug>1`（或 `return_per_step=True`）：`(B, 512, C)`；另有因果流式接口 `step()` | AdamW（norm/bias/1D 不衰减）, lr=`2e-4`, wd=`0.05`, warmup=10 + cosine, `F.cross_entropy(label_smoothing=0.05)`, bs=64×accum=2, AMP=True, grad_clip=1.0, ep=150, pat=50 | **Valid-only K50 监督钩子**：调用 `model.feature_mask_MC(mask, logits.shape[1])`（每样本仅从有效特征位无放回采至多 50 个位置，直接求均值 CE） |
| 11 | **STMWF** | `experiments/STMWF/stmwf/net/{BertExtract,BertFeatures}.py` + `net/TransformerDecoder/{Decoder,DecoderBlock}.py` + `Util/utils.py` | `torch`, `numpy`, `math`, `einops`, `timm`（`DropPath`, `Mlp`）；**`d2l` 仅在 `Util/utils.py:20` 用到 1 处 `d2l.sequence_mask`**（且 `BertExtract` 运行时未调用 `masked_softmax`），可直接用 5 行纯 PyTorch 函数替换，**彻底消除 `d2l` 依赖** | 原为 `BertExtract(num_hidden=256, label_size=100)`；新仓需封装 `Model(args)`（**必须保留默认 `author_output_classes=100` 以兼容现有权重**） | `(B, 10000, 1)` 或 `(B, 1, 10000)`, `float32`（signed `1+IAT`；`BertExtract` 内部要求 `(B, 1, 10000)`，新 `Model.forward` 应兼容 `(B, L, 1)` 并 `permute(0,2,1)`） | **二元组 `(main, auxiliary)`**，各为 `(B, 100)`（评估时取 `main[:, :num_class]`） | **两阶段训练**：Stage 1 pretrain 200 ep (Adam, lr=`1e-3`) → 加载最佳 checkpoint → Stage 2 fine-tune 20 ep (Adam, lr=`1e-4`)；`BCEWithLogitsLoss(main, one_hot_100) + 0.5 * BCEWithLogitsLoss(aux, one_hot_100)`；bs=128, `num_aug=50` | **双输出辅助损失 + 两阶段训练钩子**：`compute_loss` 支持 `(main, aux)` 与 100 维 one-hot BCE；`exp` 支持可选 `fine_tune_epochs`/`fine_tune_lr` 第二阶段；eval 裁剪 `main[:, :num_class]` |

> 来源：各模型源码文件及 `experiments/*/configs/default.json`、`run_configs/*/experiments.py`、`experiments/*/requirements.txt`。

---

### 2.2 各模型自包含目录拆解方案（废除顶层 `layer/`）

遵循 Ticket #7（ADR-0001）约定：每个 `model/<ModelName>/` 在 `__init__.py` 导出 `Model`，保持 `model.py` 清晰精炼，子组件按自然语义拆分到同级文件，**不强制 `layers/` 命名，不跨模型导入**（`CountMambaCNN` 不再从 `model.CountMamba` 导入 `PatchEmbed`/`CausalCNN`，自带精简版 `stem.py`）。

| 模型目录 | 建议文件结构 | 说明 |
| --- | --- | --- |
| `model/AWF/` | `__init__.py`, `model.py` | 仅 60 行，单文件足够清晰 |
| `model/TikTok/` | `__init__.py`, `model.py` | 仅 85 行（含 `ConvBlock`），单文件清晰 |
| `model/VarCNN/` | `__init__.py`, `model.py` | 108 行（`DilatedBasic1D`, `Encoder`, `Model`），单文件清晰 |
| `model/ARES/` | `__init__.py`, `model.py`, `attention.py` | `attention.py`（`TopMAttention`, `MHSABlock`, `TopMMHSA`），`model.py`（`ConvBlock1d`, `LocalProfiling`, `Model`） |
| `model/TMWF/` | `__init__.py`, `model.py`, `transformer.py` | `transformer.py`（`_TransformerEncoderLayer`, `_TransformerDecoderLayer`, `_Transformer`），`model.py`（`_ConvBlock`, `_Profiling`, `Model`） |
| `model/DF/` | `__init__.py`, `model.py` | 仅 73 行，单文件清晰 |
| `model/RF/` | `__init__.py`, `model.py` | 97 行，包含 `_RFBase`、`Model`（单标签）与 `MultiTabModel`（多标签变体，`__init__.py` 同时导出 `Model` 与 `MultiTabModel`，或在 `Model` 内按 `num_tabs` 分发但保持 `state_dict` 键名不变） |
| `model/Holmes/` | `__init__.py`, `model.py`, `prototype.py` | `model.py`（`ConvBlock1d/2d`, `Encoder1d/2d`, `Model`），`prototype.py`（吸收 `util/get_prototype.py` 的质心构建与余弦相似度分类） |
| `model/CountMamba/` | `__init__.py`, `model.py`, `stem.py`, `mamba2_block.py` | `stem.py`（`PatchEmbed`, `CausalCNN`, `ConvBlock1d`, `LocalProfiling`, `_get_1d_sincos_pos_embed`），`mamba2_block.py`（`Mamba2Block`），`model.py`（`Model` 组装与前向） |
| `model/CountMambaCNN/` | `__init__.py`, `model.py`, `stem.py`, `cnn_branch.py`, `mamba3_block.py`, `attention.py`, `downsample.py`, `head.py` | 完整自包含吸收 `atom18/layers/` 的 8 个文件（`CausalCNN` → `cnn_branch.py`、`Mamba3Block` → `mamba3_block.py`、`CrossChannelAttention`+`CausalCrossChannelAttention`+`CountMambaCNNCausal` → `attention.py`、`DownSample` → `downsample.py`、`HeadARES` → `head.py`、`CountStem`+`count_stem_helpers` → `stem.py`），**零外部 `layer/` 依赖** |
| `model/STMWF/` | `__init__.py`, `model.py`, `cnn_extract.py`, `decoder.py`, `attention.py` | `cnn_extract.py`（`CNNfeatureextract`, `SE_Block`），`attention.py`（`transpose_qkv`, `transpose_output`, `TopMultiAttention`, `TopMulticrossAttention`, `TopExtraAttention`），`decoder.py`（`Decoder`, `DecoderBlock`, `AddNorm`），`model.py`（`Model` 封装原 `BertExtract`，**不引入 `d2l`**） |

---

## 第三部分：远程 Checkpoint 格式普查与 Key-Only 重映射不变式

### 3.1 远程 Checkpoint 存储全景普查

1. **`experiments/*/checkpoints/`（共 42 个权重文件，为核心迁移资产）**：
   - `CountMambaCNN_ATOM18`：**7 个 `best.pt`**（1 无防御 `native_time_split2026_seed0` + 6 防御 `BD`/`RB`/`BWR`/`LAD`/`RegulaTor`/`WTF-PAD`）。
   - `CountMamba`：**7 个 `checkpoint.pth`**（1 无防御 + 5 防御 `BD`/`BWR`/`RB`/`RegulaTor`/`WTF-PAD` + 1 `LAD`）。
   - `DF`：**7 个 `checkpoint.pth`**（1 无防御 + 5 防御 + 1 `LAD`）。
   - `RF`：**7 个 `checkpoint.pth`**（1 无防御 + 5 防御 + 1 `LAD`）。
   - `STMWF`：**7 个 `checkpoint.pth`**（1 无防御 + 5 防御 + 1 `LAD`）。
   - `Holmes`：**7 个 `checkpoint.pth`**（1 无防御 `native_time` + 1 无防御 `holmes_native_origin` + 5 防御 `BD`/`BWR`/`RB`/`RegulaTor`/`WTF-PAD`；注：`LAD` 任务仍在排队/运行中）。
2. **`/root/autodl-fs/`**：
   - 仅存放数据集缓存与压缩包（`ATOM18_defended_native_time_batched_v1`、`DF_defended_shared_native_time_v1`、`DF_defended_model_features_v1`、`MyMamba_ConvMamba_Defense`、`*.zip`），**无 `.pt`/`.pth` 模型权重文件**（注：Holmes 的离线 RF 代理权重 `RF_IS/max_f1.pth` 位于数据准备产物目录内，不属于评估目标模型权重）。
3. **旧版根目录 `checkpoints/`（共 59 个子目录）**：
   - 59 个目录中 54 个属于被排除的探索线（`MambaCNN`: 36, `Mamba3ARES`: 10, `Mamba3MambaOnly`: 3, `Mamba3CNNOnly`: 2, `Mamba3AddFusion`: 2, `MambaPrint`: 1）。
   - 属于 11 个保留模型的仅有 **3 个有效目录**：`CountMambaCNN`（2 个：1 个 `preln`、1 个 `no-preln`）与 `CountMamba`（1 个 `TAM2700_C2_log_early_stage`；另 2 个为被排除的 `CountMamba_MC`）。
   - **重要事实**：旧版根目录 `checkpoints/` 中**已不存在** `AWF`、`TikTok`、`VarCNN`、`ARES`、`TMWF`、`DF`、`RF`、`MultiTabRF`、`Holmes` 的历史权重文件（仅 `results/` 中保留了旧实验文本报告）。因此，**42 个 `experiments/*/checkpoints/` 权重 + 3 个旧版 `CountMamba`/`CountMambaCNN` 权重**构成了全部需要无损迁移加载的现有权重资产。

---

### 3.2 代表性 Checkpoint 详细结构表（CPU-Only 实测）

所有检查均在 `CUDA_VISIBLE_DEVICES=""` 下用 `torch.load(path, map_location="cpu", weights_only=False)` 实测得到，**全部无 `module.` DDP 前缀**：

| 资产来源与模型 | 代表文件（相对 `~/autodl-tmp/MyMamba/`） | 体积 | 顶层对象格式 | Key 数 | 总参数量 (numel) | Dtype | 顶层 Key 前缀 | 关键张量形状样本 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp/CountMambaCNN_ATOM18` (undef / BD / LAD) | `experiments/CountMambaCNN_ATOM18/checkpoints/.../best.pt` | 43.68 MB | **封装 `dict`**：`{'model', 'config', 'variant', 'actual_seed', 'epoch', 'valid'}` | 133 | 11,438,527 | `float32` | `pos_embed`, `patch_embed`, `stages`, `head` | `pos_embed: [1,1024,256]`, `patch_embed.proj.proj.weight: [256,1,18,1]`, `head.fc.weight: [95,512]` |
| `exp/CountMamba` (undef / BD) | `experiments/CountMamba/checkpoints/.../checkpoint.pth` | 10.91 MB | 原始 `OrderedDict` | 60 | 2,854,315 | `float32`, `int64` | `cls_token`, `pos_embed`, `patch_embed`, `local_model`, `blocks`, `fc_norm`, `fc` | `cls_token: [1,1,256]`, `pos_embed: [1,451,256]`, `patch_embed.proj.weight: [256,1,8,1]`, `fc.weight: [95,256]` |
| `exp/DF` (undef) | `experiments/DF/checkpoints/.../checkpoint.pth` | 14.21 MB | 原始 `OrderedDict` | 62 | 3,718,761 | `float32`, `int64` | `feature_extraction`, `classifier` | `feature_extraction.0.block.0.weight: [32,1,8]`, `classifier.9.weight: [95,512]` |
| `exp/RF` (undef) | `experiments/RF/checkpoints/.../checkpoint.pth` | 3.96 MB | 原始 `OrderedDict` | 70 | 1,032,933 | `float32`, `int64` | `first_layer`, `features` | `first_layer.0.weight: [32,1,3,6]`, `features.20.weight: [95]` |
| `exp/Holmes` (undef / BD) | `experiments/Holmes/checkpoints/.../checkpoint.pth` | 8.33 MB | 原始 `OrderedDict` | 96 | 2,174,060 | `float32`, `int64` | `encoder2d`, `encoder1d` | `encoder2d.layers.0.net.0.weight: [32,3,3,7]`, `encoder1d.layers.9.downsample.weight: [128,512,1]` |
| `exp/STMWF` (undef) | `experiments/STMWF/checkpoints/.../checkpoint.pth` | 22.78 MB | 原始 `OrderedDict` | 177 | 5,954,360 | `float32`, `int64` | `posemb`, `femb`, `labelEmbedding`, `extract`, `transfor_layer`, `project_layer`, `decoder`, `MLP_att`, `attention1`, `attention3` | `posemb: [40,100]`, `femb: [40,256]`, `labelEmbedding: [100,256]`, `extract.seq1.0.weight: [32,1,7]`, `attention1.W_o.weight: [100,100]` |
| `legacy/CountMambaCNN` (`preln`) | `checkpoints/CountMambaCNN_..._preln_.../checkpoint.pth` | 43.68 MB | 原始 `OrderedDict` | 133 | 11,438,271 | `float32` | `pos_embed`, `patch_embed`, `stages`, `head` | `patch_embed.proj.proj.weight: [256,1,17,1]`（与 ATOM18 差 1 行 = 256 参数） |
| `legacy/CountMambaCNN` (`no-preln`) | `checkpoints/CountMambaCNN_..._global_do0.1_.../checkpoint.pth` | 43.67 MB | 原始 `OrderedDict` | 125 | 11,435,199 | `float32` | `pos_embed`, `patch_embed`, `stages`, `head` | 少 `stages.{0,1}.pre_norms.{0,1}.{weight,bias}` 共 8 个 key |
| `legacy/CountMamba` | `checkpoints/CountMamba_..._TAM2700_.../checkpoint.pth` | 10.91 MB | 原始 `OrderedDict` | 60 | 2,854,315 | `float32`, `int64` | 与 `exp/CountMamba` 完全一致 | 与 `exp/CountMamba` 完全一致 |

`exp/CountMambaCNN_ATOM18` 的完整三级子模块前缀清单（133 keys）：
- `pos_embed` (1), `patch_embed.proj.proj` (2), `patch_embed.local_model.{conv1..4,bn1..4}` (16)
- `stages.0.{cnn_branch(18), cnn_down(4), crosschannelattention(8), mamba_blocks(18), mamba_down(4), pre_norms(4)}` (56)
- `stages.1.{cnn_branch(18), crosschannelattention(8), mamba_blocks(18), norm_cnn(2), norm_mamba(2), pre_norms(4)}` (52)
- `head.{fuse.0(2), fuse.1(2), fc.weight(1), fc.bias(1)}` (6)

---

### 3.3 5 个重叠模型的结构差异核查（旧版根目录 vs `experiments/`）

通过 `diff -u` 逐字节比对 5 个重叠模型的网络定义文件：
1. **`CountMamba`、`DF`、`RF`、`Holmes`**：旧版 `model/<M>/<M>.py` 与 `experiments/<M>/.../model/<M>/<M>.py` **100% 字节一致（0 行 diff）**，张量形状、层结构、参数语义完全等价。
2. **`CountMambaCNN`**：
   - 源码差异仅在于导入路径（`layer.core.*` → `atom18.layers.*`），其底层 7 个 layer 文件（`CausalCNN`, `CausalCrossChannelAttention`, `CountMambaCNNCausal`, `CrossChannelAttention`, `DownSample`, `HeadARES`, `Mamba3Block`）也仅存在 2 处内部导入路径改动，**计算图与子模块属性名 100% 一致**。
   - 唯一导致权重形状差异的是**运行时配置参数**：`experiments/CountMambaCNN_ATOM18` 使用 `wtcm_num_rows=18`（ATOM18 特征）+ `count_pre_ln=True`（133 keys，`patch_embed.proj.proj.weight` 为 `[256, 1, 18, 1]`）；旧版根目录 `checkpoints/` 使用 `wtcm_num_rows=17`（旧 MTAF 特征）+ `count_pre_ln=True/False`（133 / 125 keys，`[256, 1, 17, 1]`）。

---

### 3.4 Key-Only `state_dict` 重映射（零张量值改动）不变式

为确保所有 42 个 `experiments/` 权重与 3 个旧版权重在迁移至新仓后可**无损加载（零张量值修改、`strict=True` 通过、评测精度与原仓 bit-for-bit 或 FP32 容差内一致）**，新仓重构必须遵守以下 6 条硬性不变式：

1. **不变式 1：禁止更改现有模型的子模块属性名与 `nn.Sequential` 索引顺序**
   - 只要将代码拆分到 `model/<ModelName>/*.py` 时，保持 `Model` 及子模块内的 `self.<attr>` 命名和 `nn.Sequential` 中各层下标不变，**甚至不需要改写任何 key（恒等映射即可 `strict=True` 加载）**。
   - 若因可读性确需重命名某属性（例如将 `STMWF` 外部包装为 `Model` 含 `self.net = BertExtract(...)`），则必须提供确定性的 1-to-1 key 重映射脚本（位于 `scripts/`），仅做前缀增删/替换，**严禁改变张量数值、形状或 dtype**。建议 `model/STMWF/model.py` 直接让 `Model` 继承或平铺 `BertExtract` 的属性名（`posemb`, `femb`, `labelEmbedding`, `extract`, `transfor_layer`, `project_layer`, `decoder`, `MLP_att`, `attention1`, `attention3`），从而实现 **零 remapping 直接加载**！
2. **不变式 2：兼容两类顶层 Checkpoint 封装格式**
   - 新仓 `util/get_checkpoint.py`（及 `scripts/` 重映射/校验工具）必须同时识别：
     - 纯 `OrderedDict`（`CountMamba`, `DF`, `RF`, `Holmes`, `STMWF` 及旧版 `checkpoints/`）
     - 封装 `dict`（`CountMambaCNN_ATOM18` 的 `best.pt`，权重位于 `obj["model"]`，元信息在 `config`/`variant`/`epoch`/`valid`）
   - 统一使用 `torch.load(..., map_location="cpu", weights_only=True)`（或对含非 Tensor 元数据的 `best.pt` 安全解包 `obj["model"]`）。
3. **不变式 3：`STMWF` 必须保留 `label_size=100`（`author_output_classes`）参数化**
   - `STMWF` 现有 7 个权重均固定 `label_size=100`（影响 `posemb:[40,100]`、`transfor_layer.0` `LayerNorm(100)`、`project_layer.0:[100,256,1]`、`labelEmbedding:[100,256]`、`MLP_att.0:[100,256]`、`attention1:[100,100]`）。新仓 `model/STMWF/model.py` 必须保留 `output_classes=100`（训练时 `one_hot(..., 100)`，推理/评测时切片 `[:, :num_class]`），绝不可擅自改为 `num_class=95`。
   - 同时保留 `transfor_layer`、`labelEmbedding`、`attention3` 这 3 个原版 `BertExtract` 定义但 `forward()` 未调用的冗余属性（它们存在于所有 7 个已保存 checkpoint 的 177 个 key 中；若删除会导致 `strict=True` 报 `Unexpected key(s)`）。
4. **不变式 4：`CountMambaCNN` 必须保留 `wtcm_num_rows`、`count_pre_ln`、`count_attention_pools` 三项配置开关**
   - `wtcm_num_rows=18` + `count_pre_ln=True` + `count_attention_pools='16,4'` 对应全部 7 个 `ATOM18` 权重；
   - `wtcm_num_rows=17` + `count_pre_ln=True/False` 对应旧版 2 个根目录权重。
   - **禁止改动 `CountStem` 内 `self.proj = PatchEmbed(...)` 的双重 `.proj` 嵌套结构**（`patch_embed.proj.proj.weight`），否则需在脚本中显式重映射。
5. **不变式 5：`CountMamba` 必须保留 `num_tabs=1` vs `num_tabs>1` 的 `local_model` 分支与 `pos_embed` 长度**
   - 单标签 `seq_len=2700` → `pos_embed:[1, 451, 256]`、`local_model` 为 `CausalCNN`、`patch_embed.proj.weight:[256, 1, 8, 1]`。
6. **不变式 6：所有 `BatchNorm` buffer 与 `num_batches_tracked` (`int64`) 必须原样保留**
   - `CountMamba`、`DF`、`RF`、`Holmes`、`STMWF` 的 checkpoint 均包含 `float32` 参数/统计量与 `int64` 的 `num_batches_tracked`；重映射或转存脚本不得过滤非浮点张量或强转 dtype。

---

## 第四部分：面向 Ticket #8（迁移规划与实施）的关键风险与建议

1. **高风险项（必须提前设计）**：
   - **`STMWF` 的 100 类硬编码与 3 个未使用层**：若代码洁癖式地“清理”掉 `BertExtract` 中未在 `forward()` 使用的 `transfor_layer`/`labelEmbedding`/`attention3` 或把 `100` 改成 `95`，将直接破坏全部 7 个 STMWF 权重的无损加载。
   - **`CountMambaCNN` 的 `best.pt` 封装格式与 `mamba_ssm==2.3.2.post1` 强绑定**：`CountMambaCNN` 依赖 `mamba3_siso_combined`（仅 CUDA），`CountMamba` 依赖 `mamba_split_conv1d_scan_combined` + `causal-conv1d`。在 CPU 环境或无 `mamba_ssm` 环境做测试时，需保留延迟导入或清晰错误提示，避免影响其他 9 个纯 PyTorch 模型的导入与单测。
   - **`exp_classification.py` 的 3 类模型钩子抽象**：为避免在 `exp_classification.py` 内再次出现 `if args.model == ...` 意大利面代码，建议在 Ticket #8 中为 `Model` 定义极简可选协议（默认值覆盖 8 个标准分类模型）：
     1. `compute_train_loss(outputs, labels, mask, criterion, args)`（覆盖 `CountMamba`、`CountMambaCNN` 的 K50 监督，`Holmes` 的 `SupConLoss`，`STMWF` 的 `main + 0.5*aux` 100-class BCE）；
     2. `prepare_eval(train_loader, device)` / `predict_logits(batch_x, mask)`（覆盖 `Holmes` 的原型构建+余弦相似度分类，以及 `STMWF` 的 `main[:, :num_class]`）；
     3. 可选两阶段训练配置（`STMWF` 的 `fine_tune_epochs` / `fine_tune_lr`）。
2. **中风险项**：
   - **`data_provider/` 隐式修改 `args` 的旧契约**：迁移时应改为由 `Dataset` 暴露显式元数据（`num_classes`, `num_tabs`, `seq_len`, `num_channels`），由 `exp_classification.py` 统一回填，消除测试模式下白构造一次 `TRAIN` Dataset 的副作用。
   - **TrafficSilver 的额外依赖**：`dataset/defense/trafficsilver` 依赖 `natsort` 和 `noise` 两个非核心包，且需读取同目录 `circuits_latencies_new.txt`。
3. **可直接复用的利好发现**：
   - `CountMamba`、`DF`、`RF`、`Holmes` 在旧版与 `experiments/` 间**零模型代码差异**；`CountMambaCNN` 也仅差导入路径。
   - `STMWF` 对 `d2l` 的依赖实质上只有 1 行未调用的 `sequence_mask`，可 100% 移除 `d2l/` 目录。
   - `MultiTabRF` 仅是 `model/RF/RF.py` 中 10 行子类，天然内聚于 `model/RF/`。
   - 全部 45 个现有保留权重（42 个 `experiments/` + 3 个旧版）均无 `module.` 前缀，只要守住属性名与配置不变式，**绝大多数模型可实现零重映射直载**。

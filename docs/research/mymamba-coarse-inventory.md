# 远程 `MyMamba` 仓库粗粒度盘点报告

- **盘点对象**：`15498:~/autodl-tmp/MyMamba`（严格只读访问，未干扰正在运行的 `experiments/run_defended_prefix.py` GPU 任务）
- **关联议题**：Research Ticket [#4](https://github.com/SAuCf2002/Website-Fingerprinting-Attack/issues/4)（父图 [#3](https://github.com/SAuCf2002/Website-Fingerprinting-Attack/issues/3)）
- **盘点日期**：2026-12-21（远程系统时钟基准；下述文件修改日期均取自远程文件系统 `mtime` 与 `git log`）
- **访问边界**：跳过 `dataset/tor/` 内部细节（用户已计划排除）；不枚举 `checkpoints/`、`npz_dataset/`、`probs_dump/`、`tmp/` 子目录及 `experiments/*/{checkpoints,datasets,outputs,logs}` 内部文件明细，仅记录顶层角色与体量。

---

## 0. 仓库整体快照与活跃度总览

- **Git 历史断点**：远程仓库最近一次提交为 `8663a06`（`2026-11-12`，`feat: develop MambaCNN causal migration`），前序近期提交集中在 `2026-11-02 ~ 2026-11-12`（Tor 采集流水线、MambaCNN 因果迁移、增量推理与论文画图）。
- **大量未提交演进**：`2026-11-18 ~ 2026-12-21` 期间的所有工作均处于未提交状态（`git status -s` 显示 23 个已追踪文件被修改 `M`，以及大量未追踪文件/目录 `??`），主要分为两条时间线：
  1. **旧版根目录演进线（2026-11-18 ~ 2026-12-02）**：在旧版根目录框架上新增 `MambaPrint_MP`、`*_MC` 因果前缀变体、`MambaCNNDownAlign` 与 `CountMambaCNN`，并生成了 40 个 `*_COMMANDS*.txt` 命令备忘与 `dataset/defense/lad/`。
  2. **新版 `experiments/` 独立套件线（2026-12-03 ~ 2026-12-21，当前活跃）**：围绕无防御/有防御精确原始时间前缀对比协议（`undefended-first5000-native-exact-time-v2` / `defended-first5000-native-exact-time-v1`）建立的 6 个完全独立子项目与批量编排器，截至 `2026-12-21` 仍在运行 `five_models_lad_insert20_split2026_seed0`。

> 来源：`15498:~/autodl-tmp/MyMamba` 的 `ls -la`、`git status -s`、`git log -n 10`。

---

## 1. 旧版根目录各模块概览

旧版根目录以 `run.py` + `exp/` + `data_provider/` + `model/` + `layer/` + `util/` + `run_configs/` 构成统一训练/评估主干，代码总计体量很轻（核心源码目录合计约 2.5 MB，含 `run_configs/` 约 5.1 MB）。

### 1.1 核心执行框架（`run.py`、`exp/`、`data_provider/`、`util/`）

| 模块 | 体量 | 主要内容 | 最近修改 / Git 状态 |
| --- | --- | --- | --- |
| `run.py` | 29.7 KB | 统一 CLI 入口（`argparse`），调度 `Exp_Classification`，支持 `--model`、`--data`（`MTAF` / `IncrementalMTAF`）、`--root_path`、`--checkpoints`、`--dataset_id`、`--description` 等 | `2026-12-02`（`M`） |
| `exp/` | 132 KB（3 文件） | `exp_basic.py`（注册 24 个模型到 `model_dict`）、`exp_classification.py`（主训练/验证/测试循环）、`exp_holmes.py`（旧版 Holmes 专用训练入口，最后修改 `11-02`） | `2026-12-01 ~ 12-02`（`exp_basic.py`、`exp_classification.py` 均为 `M`） |
| `data_provider/` | 156 KB（4 文件） | `data_factory.py`、`data_loader.py`（核心数据工厂与加载器），以及两个新增未追踪辅助模块 `tail_flush_MC.py`（`11-26`）、`mtaf_window_MC.py`（`11-27`） | `2026-11-26 ~ 12-01`（2 `M` + 2 `??`） |
| `util/` | 448 KB（16 文件） | 10 个稳定基础工具（`11-02`：`dump_probs.py`、`get_checkpoint.py`、`get_criterion.py`、`get_metrics.py`、`get_prototype.py`、`guard_layer.py`、`output_redirection.py`、`print_args.py`、`result.py`、`str2bool.py`）+ 6 个近期高频修改工具（`11-18 ~ 12-02`，全 `M`：`auxiliary_test.py`、`get_loss.py`、`learning_rate.py`、`get_optimizer.py`、`get_setting.py`、`run_manifest_MC.py`） | `2026-11-02`（稳定）与 `2026-11-18 ~ 12-02`（6 `M`） |

> 来源：`run.py`、`exp/exp_basic.py`、`find exp data_provider util -maxdepth 3`、`du -sh`、`git status -s`。

### 1.2 模型与网络层（`model/`、`layer/`）

`model/`（940 KB）和 `layer/`（536 KB）按演进阶段可分为 **3 条清晰的模型线**：

1. **旧版基线模型线（`2026-11-02`，稳定无未提交改动）**：
   - 注册在 `exp/exp_basic.py` 中的神经网络基线：`AWF`、`TikTok`、`VarCNN`、`ARES`、`TMWF`、`DF`、`RF`（含 `MultiTabRF`）、`Holmes`、`CountMamba`。
   - 独立传统特征基线：`model/CUMUL/`（含自有 `feature.py`、`generate_cumul_datasets.py`、`split_npz.py`、`train.py`、`test.py`、`README.md`，不经过 `run.py`）。
2. **早期 Mamba3 架构探索线（`2026-11-02`）**：
   - `Mamba3CM`、`Mamba3CA`、`Mamba3ARES`、`Mamba3AddFusion`（`11-24` 有 `M`）、`Mamba3CNNOnly`、`Mamba3MambaOnly`。
   - 配套 `layer/core/` 基础积木（`AddFusion.py`、`BranchCrossAttention.py`、`CausalCNN.py`、`ChannelAttention.py`、`CrossChannelAttention.py`、`DownSample.py`、`DownSamplingMamba3.py`、`Head.py`、`HeadARES.py`、`HeadSingleBranch.py`、`Mamba3Block.py`、`Mamba3Branch.py`、`Stage.py`、`StageAddFusion.py`、`StageMambaOnly.py`）与 `layer/embeddings/`（`chunkedembedding.py`、`positionalembedding.py`、`patchembedding.py`）、`layer/embedding.py`、`layer/ffn.py`。
3. **近期因果 / 前缀 / CountMambaCNN 演进线（`2026-11-18 ~ 2026-12-02`，大量未追踪 `??`）**：
   - 因果/前缀探索模型：`Mamba3ARESCausalAttention.py`（未在 `exp_basic.py` 注册）、`MambaPrint_MP.py`（`11-18` `??`）、`CountMamba/CountMamba_MC.py`（`11-23` `??`）、`Mamba3AddFusion_MC.py`（`11-24` `??`）、`Mamba3CNNOnly_MC.py`（`11-24` `??`）、`Mamba3MambaOnly_MC.py`（`11-25` `??`）、`MambaCNN_MC.py`（`11-26` `M`）、`MambaCNNDownAlign.py`（`11-30` `??`）。
   - 最新收敛模型：`model/CountMambaCNN.py`（`2026-12-02` `??`）及配套 `layer/core/CountMambaCNNCausal.py`（`2026-12-01` `??`）。
   - 配套 `layer/` 因果模块（`11-18 ~ 11-25`）：`CausalCrossChannelAttention.py`、`DownSample_MC.py`、`PrefixGatedFusion_MC.py`、`HeadAddFusion_MC.py`、`StageAddFusion_MC.py`、`StageCNNOnly.py`、`StageMambaOnly_MC.py`、`PatchEmbeddingAddFusion_MC.py`。

> 来源：`model/__init__.py`、`exp/exp_basic.py`、`find model layer -maxdepth 3`、`git status -s`。

### 1.3 数据转换与防御脚本（`dataset/`，不含 `dataset/tor/`）

- **`dataset/tor/`**：**用户已计划排除**（目录 `mtime` `2026-11-11`，本轮未展开其内部细节）。
- **各基线数据转换器（`2026-11-02`）**：`ARES/`、`AWF/`、`CountMamba/`（内含遗留产物 `test_tam.h5` `2026-07-18`）、`DF/`、`Holmes/`（含 `RF_model.py`、`prepare_augmentation.py`、`generate_early_stage_dataset.py`）、`RF/`、`TMWF/`、`TikTok/`、`VarCNN/`，每个目录通常包含 `README.md`、`convertNPZ2H5.py`、`generate_df_datasets.py`。
- **根目录通用格式转换脚本**：`combine_npz.py`、`convertARES2MTAF.py`、`convertARES2WTCM.py`、`convertDF2NPZ.py`、`convertDF2WTCM.py`、`convert_tamaraw.py`（均为 `2026-11-02`）；近期脚本有 `ConvertTor2MyInput.py`（`2026-11-18`，与 Tor 采集线关联）和 `convertDF2MTAF.py`（`2026-11-25` `M`）。
- **防御模拟实现（`dataset/defense/`）**：
  - 5 个旧版防御（`2026-11-02`）：`front/`、`regulartor/`、`tamaraw/`、`trafficsilver/`、`wtfpad/`（另有 gitignored 的 `dataset/defense/results` `2026-07-17`）。
  - 1 个新增防御（`2026-11-30 ~ 12-08` `??`）：`dataset/defense/lad/`（`README.md`、`main.py`、`test_lad.py`）。

> 来源：`find dataset -maxdepth 2 -not -path 'dataset/tor/*'`、`ls -la dataset/defense/lad`。

### 1.4 实验配置、测试、演示、结果与杂项

| 模块 | 体量 | 主要内容与活跃度 |
| --- | --- | --- |
| `run_configs/` | 2.6 MB | ① 旧版 9 个基线启动配置（`ARES/AWF/CUMUL/DF/Holmes/RF/TMWF/TikTok/VarCNN`，`11-02`）；② 8 个论文画图与 PR-AUC 汇总脚本（`compute_pr_auc_table.py`、`plot_*.py`、`dump_bwr_regulator_probs.sh`，`11-02 ~ 11-11`）；③ 近期大量未提交实验启动器（`11-18 ~ 12-02`：`MambaCNN_MC/` 下 30+ 个 downsample/prefixgate/prefixpool/pareto/tail_flush/fixed_seconds 脚本、`Countmamba/*_MC.py`、`Mamba3{AddFusion,CNNOnly,MambaOnly}/*_MC.py`、`MambaPrint_MP/`、`CountMambaCNN/`）；④ 1 个遗留日志 `convmamba_early_stage_train.log`（`08-10`）。 |
| `tests/` | 284 KB（10 文件，旧库 gitignored） | 明显分为两组：① 6 个 Tor 采集测试（`test_tor_*.py`，`2026-10-15 ~ 10-27`，随 `dataset/tor/` 关联）；② 4 个近期 `CountMambaCNN` 与 `data_factory` 单元测试（`2026-12-01 ~ 12-02`：`test_data_factory_tail_batch.py`、`test_countmamba_cnn.py`、`test_countmamba_cnn_causal.py`、`test_countmamba_training_recovery.py`）。 |
| `demo_stepwise.py` | 8.7 KB | `2026-11-11`，独立交互演示脚本，硬编码加载旧版 `checkpoints/` 下的 `Mamba3ARES` / `Mamba3AddFusion` 权重做逐时间步预测。 |
| 根目录 `*_COMMANDS*.txt` | 40 文件（均 `??`） | `2026-11-18 ~ 2026-12-09` 期间的临时训练/评估/数据生成命令备忘（绝大多数为 `*_MC.txt` 与 `*_MP.txt`，最新 1 个为 `TRAIN_ATOM18_SIX_DEFENSES_COMMANDS.txt` `12-09`）。 |
| `results/` | 3.7 MB（251 子目录，gitignored） | 旧版历次实验文本报告，涵盖 `MambaCNN`(36)、`Mamba3ARES`(36)、`CountMamba`(20)、`AWF/ARES/DF/TMWF/TikTok/VarCNN`(各 17)、`Mamba3CNNOnly`(11)、`Mamba3MambaOnly`(10)、`RF/Mamba3AddFusion`(各 9)、`MultiTabRF`(8) 及最新的 `CountMambaCNN`（`12-02`）。 |
| `figures/` | 4.6 MB（18 文件） | `2026-08-08 ~ 08-26` 生成的论文图表（PDF/PNG 成对：PR 曲线、boxplot、增量推理、early-stage）。 |
| 其他根配置 | 轻量 | `CLAUDE.md`（gitignored Karpathy 协作准则）、`.claude/`（含未追踪 `academic-research-skills/`）、`.vscode/`、`.gitignore`。 |

> 来源：`find run_configs tests figures`、`ls -lt results`、`head -n 50 demo_stepwise.py`、`ls -1 *_COMMANDS*.txt | wc -l`。

---

## 2. 新版 `experiments/` 概览

`experiments/` 是 `2026-12-03 ~ 2026-12-21` 新建的未追踪目录，用于执行**无防御与有防御场景下、六模型统一原始时间前缀（exact raw-time prefix）对比实验**。

### 2.1 与旧版根目录的依赖关系（关键发现）

- **零运行时代码依赖**：对 `experiments/` 下全部 `.py` 文件（排除历史 `reports/*/source_snapshot/`）检索 `^(from|import) (model|layer|util|data_provider|exp|dataset)\b`，结果为 **0 条匹配**。
- **完全自包含隔离架构**：6 个子项目均使用 `python -I` 隔离运行，各自拥有独立的 `pyproject.toml`、`requirements.txt`、`run.py`、私有 Python 包命名空间（`countmamba/`、`atom18/`、`df/`、`holmes/`、`rf/`、`stmwf/`，每个源码包约 620 KB ~ 1.2 MB）、`configs/`、`manifests/`、`provenance/`、`reports/`、`tests/`。
- **代码血缘**：部分子项目代码从旧版根目录移植/分叉而来（例如 `CountMamba/countmamba/util/get_optimizer.py` 中仍保留旧版模型名元组；`CountMambaCNN_ATOM18/atom18/layers/CountMambaCNNCausal.py` 对应根目录 `layer/core/CountMambaCNNCausal.py`），并在 `provenance/` 与 `reports/*/source_snapshot/` 中保存运行时的源码快照。
- **内部跨子项目依赖**：顶层编排器 `run_undefended_prefix.py` 将 `experiments/DF` 加入 `sys.path` 并导入 `df.data.common_prefix`（`PROTOCOL`、`sha256`、`validate_atom`、`validate_checkpoint`）作为共享协议校验工具。

> 来源：`grep -rnE` 检索结果、`experiments/run_undefended_prefix.py`、`experiments/CountMambaCNN_ATOM18/README.md`、`experiments/COMMON_TIME_PREFIX.md`。

### 2.2 顶层文档、编排器与支撑目录

| 组件 | 最近修改 | 角色与职责 |
| --- | --- | --- |
| `BASELINES.md`、`PREFIX_AUG_BASELINES.md`、`COMMON_TIME_PREFIX.md` | `2026-12-07 ~ 12-16` | 定义无防御协议 `undefended-first5000-native-exact-time-v2`：统一 DF 95 类、split seed 2026（84674/10528/10528）、训练 seed 0、文件原始顺序前 5000 条记录与 float64 精确时间截止 `tau`，各模型保留原生特征与原生训练配方。 |
| `DEFENDED_PREFIX.md`、`DEFENDED_PREFIX_COMMANDS.txt` | `2026-12-21` | 定义有防御协议 `defended-first5000-native-exact-time-v1`（DF/RF/CountMamba/STMWF/Holmes × BD/RB/BWR/WTF-PAD/RegulaTor，及当前扩展的 LAD insert20；ATOM18 读取已有防御报告对比）。 |
| `run_undefended_prefix.{py,sh}`、`UNDEFENDED_PREFIX_COMMANDS.txt` | `2026-12-07 ~ 12-15` | 无防御六模型端到端编排器（`prepare` / `train-test` / `all` / `check`），含严格 SHA-256 哈希/协议认证与汇总输出（`batch_runs/`）。 |
| `run_defended_prefix.{py,sh}` | `2026-12-16 ~ 12-21` | 有防御五模型端到端编排器（`prepare` / `train` / `test` / `all` / `check`，默认 dry-run，加 `--execute` 执行；支持断点续跑与 `batch_runs_defended/` 状态追踪）。**当前正在远程 GPU 运行**。 |
| `run_holmes_origin_diagnostics.sh`、`HOLMES_ORIGIN_DIAGNOSTICS_COMMANDS.txt`、`shutdown_after_batch.py`、`cleanup_residuals_20261207.json` | `2026-12-07 ~ 12-08` | Holmes 原点诊断脚本、批处理后关机脚本、旧协议清理凭据 JSON。 |
| `shared_prefix/` | `2026-12-21` | 源码：`defended.py`（20 KB）、`test_defended.py`（18 KB）；大目录：`DF_first5000_native_time_v2/`（~1.4 GB，无防御共同原始源 H5）。 |
| `tests/`（144 KB） | `2026-12-16 ~ 12-21` | 4 个测试文件：`test_baseline_runtime.py`、`test_run_defended_prefix.py`、`test_runtime_optimizations.py`、`test_single_label_confusion_metrics.py`。 |
| `verification/`（320 KB） | `2026-12-07 ~ 12-21` | 协议审计 JSON（`native_*_v2_20261207.json`、`baseline_evidence_20261215.json`）、审计目录（`prefix_audit_*`、`defended/`）与校验脚本（`check_defended_cuda.py`、`check_lad_cpu.py`、`check_lad_records.py`）。 |

### 2.3 六个独立子项目概览

| 子项目 | 源码包与体量 | 原生特征与训练配方 | 角色说明 |
| --- | --- | --- | --- |
| `CountMambaCNN_ATOM18` | `atom18/`（652 KB） | 8192×18（20ms ATOM18，log1p），CountMambaCNN pre-LN + 16/4 全局描述符；150 ep / pat 50，K50 监督 | **主方法子项目**；另含独立六防御（BD/RB/BWR/LAD/WTF-PAD/RegulaTor）转换与批量训练接口（`DEFENDED_COMMANDS.md`）。 |
| `CountMamba` | `countmamba/`（1.2 MB） | 2700×8 log1p TAM（120/2700s 列宽）；150 ep / pat 50，K50 监督 | 对比基线（最新独立封装版）。 |
| `DF` | `df/`（964 KB） | 5000×1 有符号方向序列（无时间分桶）；150 ep / pat 50，CE + Adam | 对比基线；同时托管被编排器复用的 `df.data.common_prefix` 校验模块。 |
| `RF` | `rf/`（936 KB） | 1800×2 双向时间计数直方图（`int(t*1799/80)`）；150 ep / pat 50，CE + Adam | 对比基线。 |
| `Holmes` | `holmes/`（1.0 MB） | 3×2×2000（40ms 原生 TAF）；保留 RF 代理 → Captum DeepLiftShap → 离线增强 | 对比基线（含原生归因增强流水线）。 |
| `STMWF` | `stmwf/`（620 KB） | 10000×1 `signed(1+IAT)`，作者 float32 offset 与 argsort；BertExtract(250,100)，200+20 两阶段 Adam，双 100 维 BCE 头 | 对比基线（**注意：明确不是旧版 TMWF Direction30720**，而是 STMWF 原生实现）。 |

> 来源：各子项目 `README.md`、`COMMON_TIME_PREFIX.md`、`DEFENDED_PREFIX.md`、`du -sh experiments/*/<pkg>`。

---

## 3. 非代码大目录、重复区域与环境符号链接

以下目录均属于远程数据、模型权重、运行产物、论文杂项或环境链接，**不应进入本地或 Git 仓库**（仅记录用途与体量，未枚举内部大文件）：

| 路径 | 估算体量 / 形态 | 用途与备注 |
| --- | --- | --- |
| `checkpoints/` | ~2.6 GB（61 子目录，gitignored） | 旧版根目录训练产出的模型权重（`checkpoint.pth`）与训练日志（含 `demo_stepwise.py` 引用的旧权重）。 |
| `npz_dataset/` | ~2.0 GB（7 子目录，gitignored） | 旧版根目录预处理后的 NPZ/H5 数据集。 |
| `probs_dump/` | ~1.2 GB（8 子目录，`2026-08-09`） | 旧版模型导出的预测概率缓存，用于绘制论文 PR 曲线。 |
| `tmp/` | ~1.4 GB（29 个顶层目录/文件，gitignored） | 高度混杂的临时与非代码区：包含论文手稿/审稿材料（`paper/`、`Manuscript.zip`、`work_compiled_preview.pdf`、`审稿意见.*`、`论文.md`、`submission_final/`）、第三方参考仓库（`CountMamba-WF/`、`defense_references/`、`ref/`）、因果迁移过程记录（`causal_migration/`）、临时压测/调试目录（`defended_*`、`countmambacnn_gpu_*`、`loader_speed_20261208`）以及正在运行的日志 `five_models_lad_insert20_*.log`。 |
| `data/` | 原始 ZIP 压缩包目录（gitignored） | 存放原始防御/无防御数据包（`BD.zip`、`BWR.zip`、`FRONT.zip`、`RB.zip`、`RegulaTor.zip`、`Tamaraw.zip`、`WTFPAD.zip`、`DF/`）。 |
| `dataset/tor/` | **已计划排除**（`2026-11-11`） | Tor 实网采集相关代码与数据，用户已决定全部舍弃，本轮未做内部展开。 |
| `experiments/shared_prefix/DF_first5000_native_time_v2/` | ~1.4 GB | 无防御共同原始 float64 前 5000 条记录源 H5。 |
| `experiments/*/{checkpoints,datasets,outputs,logs}` | 远程多目录产物 | 6 个独立子项目各自的权重、原生特征 H5 缓存、输出与日志（另注：有防御特征缓存默认存放在远程持久盘 `/root/autodl-fs/{ATOM18_defended_native_time_batched_v1,DF_defended_shared_native_time_v1,DF_defended_model_features_v1}`）。 |
| `experiments/*/reports/*/source_snapshot/` 与 `provenance/source_snapshots/` | 重复源码快照 | 每次运行自动拷贝的子项目源码全量副本，与主代码高度重复，迁移时应过滤，仅按需保留轻量 JSON/MD 汇总指标。 |
| `distributed` | 符号链接（`2026-06-12`，gitignored） | 指向 `/root/miniconda3/lib/python3.12/site-packages/torch/distributed`，属于远程单机环境 hack，严禁迁移。 |

> 来源：`ls -la`、`readlink -f distributed`、`ls -la tmp`、`experiments/DEFENDED_PREFIX.md`、`.gitignore`。

---

## 4. 粗粒度分组与建议处置表（供 Ticket #5 拍板）

处置标签说明：
- **`保留候选`**：明确属于新统一训练框架的核心源码、关键能力或高价值文档/测试。
- **`待细看`**：存在版本分叉、历史与现行并存、或需确认是否纳入统一框架（例如旧基线、中期 `_MC` 探索分支、汇总报告/绘图脚本）。
- **`建议排除`**：已明确废弃、临时命令备忘、重复快照、环境 hack 或用户已计划排除的内容。
- **`远程保留不入库`**：体积庞大的数据集、权重、日志与概率缓存，留在 `15498`（及 `/root/autodl-fs/`），通过路径契约与 `.gitignore` 隔离。

| 大类 | 顶层模块 / 区域 | 核心内容简述 | 建议粗粒度处置 | Ticket #5 关键拍板点 |
| --- | --- | --- | --- | --- |
| **1. 旧版框架主干** | `run.py`、`exp/`、`data_provider/`、`util/` | 统一 CLI、训练/评估循环、数据加载工厂、损失/优化器/指标/manifest 工具 | **`保留候选`** | 确认作为统一框架主干；需在后续票清理 `exp_holmes.py` 与 `*_MC.py` 临时补丁 |
| **2. 核心模型与层（最新线）** | `model/CountMambaCNN.py`、`layer/core/CountMambaCNNCausal.py` 及共用 `layer/` | 最新收敛的主模型与核心层积木 | **`保留候选`** | 需与 `experiments/CountMambaCNN_ATOM18/atom18/` 对齐权重键名等价性 |
| **3. 核心对比基线（6 模型）** | 旧版 `model/{DF,RF,CountMamba,Holmes}` + 新版 `experiments/{DF,RF,CountMamba,Holmes,STMWF,CountMambaCNN_ATOM18}` 代码包 | 当前论文主实验使用的 6 个模型及各自原生特征/协议实现 | **`保留候选`** | 拍板以哪一版实现为准（尤其是 `STMWF` 仅存在于 `experiments/`，且已有权重在 `experiments/*/checkpoints/`） |
| **4. 编排与前缀协议** | `experiments/{run_undefended_prefix.py,run_defended_prefix.py,shared_prefix/defended.py,*.md,tests/,verification/}` | 精确原始时间前缀协议、哈希认证、多防御断点续跑编排与测试 | **`保留候选`** | 决定哪些编排/校验/测试能力吸收进新统一框架 |
| **5. 旧版早期基线** | `model/{AWF,CUMUL,TikTok,VarCNN,ARES,TMWF}`、`dataset/{AWF,TikTok,VarCNN,ARES,TMWF}`、`run_configs/{AWF,CUMUL,TikTok,VarCNN,ARES,TMWF}` | `2026-11-02` 之前的传统/早期对比基线 | **`待细看`** | 是否仍需在统一框架保留这些早期基线，还是仅保留 6 个现行对比模型 |
| **6. 早期/中期 Mamba 探索线** | `model/{Mamba3*,MambaCNN_MC,MambaCNNDownAlign,MambaPrint_MP,CountMamba_MC}`、对应 `layer/*_MC.py` 与 `run_configs/{MambaCNN_MC,Mamba3*,MambaPrint_MP,Countmamba}` | `11-02 ~ 11-30` 期间的架构消融与因果迁移探索分支 | **`待细看`** | 区分哪些仍有有效已训练权重/论文消融价值，哪些已被 `CountMambaCNN` 取代可直接淘汰 |
| **7. 防御与数据转换工具** | `dataset/defense/{front,regulartor,tamaraw,trafficsilver,wtfpad,lad}`、`dataset/convert*.py` | 6 种防御模拟脚本与格式转换工具（不含 `dataset/tor/`） | **`保留候选` / `待细看`** | `dataset/defense/`（含新 `lad/`）建议保留；旧 `convert*.py` 需核对哪些已被新版 H5 准备脚本取代 |
| **8. 单元测试** | `tests/test_countmamba*.py`、`tests/test_data_factory_tail_batch.py`、`experiments/tests/`、`experiments/*/tests/` | 模型因果性、数据加载与编排器测试 | **`保留候选`** | 仅保留非 Tor 测试；`tests/test_tor_*.py` 随 `dataset/tor/` 一并排除 |
| **9. 论文画图与轻量汇总** | `run_configs/plot_*.py`、`run_configs/compute_pr_auc_table.py`、`results/`、`figures/`、`experiments/batch_runs*/comparison.{json,md}` | 论文绘图脚本、历史文本结果与 PDF/PNG 图表 | **`待细看`** | 绘图脚本可考虑保留；`results/`（251 目录）与 `figures/`（PDF/PNG）建议仅留关键汇总报告而非全量入库 |
| **10. Tor 采集线** | `dataset/tor/`、`dataset/ConvertTor2MyInput.py`、`tests/test_tor_*.py` | Tor 实网采集流水线与配套测试 | **`建议排除`** | 用户已预先明确排除 `dataset/tor/`，连带排除其配套转换脚本与测试 |
| **11. 一次性脚本与杂项** | 根目录 40 个 `*_COMMANDS*.txt`、`demo_stepwise.py`、`experiments/shutdown_after_batch.py`、`experiments/cleanup_residuals_*.json`、`experiments/*/reports/*/source_snapshot/`、`experiments/*/provenance/`、`distributed` 软链接、`.claude/`、`CLAUDE.md` | 临时命令备忘、硬编码演示、关机脚本、重复源码快照、环境软链接 | **`建议排除`** | 如需保留 `demo_stepwise.py` 能力，应在新框架重做通用入口而非照搬硬编码路径 |
| **12. 远程大目录与数据产物** | `checkpoints/`(2.6G)、`npz_dataset/`(2.0G)、`probs_dump/`(1.2G)、`tmp/`(1.4G)、`data/`、`experiments/shared_prefix/DF_first5000_native_time_v2/`(1.4G)、`experiments/*/{checkpoints,datasets,outputs,logs}`、`/root/autodl-fs/*` | 原始 ZIP、预处理 H5/NPZ、已训练权重、概率缓存、论文稿件与运行日志 | **`远程保留不入库`** | 留在远程，后续在路径契约与权重键名适配票中显式声明路径（注：`tmp/paper/` 等论文材料属非代码资产，勿删但不迁入代码库） |

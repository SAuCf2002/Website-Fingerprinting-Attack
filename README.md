# Website-Fingerprinting-Attack

针对加密流量的网站指纹攻击（Website Fingerprinting Attack）训练与评估框架：一个入口 `run.py`
训练、评估全部模型，数据以只读 `.h5` 形式提供。术语见 [GLOSSARY.md](GLOSSARY.md)，架构决策见
[docs/adr/](docs/adr/)，编码约定见 [CODING_STANDARDS.md](CODING_STANDARDS.md)。

当前仓库只包含训练与评估部分。流量防御模拟、特征数据集的离线制作不在仓库内，需要事先准备好
`.h5` 数据集。

## 目录结构

```text
run.py                  统一 CLI：解析参数、解析路径、按迭代执行训练与测试
run_configs/            每个模型一个批量启动脚本，launcher.py 提供套件、扫参与 --dry-run
engine/                 训练/评估引擎：配置、训练与评估循环、损失钩子、优化器、学习率调度
data_provider/          只读加载 .h5 数据集；time_prefix/ 按时间百分比截断
model/                  每个模型一个自包含子包：AWF、TikTok、VarCNN、ARES、TMWF、DF、
                        CountMamba、CountMambaCNN
util/                   CLI 辅助、三级路径解析、权重加载、指标、设备与种子、实验工作区
tests/                  pytest 测试（使用合成数据，不需要真实数据集和 GPU）
docs/                   adr/（架构决策）、agents/（协作流程）、research/（调研记录）
```

一次运行的数据流：

```text
run.py ──> EngineConfig ──> Engine
 │                            ├── FeatureDataBundle   打开 TRAIN / VALID / TEST
 │                            ├── build_model         按数据集元数据构造模型
 │                            └── 训练循环 / 评估循环
 └────> RunWorkspace          日志、最优权重、测试报告、评估记录
```

## 依赖

[requirements.txt](requirements.txt) 固定了验收环境（Python 3.11.15、CUDA 12.8）的直接依赖版本；
`pyproject.toml` 只有工具配置。

- 运行：`torch`、`numpy`、`h5py`
- CountMamba、CountMambaCNN 另需 `mamba_ssm` 与 `triton`（仅在构造这两个模型时导入，需要 CUDA）
- 开发检查：`pytest`、`ruff`、`mypy`

`mamba_ssm` 编译时需要已装好的 `torch`，因此先单独安装 `torch`：

```bash
pip install torch==2.10.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

不用这两个 CountMamba 系模型时，可去掉 `requirements.txt` 中的 `triton` 与 `mamba_ssm` 两行。

以下命令均在仓库根目录执行。

## 数据在哪里

数据集目录默认是 `<data_root>/<dataset_id>/`，也可用 `--root_path` 直接指定。目录内是
`TRAIN.h5`、`VALID.h5`、`TEST.h5`（纯评估只读取 `TEST.h5`；模型需要评估前准备时才会读 `TRAIN.h5`）。

三个根目录按 **CLI 参数 > 环境变量 > 相对默认目录** 解析：

| 内容 | CLI 参数 | 环境变量 | 默认 |
| --- | --- | --- | --- |
| 数据集 | `--data_root` | `WFA_DATA_ROOT` | `./data` |
| 权重与日志 | `--checkpoint_root` | `WFA_CHECKPOINT_ROOT` | `./checkpoints` |
| 汇总结果 | `--output_root` | `WFA_OUTPUT_ROOT` | `./results` |

程序不读取 `.env` 文件；[.env.example](.env.example) 只是变量名模板，需要在 shell 里 `export`。

### 数据集字段

| 字段 | 说明 |
| --- | --- |
| `X` | 特征张量。`--data MTAF`（默认）为 `(N, L, C)`；`--data HolmesTAF` 为 `(N, 3, 2, L)` |
| `y` | 单标签为类别索引 `(N,)`；多标签为 0/1 矩阵 `(N, num_class)` |
| `native_last_indexs` 或整数 `last_indexs` | 每条样本最后一个有效位置（Valid Extent）；两者都有时用前者 |

类别数、标签页数、序列长度和通道数都从数据文件推导，不需要在命令行指定。

## 训练与评估

`--model`、`--dataset_id`、`--is_training` 是必填参数，完整列表见 `python run.py --help`。
默认在 CUDA 上运行，CUDA 不可用时直接报错；只在小规模调试时用 `--device cpu`。

```bash
# 训练，结束后自动在 TEST 上评估
python run.py --model DF --dataset_id DF_DF_Undefended_Direction5000 --is_training True

# 纯评估：读取同一实验目录下的 checkpoint.pth
python run.py --model DF --dataset_id DF_DF_Undefended_Direction5000 --is_training False

# 纯评估：改用指定的权重文件
python run.py --model DF --dataset_id DF_DF_Undefended_Direction5000 --is_training False \
    --pretrained_model path/to/checkpoint.pth
```

`--use_pretrained True` 从当前实验目录的权重续训；目录里没有权重时告警并从头训练。带
`_train_time_prefix=True` 等开关后缀的运行要续训旧版本（目录名不带后缀）的权重，须先把旧目录改名为
告警里给出的目录。模型专属开关用可重复的
`--model_arg KEY=VALUE` 传入，例如 `--model_arg count_pre_ln=True`。

### 批量启动

每个 `run_configs/<model>.py` 固定了该模型的训练超参和数据集套件
（`ares`、`awf`、`df`、`tiktok`、`tmwf`、`varcnn`、`countmamba`、`countmambacnn`）。
`standard` 是默认套件；除两个 CountMamba 系模型外，还有多标签套件 `multitab`。

```bash
python -m run_configs.df --dry-run                      # 只打印将要执行的命令
python -m run_configs.df --suite multitab               # 训练整个套件
python -m run_configs.df --is_training False            # 评估整个套件
python -m run_configs.df --datasets DF_DF_RB_Direction5000 -- --seed 42
```

启动器自己的参数有 `--suite`、`--datasets`、`--description`、`--is_training`、`--device`、
`--data_root`、`--checkpoint_root`、`--output_root`、`--dry-run`；`--` 之后的内容原样传给
`run.py`，并覆盖同名设置。

### 按时间百分比训练与评估

百分比 `p` 表示只保留每条 trace 自身时长前 `p`% 内的包（Exact Raw-Time Prefix Protocol，
[ADR-0005](docs/adr/0005-read-time-prefix-truncation.md)），读取时在内存中计算，不改写数据文件。

| 参数 | 作用 |
| --- | --- |
| `--test_time_percent P` | 评估时 TEST 只保留前 `P`%（`(0, 100]`）；小于 100 只能配合 `--is_training False` |
| `--train_time_prefix True` | 训练时每次读取样本都在 10%–100% 内随机抽取百分比；VALID 与 TEST 仍为全长 |
| `--time_index_dir DIR` | 数据文件不含逐包信息时，指定独立的逐包索引目录（内含同名 `.h5`） |

```bash
python run.py --model DF --dataset_id <dataset_id> --is_training False --test_time_percent 50
python -m run_configs.countmamba --is_training False -- --test_time_percent 50
```

时间截断需要逐包信息，目前支持三种表示：内嵌 `events` 的方向序列 `(5000, 1)` 与计数矩阵
`(2700, 8)`，以及 ATOM18 `(8192, 18)`（`records`、`native_bins`、`record_counts`，内嵌或放在
独立索引里）。缺少所需信息时直接报错，不会退化为按列截断。

两个 CountMamba 系启动器默认开启 `--train_time_prefix True`：

- CountMambaCNN 跑无防御的 ATOM18 数据集时需要追加 `-- --time_index_dir <索引目录>`。
- 没有逐包信息的数据集，用 `-- --train_time_prefix False --prefix_sampling True` 改为按列数采样前缀。

## 产物在哪里

实验目录名由模型、`dataset_id`、`--description`、`--model_arg`、标签平滑、权重衰减和迭代序号组成；
`--train_time_prefix`、`--prefix_sampling` 偏离 `run.py` 默认值（均为 `False`）时再追加
`_train_time_prefix=True` / `_prefix_sampling=True`。
评估时这些参数要与训练时一致，才能找到同一份权重（用启动器训练的，用同一启动器评估最省事；
训练时经 `--` 覆盖过开关的，评估时要带上同样的覆盖）。
学习率、优化器、批大小**不在**目录名里：只改这些参数重新训练会覆盖原结果，请换一个 `--description`。

两个 CountMamba 系启动器默认开启时间前缀，目录名因此带 `_train_time_prefix=True`。此前版本训练的
权重在不带后缀的旧目录里：评估时追加 `-- --train_time_prefix False` 读取旧目录（评估不受该开关
影响），或把旧目录改名。

| 文件 | 内容 |
| --- | --- |
| `<checkpoint_root>/<实验目录>/checkpoint.pth` | 验证集最优权重 |
| `…/test_results.txt`、`run_state.json` | 训练运行的测试报告（文本与 JSON） |
| `…/eval_p<百分比>.json` | 纯评估记录，不改动训练报告 |
| `…/task_shape.json` | 训练时的类别数与标签页数；纯评估本工作区权重时据此构造模型与计算 AP@K，没有记录时告警并从 TEST 标签推断，数据类别数超过记录时报错。`--pretrained_model` 评估仍按 TEST 推断（可跨标签页数评估），与权重同目录的记录不一致时打印两边的值 |
| `…/process.txt` | 过程日志（`--redirect_output_to_checkpoint True` 时；启动器默认开启） |
| `<output_root>/<实验目录>/result_classification.txt` | 每次训练和评估的结果追加汇总 |

`--dump_probs_path <file>.npz` 可另外导出 TEST 的概率与标签。

## 指标量纲与早停阈值

单标签与多标签指标的量纲**不同**，日志、报告和 JSON 里都是原值：

| 任务 | 主指标 | 量纲 |
| --- | --- | --- |
| 单标签 | `F1`（另有 Accuracy、Recall、Precision、TPR、FPR） | 小数，0–1 |
| 多标签 | `AP@K`（另有 `P@K`），K 为标签页数 | 百分数，0–100，保留两位小数 |

早停要求验证集主指标满足 `本轮 > 历史最优 + delta`，delta 以主指标自身的量纲计，因此同一
`--early_stop_mode` 在两类任务上的严格程度不同：

| `--early_stop_mode` | delta | 单标签（F1） | 多标签（AP@K） |
| --- | --- | --- | --- |
| `strict`（默认） | `1e-5` | 提升超过 0.001 个百分点 | 任何提升（指标步长为 0.01） |
| `loose` | `1e-2` | 提升超过 1 个百分点 | 提升超过 0.01 个百分点 |

## 新增模型

1. 新建 `model/<Name>/`，在 `__init__.py` 导出 `Model`。不得导入其他模型包或 `engine/`；
   `mamba_ssm` 等 CUDA 依赖只能在函数内部导入（[ADR-0001](docs/adr/0001-self-contained-model-directories.md)）。
2. `Model.__init__` 按需声明 `num_class`、`seq_len`、`num_tabs`、`num_channels`、`feature_shape`，
   引擎只传入声明了的参数；专属开关写成带类型注解和默认值的参数，即可用 `--model_arg` 传入。
3. `forward(x, padding_mask)` 默认返回 `(B, num_class)` logits。需要特殊损失或评估方式时，实现
   `engine/hooks.py` 中 `ModelHookProtocol` 的可选钩子，不要在引擎里按模型名分支
   （[ADR-0004](docs/adr/0004-model-agnostic-backbone-seams.md)）。
4. 在 `model/__init__.py` 的 `_MODEL_MODULES` 注册。
5. 仿照 `run_configs/df.py` 添加启动脚本，并补充测试。

## 测试与检查

```bash
python -m pytest -q
ruff check .
mypy
```

没有 GPU 占用权限时，可用 `CUDA_VISIBLE_DEVICES=` 让测试只走 CPU。在远程主机上运行的约定见
[docs/agents/remote-access.md](docs/agents/remote-access.md)。

"""统一 CLI 入口（run.py）与 DF 扁平批量启动脚本（run_configs/df.py）端到端测试。"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

import run
from run_configs import df as df_launcher
from run_configs.grid import expand_config_grid, parse_grid_specs


def _write_synthetic_df_h5(dataset_dir: Path, num_samples: int = 4, num_class: int = 2) -> None:
    """在临时目录中写入最小合成 DF 数据集（TRAIN/VALID/TEST）。"""
    rng = np.random.default_rng(123)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in ("TRAIN", "VALID", "TEST"):
        X = rng.choice([-1.0, 1.0], size=(num_samples, 5000, 1)).astype(np.float32)
        y = np.arange(num_samples, dtype=np.int64) % num_class
        last_indexs = np.full(num_samples, 4999, dtype=np.int64)
        with h5py.File(dataset_dir / f"{split}.h5", "w") as handle:
            handle.create_dataset("X", data=X)
            handle.create_dataset("y", data=y)
            handle.create_dataset("last_indexs", data=last_indexs)


def test_cli_train_then_eval_end_to_end_with_log_redirection(tmp_path: Path) -> None:
    """验证 run.main 跑通 DF 训练→保存→日志留痕→纯测试模式 strict=True 重载完整闭环。"""
    data_root = tmp_path / "data"
    ckpt_root = tmp_path / "checkpoints"
    out_root = tmp_path / "results"
    dataset_id = "DF_Synth_Unit"
    _write_synthetic_df_h5(data_root / dataset_id, num_samples=4, num_class=2)

    train_argv = [
        "--model", "DF",
        "--dataset_id", dataset_id,
        "--description", "e2e",
        "--data_root", str(data_root),
        "--checkpoint_root", str(ckpt_root),
        "--output_root", str(out_root),
        "--is_training", "True",
        "--device", "cpu",
        "--train_epochs", "1",
        "--batch_size", "2",
        "--learning_rate", "0.001",
        "--redirect_output_to_checkpoint", "True",
    ]
    train_results = run.main(train_argv)
    assert len(train_results) == 1
    assert 0.0 <= train_results[0]["accuracy"] <= 1.0

    # 验证日志重定向记录了排序后的 CLI 参数留痕，且 checkpoint 与结果报告均已落盘
    setting_dir = next(ckpt_root.iterdir())
    process_log = (setting_dir / "process.txt").read_text(encoding="utf-8")
    assert "dataset_id: DF_Synth_Unit" in process_log
    assert (setting_dir / "checkpoint.pth").is_file()
    assert (setting_dir / "test_results.txt").is_file()

    # 纯评估模式自动加载上述 checkpoint 并复用同一 setting 输出一致指标
    eval_argv = [
        "--model", "DF",
        "--dataset_id", dataset_id,
        "--description", "e2e",
        "--data_root", str(data_root),
        "--checkpoint_root", str(ckpt_root),
        "--output_root", str(out_root),
        "--is_training", "False",
        "--device", "cpu",
        "--batch_size", "2",
    ]
    eval_results = run.main(eval_argv)
    assert len(eval_results) == 1
    assert eval_results[0]["accuracy"] == train_results[0]["accuracy"]
    assert abs(eval_results[0]["total_loss"] - train_results[0]["total_loss"]) < 1e-6


def test_df_launcher_commands_are_valid_run_cli_args(capsys) -> None:
    """验证 run_configs/df.py 生成的命令参数可被 run.build_parser 无误解析且支持 --dry-run。"""
    argv_list = df_launcher.build_run_argv(
        dataset_id="DF_Undefended",
        description="df",
        data_root="/tmp/wfa_data",
        checkpoint_root="/tmp/wfa_ckpt",
        output_root="/tmp/wfa_out",
    )
    parsed = run.build_parser().parse_args(argv_list)
    assert parsed.model == "DF"
    assert parsed.dataset_id == "DF_Undefended"
    assert parsed.is_training is True
    assert parsed.device == "cuda"
    assert parsed.data_root == "/tmp/wfa_data"

    exit_code = df_launcher.main(["--suite", "standard", "--dry-run"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "run.py" in captured
    assert "--model DF" in captured


def test_launcher_grid_search_expands_inline_lists_and_cli_grid(capsys) -> None:
    """验证代码内列表值与 CLI --grid 均可按笛卡尔积展开并生成独立 description 后缀。"""
    # 纯单值配置退化为单次运行
    assert expand_config_grid({"model": "DF", "learning_rate": "0.002"}) == [
        ("", {"model": "DF", "learning_rate": "0.002"})
    ]

    # 人类在代码字典中直接写列表 -> 自动笛卡尔积
    inline_expanded = expand_config_grid({
        "model": "DF",
        "learning_rate": ["0.001", "0.002"],
        "batch_size": ["64", "128"],
    })
    assert len(inline_expanded) == 4
    assert len({tag for tag, _ in inline_expanded}) == 4

    # AI/自动化通过 --grid 覆盖扫参维度
    exit_code = df_launcher.main([
        "--datasets", "DF_Undefended",
        "--grid", "learning_rate=0.001,0.002", "batch_size=64,128",
        "--dry-run",
    ])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "[4/4] DF_Undefended (df_learning_rate0.002_batch_size128)" in out
    assert "--learning_rate 0.001" in out
    assert "--batch_size 64" in out

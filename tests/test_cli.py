"""统一 CLI 入口（run.py）端到端测试。"""
from __future__ import annotations

from pathlib import Path

from conftest import create_synthetic_dataset
import run


def test_cli_train_then_eval_end_to_end_with_log_redirection(tmp_path: Path) -> None:
    """验证 run.main 跑通 DF 训练→保存→日志留痕→纯测试模式 strict=True 重载完整闭环。"""
    data_root = tmp_path / "data"
    ckpt_root = tmp_path / "checkpoints"
    out_root = tmp_path / "results"
    dataset_id = "DF_Synth_Unit"
    create_synthetic_dataset(
        data_root / dataset_id,
        num_samples=4,
        seq_len=5000,
        num_channels=1,
        num_class=2,
        seed=123,
    )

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

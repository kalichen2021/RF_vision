"""训练日志可视化的单元测试（不需要真的训练过）。"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")            # 测试环境没有显示器

from src.training.plot import (concat_run_series, history_summary, load_history,
                               plot_comparison, plot_history, run_summary,
                               stage_series)


def _fake_history(val: bool = True) -> dict:
  """构造一份两轮训练记录（val=False 时模拟没跑验证）。"""
  return {
      "meta": {"ckpt": "models/ckpt_x.pt", "epochs": 2, "lr_init": 1e-3,
               "optimizer": "Adam", "scheduler": "ReduceLROnPlateau",
               "amp": True, "trainable_params": 100, "total_params": 1000,
               "val_interval": 1, "early_stopping_patience": 4},
      "epochs": [
          {"epoch": 1, "train": {"loss": 7.7, "heatmap": 7.0, "offset": 0.43,
                                 "cls": 0.31},
           "val": {"loss": 0.72, "heatmap": 0.51, "offset": 0.16,
                   "cls": 0.046} if val else None,
           "lr": 0.001, "epoch_time": 126.0, "data_wait": 31.6,
           "gpu_ratio": 0.75, "is_best": True, "bad_epochs": 0},
          {"epoch": 2, "train": {"loss": 0.74, "heatmap": 0.48, "offset": 0.22,
                                 "cls": 0.041},
           "val": {"loss": 0.58, "heatmap": 0.43, "offset": 0.13,
                   "cls": 0.022} if val else None,
           "lr": 0.0005, "epoch_time": 57.5, "data_wait": 2.8,
           "gpu_ratio": 0.95, "is_best": True, "bad_epochs": 0},
      ],
  }


def test_load_history_roundtrip(tmp_path: Path) -> None:
  path = tmp_path / "train_u1_head.json"
  path.write_text(json.dumps(_fake_history()), encoding="utf-8")
  hist = load_history(path)
  assert len(hist["epochs"]) == 2
  assert hist["meta"]["scheduler"] == "ReduceLROnPlateau"


def test_load_history_rejects_bad_structure(tmp_path: Path) -> None:
  path = tmp_path / "bad.json"
  path.write_text('{"meta": {}}', encoding="utf-8")
  with pytest.raises(ValueError):
    load_history(path)


def test_stage_series_fills_nan_when_no_val() -> None:
  s = stage_series(_fake_history(val=False))
  assert s["train_loss"].tolist() == [7.7, 0.74]
  assert s["val_loss"].size == 2
  assert not any(v == v for v in s["val_loss"])      # 全是 nan


def test_history_summary_best_and_ratio() -> None:
  rows = history_summary([_fake_history()], ["head"])
  assert rows[0]["stage"] == "head"
  assert rows[0]["best_epoch"] == 2
  assert rows[0]["best_val"] == pytest.approx(0.58)
  assert rows[0]["epochs_run"] == 2
  # 等数据 34.4s / 总 183.5s
  assert rows[0]["data_wait_ratio"] == pytest.approx(34.4 / 183.5, rel=1e-6)
  assert rows[0]["early_stopped"] is False


def test_plot_history_returns_figure_with_8_panels() -> None:
  fig = plot_history([_fake_history(), _fake_history()], ["head", "finetune"])
  assert len(fig.axes) == 8
  labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
  assert "head 训练" in labels and "finetune 验证" in labels


def test_concat_run_series_renumbers_epochs() -> None:
  """head(2 轮) + finetune(2 轮) 拼成 1..4 的连续 epoch"""
  s = concat_run_series([_fake_history(), _fake_history()])
  assert s["epoch"].tolist() == [1.0, 2.0, 3.0, 4.0]
  assert s["train_loss"].size == 4
  assert s["val_loss"][-1] == pytest.approx(0.58)


def test_run_summary_picks_best_across_stages() -> None:
  better = _fake_history()
  better["epochs"][1]["val"]["loss"] = 0.10      # finetune 更好
  r = run_summary([_fake_history(), better])
  assert r["epochs"] == 4
  assert r["best_val"] == pytest.approx(0.10)
  # 跨阶段连续编号：head 跑了 2 轮，最优在 finetune 的第 2 轮 → 全局第 4 轮
  assert r["best_epoch"] == 4
  assert r["epochs_planned"] == 4


def test_plot_comparison_returns_figure_with_10_panels() -> None:
  fig = plot_comparison([[_fake_history()], [_fake_history()]],
                        ["runA", "runB"])
  # 8 张曲线图（loss 训练/验证 + heatmap + offset + cls + 包络 + lr + gpu）
  # + 条形图 + 摘要
  assert len(fig.axes) == 10
  titles = [ax.get_title() for ax in fig.axes]
  assert any("Offset" in t for t in titles)
  assert any("包络" in t for t in titles)
  # 图例统一放 figure 顶部（不在每个子图里重复）
  assert fig.legends, "缺少统一图例"
  labels = [t.get_text() for t in fig.legends[0].get_texts()]
  assert any("runA" in t for t in labels)
  assert any("runB" in t for t in labels)
  # 图例带最终名次（#1 …）
  assert all(t.startswith("#") for t in labels)


def test_plot_comparison_scales_with_many_runs() -> None:
  """多次训练时画布要自动增高、图例包含全部条目（不挤在一起）"""
  runs = [[_fake_history()] for _ in range(20)]
  names = [f"run{i:02d}" for i in range(20)]
  fig = plot_comparison(runs, names)
  assert fig.get_figheight() > 10          # 默认 8.6 + 多行摘要
  assert len(fig.legends[0].get_texts()) == 20


def _long_history(n: int, best_at: int, best_val: float,
                  final_val: float) -> dict:
  """构造一份 n 轮的记录：`best_at` 那轮 val loss 最低（模拟早停）。"""
  epochs = []
  for i in range(1, n + 1):
    v = best_val if i == best_at else final_val + (n - i) * 0.01
    epochs.append({
        "epoch": i,
        "train": {"loss": 1.0, "heatmap": 0.5, "offset": 0.1, "cls": 0.05},
        "val": {"loss": v, "heatmap": v / 2, "offset": 0.1, "cls": 0.05},
        "lr": 1e-3, "epoch_time": 10.0, "data_wait": 1.0, "gpu_ratio": 0.9,
        "is_best": i == best_at, "bad_epochs": n - i,
    })
  return {
      "meta": {"ckpt": "models/ckpt_x.pt", "epochs": n, "lr_init": 1e-3,
               "optimizer": "Adam", "scheduler": "ReduceLROnPlateau",
               "amp": True, "trainable_params": 100, "total_params": 1000,
               "val_interval": 1, "early_stopping_patience": 4},
      "epochs": epochs,
  }


def test_plot_comparison_ranks_by_best_not_final() -> None:
  """早停时末轮不代表模型好坏：名次要按最优 val loss 排"""
  # A 早停在第 3 轮（0.30，之后变差）；B 一直练到底、末轮 0.35
  a = _long_history(12, best_at=3, best_val=0.30, final_val=0.50)
  b = _long_history(12, best_at=12, best_val=0.35, final_val=0.35)
  fig = plot_comparison([[a], [b]], ["early_stop", "full"])
  labels = [t.get_text() for t in fig.legends[0].get_texts()]
  assert labels[0].startswith("#1") and "early_stop" in labels[0]
  assert labels[0].endswith("最优@3")
  assert labels[1].startswith("#2") and "full" in labels[1]


def test_plot_comparison_adds_tail_zoom_inset() -> None:
  """足够长的曲线会在指标图右上角嵌「末段放大」小图"""
  a = _long_history(12, best_at=8, best_val=0.30, final_val=0.32)
  fig = plot_comparison([[a], [a]], ["runA", "runB"])
  assert len(fig.axes) == 10              # 主面板数量不变
  # 嵌图是 child axes，不在 fig.axes 里
  insets = [c for ax in fig.axes for c in ax.child_axes]
  assert len(insets) == 5                 # tr / val / hm / reg / cls 各一个
  assert all("放大" in c.get_title() for c in insets)


def test_plot_comparison_no_inset_for_short_history() -> None:
  """只有 2 轮时没有「尾巴」可放大，不嵌小图"""
  fig = plot_comparison([[_fake_history()], [_fake_history()]], ["a", "b"])
  assert len(fig.axes) == 10
  assert not any(ax.child_axes for ax in fig.axes)


def test_envelope_is_monotonic() -> None:
  """「最优包络」面板的曲线只能下降（= 早停到这一轮时的最好 val）"""
  fig = plot_comparison([[_long_history(6, best_at=3, best_val=0.2,
                                        final_val=0.9)]], ["a"])
  env_ax = next(ax for ax in fig.axes if "包络" in ax.get_title())
  line = env_ax.get_lines()[0]
  y = line.get_ydata()
  assert all(b <= a + 1e-12 for a, b in zip(y[:-1], y[1:]))

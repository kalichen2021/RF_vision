"""`src/training/display.py` 的单元测试（只验证渲染内容，不启动 Live）。"""

from __future__ import annotations

from rich.console import Console

from src.training.display import TrainDisplay, make_table


def _rec(epoch: int, vloss: float, *, best: bool = False,
         bad: int = 0, peak: float = 0.6) -> dict:
  return {
      "epoch": epoch,
      "train": {"loss": 0.5 / epoch, "heatmap": 0.3 / epoch,
                "offset": 0.2 / epoch, "cls": 0.001},
      "val": {"loss": vloss, "heatmap": 0.3, "offset": 0.09, "cls": 0.001},
      "lr": 6e-4, "epoch_time": 180.0, "data_wait": 6.0,
      "gpu_ratio": 0.96, "is_best": best, "bad_epochs": bad,
      "hm_peak": peak,
      "loss_weights": [1.0, 1.02, 8.3],
      "loss_ema": {"hm": 0.24, "reg": 0.08, "cls": 0.0012},
  }


def _text(table) -> str:
  console = Console(record=True, width=200)
  console.print(table)
  return console.export_text()


def test_table_has_all_metric_columns() -> None:
  records = [_rec(1, 0.45, best=True), _rec(2, 0.41, bad=1)]
  text = _text(make_table(records, compact=False, best_epoch=1))

  for col in ("Ep", "T-Loss", "T-HM", "T-Off", "T-Cls",
              "V-Loss", "V-HM", "V-Off", "V-Cls", "Peak", "dBest", "GPU"):
    assert col in text, f"缺少列 {col}"
  assert "best" in text and "no improve 1" in text
  assert "-0.0400" in text          # 第 2 轮 dBest
  assert "0.4500" in text and "0.4100" in text


def test_compact_table_drops_train_components() -> None:
  records = [_rec(1, 0.45)]
  text = _text(make_table(records, compact=True))

  assert "T-HM" not in text and "T-Off" not in text
  assert "V-HM" in text and "V-Loss" in text


def test_footer_shows_weights_and_ema() -> None:
  footer = TrainDisplay._footer_text(_rec(1, 0.45))

  assert "权重 hm/off/cls=1.00/1.02/8.30" in footer
  assert "EMA hm/off/cls=0.2400/0.0800/0.0012" in footer


def test_disabled_display_is_noop() -> None:
  display = TrainDisplay(enabled=False)
  display.open()
  display.start_epoch(1, 10)
  display.update(5, "loss 1.0")
  display.end_epoch(_rec(1, 0.45))
  display.close()
  display.print_summary("x")
  assert display.enabled is False

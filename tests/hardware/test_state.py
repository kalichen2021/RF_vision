"""`src/hardware/state.py` 的单元测试。"""

from __future__ import annotations

import pytest

from src.hardware.state import (estimate_pitch_center, load_pitch_center,
                                save_pitch_center)


def _layer(pitch: float, mean_y: float, n: int) -> list[tuple[float, float, float]]:
  """构造同一 pitch 层里 n 帧、中心 y 都等于 mean_y 的样本。"""
  return [(pitch, mean_y, 0.8) for _ in range(n)]


def test_estimate_pitch_center_two_layers() -> None:
  """两层样本：目标在低层偏下、高层偏上，视中心 pitch 应在中间。"""
  samples = _layer(-8.0, 0.70, 10) + _layer(8.0, 0.30, 10)

  pitch, detail = estimate_pitch_center(samples)

  assert pitch == pytest.approx(0.0, abs=1e-6)
  assert detail == {"-8.00": 10, "+8.00": 10}


def test_estimate_pitch_center_extrapolates() -> None:
  """两层都在中心同一侧时，应外推到 y=0.5（而不是简单取均值）。"""
  samples = _layer(0.0, 0.70, 10) + _layer(8.0, 0.50, 10)

  pitch, _ = estimate_pitch_center(samples)

  assert pitch == pytest.approx(8.0, abs=1e-6)


def test_estimate_pitch_center_single_layer_fallback() -> None:
  """只有一层证据：按竖直视场角把画面偏移换算成角度。"""
  samples = _layer(4.0, 0.60, 10)

  pitch, _ = estimate_pitch_center(samples, fov_v=45.0)

  # y 偏下 0.1 个画面 = 视线上抬过多 4.5°，所以该往下压 4.5°
  assert pitch == pytest.approx(4.0 - 0.1 * 45.0)


def test_estimate_pitch_center_needs_enough_hits() -> None:
  """每层帧数不足时不给结论。"""
  samples = _layer(-8.0, 0.7, 3) + _layer(8.0, 0.3, 3)

  pitch, detail = estimate_pitch_center(samples, min_hits=8)

  assert pitch is None
  assert sum(detail.values()) == 6


def test_save_and_load_pitch_center(tmp_path) -> None:
  """落盘 / 读回；文件缺失时返回默认值。"""
  path = tmp_path / "gimbal_state.json"

  save_pitch_center(1.25, path, samples=42, source="scan")

  assert load_pitch_center(path=path) == pytest.approx(1.25)
  assert load_pitch_center(default=-9.0, path=tmp_path / "missing.json") == -9.0

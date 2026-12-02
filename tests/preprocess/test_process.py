"""`src/preprocess/process.py` 的单元测试。"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from src.preprocess.area_sampler import AreaSampler
from src.preprocess.perspective import fit_digit_area, quad_area
from src.preprocess.process import _parse_margin_range, save_sample
from src.utils.feature_extration import inset_quad


def test_parse_margin_range_accepts_three_forms() -> None:
  """留边参数支持标量 / (lo, hi) / ((横lo,横hi), (纵lo,纵hi)) 三种写法"""
  assert _parse_margin_range(0.1) == ((0.1, 0.1), (0.1, 0.1))
  assert _parse_margin_range((0.05, 0.2)) == ((0.05, 0.2), (0.05, 0.2))
  assert _parse_margin_range(((0.05, 0.1), (0.15, 0.2))) == (
      (0.05, 0.1), (0.15, 0.2))
  # 端点乱序 / 越界都会归正
  assert _parse_margin_range(((0.1, 0.05), (-1, 0.9))) == (
      (0.05, 0.1), (0.0, 0.45))


def test_parse_margin_range_rejects_bad_shape() -> None:
  with pytest.raises(ValueError):
    _parse_margin_range(((0.1, 0.2), (0.3, 0.4), (0.5, 0.6)))


def test_save_sample_writes_gray_image_and_json(tmp_path) -> None:
  """训练样本落盘：灰度 PNG + 与之一一对应的 JSON 标签"""
  img = np.full((32, 48, 3), 200, np.uint8)
  labels = [{"digit": 3, "quad": [[1, 2], [3, 4], [5, 6], [7, 8]]}]

  img_path, lbl_path = save_sample(tmp_path, "s0", img, labels,
                                   extra={"source": "x.jpg"})

  assert img_path.name == "s0.png" and lbl_path.name == "s0.json"
  gray = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8),
                      cv2.IMREAD_UNCHANGED)
  assert gray.ndim == 2 and gray.shape == (32, 48)

  data = json.loads(lbl_path.read_text(encoding="utf-8"))
  assert data["image"] == "s0.png"
  assert data["width"] == 48 and data["height"] == 32
  assert data["source"] == "x.jpg"
  assert data["objects"][0]["digit"] == 3
  assert data["objects"][0]["quad"][0] == [1, 2]


def test_area_sampler_is_balanced() -> None:
  """分桶轮转：每 bins 次采样各桶恰好各取一次，面积覆盖整个区间。"""
  lo, hi, bins = 100.0, 300.0, 10
  sampler = AreaSampler(lo, hi, bins=bins, seed=0)
  values = sampler.sample_many(bins * 100)

  assert all(lo <= v <= hi for v in values)
  step = (hi - lo) / bins
  idx = np.clip(((np.asarray(values) - lo) / step).astype(int), 0, bins - 1)
  counts = np.bincount(idx, minlength=bins)
  assert list(counts) == [len(values) // bins] * bins


def test_area_sampler_degenerate_range() -> None:
  """退化成固定值时应稳定返回该值。"""
  sampler = AreaSampler(50.0, 50.0, bins=5, seed=1)
  assert sampler.sample_many(20) == [50.0] * 20


def test_fit_digit_area_hits_target() -> None:
  """把板位等比缩放后，内缩得到的数字四边形面积应精确命中目标。"""
  board = np.array([[50.0, 50.0], [150.0, 50.0],
                    [150.0, 150.0], [50.0, 150.0]])
  margin = (0.3, 0.35)
  before = quad_area(inset_quad(board, margin))
  target = before * 0.5

  fitted = fit_digit_area(board, margin, target, bounds=(300, 300))
  got = quad_area(inset_quad(fitted, margin))
  assert got == pytest.approx(target, rel=1e-6)
  # 中心不应漂移
  assert np.allclose(fitted.mean(axis=0), board.mean(axis=0))


def test_fit_digit_area_translates_not_shrinks_at_border() -> None:
  """贴边板位放大越界时应平移保面积，而不是缩小（缩小会让面积分布掉档）。"""
  board = np.array([[2.0, 2.0], [62.0, 2.0], [62.0, 62.0], [2.0, 62.0]])
  margin = (0.3, 0.3)
  before = quad_area(inset_quad(board, margin))
  target = before * 1.6                       # 放大后明显越界

  fitted = fit_digit_area(board, margin, target, bounds=(300, 300))
  got = quad_area(inset_quad(fitted, margin))
  assert got == pytest.approx(target, rel=1e-6)
  assert fitted[:, 0].min() >= 1.0 and fitted[:, 1].min() >= 1.0

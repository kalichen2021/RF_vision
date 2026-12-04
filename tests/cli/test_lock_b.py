"""`src/cli/main.py` 中 B 指定锁定的单元测试（纯视觉/控制逻辑，不连硬件）。"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

import src.cli.main as main


# ---------------------------------------------------------------- 测试替身
def det_result(items) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """把 `[(cx, cy, digit, score), ...]` 造成检测器输出的三张表。"""
  pts = torch.tensor([[[cx, cy]] * 4 for cx, cy, _d, _s in items],
                     dtype=torch.float32)
  digits = torch.tensor([d for _cx, _cy, d, _s in items], dtype=torch.long)
  scores = torch.tensor([s for *_xy, s in items], dtype=torch.float32)
  return pts, digits, scores


class FakeCap:
  """假的 `detector.cap`：每次读帧都成功。"""

  def __init__(self) -> None:
    self.frame = np.zeros((8, 8, 3), dtype=np.uint8)

  def read(self):
    return True, self.frame


class FakeDetector:
  """假的 CameraDetector：检测结果由回调决定。"""

  def __init__(self, result_fn) -> None:
    self.cap = FakeCap()
    self.thr = 0.3
    self.show = False           # 测试里不弹预览窗口
    self._result_fn = result_fn

  def rotate_frame(self, frame):
    return frame

  def crop_for_model(self, frame):
    side = min(frame.shape[:2])
    return frame, (0, 0, side)

  def detect(self, model_img):
    return self._result_fn()


class FakeGimbal:
  """假的云台：记录当前角度，`jog` 直接累加（用来验证闭环收敛）。"""

  def __init__(self) -> None:
    self.yaw = 0.0
    self.pitch = 0.0
    self.speed = None

  def set_speed(self, rpm=None, acc=None):
    self.speed = rpm

  def backhome(self, *args, **kwargs):
    self.yaw = self.pitch = 0.0

  def adjust_posi(self, yaw, pitch, mode="nearest", on_tick=None):
    self.yaw, self.pitch = float(yaw), float(pitch)

  def jog(self, dyaw=0.0, dpitch=0.0, mode="nearest", timeout=2.0,
          on_tick=None):
    self.yaw += float(dyaw)
    self.pitch += float(dpitch)

  def read_angle(self, axis):
    return self.yaw if axis == "yaw" else self.pitch


# ---------------------------------------------------------------- 基础判据
def test_center_error_directions() -> None:
  """偏右 / 偏上时，修正量都应为正（具体符号由 *_SIGN 决定）。"""
  dyaw, dpitch = main._center_error(0.6, 0.4)

  assert dyaw == pytest.approx(0.1 * main.LOCK_FOV_DEG * main.LOCK_YAW_SIGN)
  assert dpitch == pytest.approx(0.1 * main.LOCK_FOV_DEG * main.LOCK_PITCH_SIGN)


def test_is_centered_respects_tolerance() -> None:
  tol = main.LOCK_CENTER_TOL
  assert main._is_centered(0.5, 0.5)
  assert main._is_centered(0.5 + tol - 1e-9, 0.5 - tol + 1e-9)
  assert not main._is_centered(0.5 + tol + 0.01, 0.5)
  assert not main._is_centered(0.5, 0.5 - tol - 0.01)


def test_yaw_waypoints_cover_range() -> None:
  """航点应从 0 向外覆盖 yaw 量程，且不含 0（起点已经在那）。"""
  waypoints = main._yaw_waypoints()

  assert 0.0 not in waypoints
  lo, hi = main.hcfg.YAW_RANGE
  assert min(waypoints) >= lo and max(waypoints) <= hi
  assert any(w < 0 for w in waypoints) and any(w > 0 for w in waypoints)
  # 每一侧都由近到远，先走左边再扫右侧
  left = [w for w in waypoints if w < 0]
  right = [w for w in waypoints if w > 0]
  assert left == sorted(left, reverse=True)
  assert right == sorted(right)


def test_pitch_layers_start_at_zero() -> None:
  """搜索先看零位层，再接配置里的高低两层（去重）。"""
  layers = main._pitch_layers()

  assert layers[0] == 0.0
  assert set(main.hcfg.PITCH_RANGE).issubset(set(layers))


# ---------------------------------------------------------------- 检测解析
def test_grab_target_picks_best_of_same_id() -> None:
  """同一个 ID 有多个检出时取分数最高的。"""
  det = FakeDetector(lambda: det_result([
      (0.30, 0.50, 3, 0.50),
      (0.70, 0.60, 3, 0.90),
      (0.50, 0.50, 7, 0.99),
  ]))

  got = main.grab_target(det, target_id=3)

  assert got is not None
  assert got[0] == pytest.approx(0.70)
  assert got[1] == pytest.approx(0.60)
  assert got[2] == pytest.approx(0.90)


def test_grab_target_filters_low_score_and_wrong_id() -> None:
  det = FakeDetector(lambda: det_result([(0.5, 0.5, 3, 0.10)]))

  assert main.grab_target(det, target_id=3) is None
  assert main.grab_target(det, target_id=4) is None


# ---------------------------------------------------------------- 搜索
def test_search_target_stops_at_first_hit(monkeypatch) -> None:
  """扫到目标所在的航点就立刻返回，不再继续走后面的航点。"""
  monkeypatch.setattr(main, "LOCK_SEARCH_STEP", 30.0)
  monkeypatch.setattr(main, "LOCK_SETTLE", 0.0)
  gimbal = FakeGimbal()
  hit_yaw = -30.0

  def result():
    if abs(gimbal.yaw - hit_yaw) < 1e-6:
      return det_result([(0.5, 0.5, 5, 0.9)])
    return det_result([])

  pose = main.search_target(gimbal, FakeDetector(result), 5,
                            deadline=time.time() + 5.0)

  assert pose == (hit_yaw, 0.0)


def test_search_target_returns_none_after_deadline(monkeypatch) -> None:
  monkeypatch.setattr(main, "LOCK_SETTLE", 0.0)
  gimbal = FakeGimbal()

  pose = main.search_target(gimbal, FakeDetector(lambda: det_result([])), 5,
                            deadline=time.time() + 0.05)

  assert pose is None


# ---------------------------------------------------------------- 居中 / 保持
def test_center_target_succeeds_when_already_centered(monkeypatch) -> None:
  monkeypatch.setattr(main, "LOCK_CENTER_HOLD", 0.05)
  det = FakeDetector(lambda: det_result([(0.5, 0.5, 2, 0.9)]))

  ok, t_lock, pose, _sy, _sp = main.center_target(
      FakeGimbal(), det, 2, deadline=time.time() + 1.0, pose=(0.0, 0.0))

  assert ok
  assert t_lock <= 1.0
  assert pose == (0.0, 0.0)


def test_center_target_converges_from_offset(monkeypatch) -> None:
  """闭环应把偏移的目标推回中心（增益 0.8 时几步收敛）。"""
  monkeypatch.setattr(main, "LOCK_CENTER_HOLD", 0.05)
  gimbal = FakeGimbal()
  world_yaw = 10.0            # 目标所在的世界方位

  def result():
    # 云台往右（yaw 增大）转时目标在画面里往左移
    cx = 0.5 - (gimbal.yaw - world_yaw) / main.LOCK_FOV_DEG
    return det_result([(cx, 0.5, 8, 0.9)])

  ok, _t, pose, _sy, _sp = main.center_target(
      gimbal, FakeDetector(result), 8, deadline=time.time() + 2.0,
      pose=(0.0, 0.0))

  assert ok
  # 目标是「落在中心容差框内」，不要求精确到 0°，换算回角度判断即可
  assert abs(pose[0] - world_yaw) / main.LOCK_FOV_DEG <= main.LOCK_CENTER_TOL
  assert abs(pose[0]) > 0.0, "应真的往目标方向转了"


def test_center_target_flips_sign_when_wrong_way(monkeypatch) -> None:
  """方向装反（越推越偏）时，应自动翻转符号并把目标拉回中心。"""
  monkeypatch.setattr(main, "LOCK_CENTER_HOLD", 0.05)
  gimbal = FakeGimbal()
  world_yaw = 10.0

  def result():
    # 故意与 LOCK_YAW_SIGN=+1 相反：yaw 增大时目标往右移
    cx = 0.5 + (gimbal.yaw - world_yaw) / main.LOCK_FOV_DEG
    return det_result([(cx, 0.5, 4, 0.9)])

  ok, _t, pose, sign_yaw, _sp = main.center_target(
      gimbal, FakeDetector(result), 4, deadline=time.time() + 2.0,
      pose=(0.0, 0.0))

  assert ok
  assert sign_yaw == -1.0, "应已自动翻转 yaw 方向"
  assert abs(pose[0] - world_yaw) / main.LOCK_FOV_DEG <= main.LOCK_CENTER_TOL


def test_interp_yaw_between_segments() -> None:
  """扫掠段内线性插值，段前保持初始值，段后保持终点。"""
  segments = [(0.0, 2.0, 0.0, 20.0)]

  assert main._interp_yaw(-1.0, segments, -5.0) == pytest.approx(-5.0)
  assert main._interp_yaw(1.0, segments, -5.0) == pytest.approx(10.0)
  assert main._interp_yaw(5.0, segments, -5.0) == pytest.approx(20.0)


def test_interp_yaw_multiple_segments() -> None:
  """多段扫掠时，间隙里保持上一段终点。"""
  segments = [(0.0, 1.0, 0.0, -60.0), (3.0, 4.0, -60.0, 60.0)]

  assert main._interp_yaw(2.0, segments, 0.0) == pytest.approx(-60.0)
  assert main._interp_yaw(3.5, segments, 0.0) == pytest.approx(0.0)
  assert main._interp_yaw(9.0, segments, 0.0) == pytest.approx(60.0)


# ---------------------------------------------------------------- B 复用位置
def test_lock_target_reuses_remembered_pose(monkeypatch) -> None:
  """有记录位置时直接过去微调，不再全范围搜索，并回写居中后的位姿。"""
  monkeypatch.setattr(main, "LOCK_SETTLE", 0.0)
  monkeypatch.setattr(main, "LOCK_CENTER_HOLD", 0.05)
  monkeypatch.setattr(main, "LOCK_HOLD_TIME", 0.02)
  monkeypatch.setattr(main, "load_id_poses", lambda: {7: (20.0, -3.0)})
  saved: dict = {}
  monkeypatch.setattr(main, "save_id_poses",
                      lambda poses: saved.update(poses) or "fake.json")

  def no_search(*args, **kwargs):
    raise AssertionError("有记录位置时不应该再做全范围搜索")
  monkeypatch.setattr(main, "search_target", no_search)

  gimbal = FakeGimbal()
  det = FakeDetector(lambda: det_result([(0.5, 0.5, 7, 0.9)]))
  report = main.lock_target(gimbal, det, 7)

  assert report["locked"]
  assert report["pose"] == (20.0, -3.0)
  assert gimbal.yaw == pytest.approx(20.0)
  assert saved[7] == (20.0, -3.0)


def test_lock_target_falls_back_when_pose_is_stale(monkeypatch) -> None:
  """记录的位置上看不到目标时，退回全范围搜索并重新锁定。"""
  monkeypatch.setattr(main, "LOCK_SETTLE", 0.0)
  monkeypatch.setattr(main, "LOCK_CENTER_HOLD", 0.05)
  monkeypatch.setattr(main, "LOCK_HOLD_TIME", 0.02)
  monkeypatch.setattr(main, "load_id_poses", lambda: {7: (20.0, -3.0)})
  monkeypatch.setattr(main, "save_id_poses", lambda poses: "fake.json")

  gimbal = FakeGimbal()

  def fake_search(g, d, digit, deadline):
    g.adjust_posi(-15.0, 0.0)          # 搜索把云台带到了目标附近
    return -15.0, 0.0
  monkeypatch.setattr(main, "search_target", fake_search)

  def result():
    if abs(gimbal.yaw + 15.0) < 1e-6:
      return det_result([(0.5, 0.5, 7, 0.9)])
    return det_result([])              # 记录位置上什么都看不到

  report = main.lock_target(gimbal, FakeDetector(result), 7)

  assert report["locked"]
  assert report["pose"] == (-15.0, 0.0)


def test_hold_target_counts_off_center_frames() -> None:
  det = FakeDetector(lambda: det_result([(0.9, 0.9, 1, 0.9)]))

  assert main.hold_target(FakeGimbal(), det, 1, seconds=0.05,
                          pose=(0.0, 0.0)) == pytest.approx(0.0)


def test_hold_target_ratio() -> None:
  det = FakeDetector(lambda: det_result([(0.5, 0.5, 1, 0.9)]))

  assert main.hold_target(FakeGimbal(), det, 1, seconds=0.05,
                          pose=(0.0, 0.0)) == pytest.approx(1.0)

# src/cli/main.py
"""B 题上位机主入口。

当前实现 **A 自主巡检**：

- 云台先回到 yaw=0°、pitch=0°（API 角度，和题目要求的起始姿态一致）；
- 用 `Gimbal.scan_all` 走矩形扫描轨迹：yaw 拉到下限 → pitch 压到下限 →
  横扫整个 yaw 量程 → pitch 抬到上限 → 反向横扫回来，正好覆盖场内
  「高低两层交错」的目标；
- 摄像头在**后台线程**里持续识别，云台在转、识别不停；
- 限时 60 s，到点（或集齐 5 个 ID）立即冻结清单并输出。

用法::

    conda activate NNVN
    python src/cli/main.py
"""

import argparse
import sys
import threading
import time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.camera_cfg import CameraConfig as ccfg
from configs.hardware_cfg import HardwareConfig as hcfg
from configs.realtime_cfg import RealtimeConfig as rtcfg
from src.cli.realtime_infer import build_detector
from src.hardware.com import Gimbal
from src.hardware.state import (estimate_pitch_center, load_pitch_center,
                                save_pitch_center)

# ---------------- 云台标定量程 ----------------
# 与 teach_zero / setup_zero 时写进驱动器的零点一致：
# API 角度 = 驱动器内部角度 + 量程最小角
GIMBAL_YAW_MIN = -70.0
GIMBAL_PITCH_MIN = -55.0

# ---------------- A 自主巡检参数 ----------------
SCAN_TIME_LIMIT = 60.0     # s，题目规定的巡检时长（到点冻结清单）
SCAN_RPM = 3              # 扫描转速；实际转速远低于标称，太慢会超时
SCAN_GAP = 0.0             # 每步停稳后的额外等待（秒）
SCAN_MODE = "nearest"      # 每步就近转，避免绕一整圈
SCAN_TIMEOUT = 30.0        # 单步移动最长等待（s）；横扫 120° 在低速下会超过 10s

# 识别确认：同一 ID 要在多帧里稳定出现才上报，避免瞬时误检
SCAN_THR = 0.45            # 单帧检测分数阈值（巡检时适当放宽，靠多帧确认兜底）
HIT_SCORE = 0.45           # 低于该分数的检出不计入命中
CONFIRM_HITS = 5           # 同一 ID 至少命中多少帧才确认（约 0.2 s）
CONFIRM_SCORE = 0.60       # 确认还要求最高分达到该值
TARGET_COUNT = 5           # 场内静止目标数（集齐后可提前结束）

# 目标大致在同一水平线上：巡检结束后用扫描过程中积累的检测样本估算
# 「视中心正好压在这条水平线上」的 pitch，并保存到 configs/gimbal_state.json
PITCH_MIN_LAYER_HITS = 8   # 每个 pitch 层至少多少帧检测才参与估算


def scan_digits(gimbal: Gimbal, detector) -> list[int]:
  """A 自主巡检：60 s 内扫描规定区域，返回确认的数字 ID 清单。

  云台动作在**主线程**串行执行（`scan_all` 本身自带停稳等待），摄像头
  采集 + 推理在**后台线程**并行执行；两边互不阻塞，扫描过程中经过的
  每个目标都能被连续多帧看到。

  扫描过程中还会按「当前 pitch」累计每个检测框的中心纵坐标；因为目标大致
  在同一水平线上，结束后拟合出「视中心正好压在这条线」的 pitch，写到
  `configs/gimbal_state.json`，后续模式可直接读取。

  Args:
      gimbal: 已打开串口的云台实例。
      detector: `src.serving.camera.CameraDetector`，需已打开摄像头。

  Returns:
      list[int]: 确认的 ID（按证据强度排序，最多 `TARGET_COUNT` 个）。
  """
  # 1) 回零：题目要求从 yaw=0°、pitch=0° 开始（这里 0° 是 API 角度）
  # gimbal.set_speed(rpm=20,acc=0)
  # gimbal.backhome(to_zero_point=False)
  gimbal.set_speed(rpm=SCAN_RPM, acc=1)

  hits: Counter[int] = Counter()      # 每个 ID 被稳定检出的帧数
  best: dict[int, float] = {}         # 每个 ID 的历史最高分
  samples: list[tuple[float, float, float]] = []   # (pitch, 检测中心 y, 分数)
  # 当前俯仰角（API 角度）：None = 该轴正在转动，角度不可信，样本丢弃
  pitch_state: dict[str, float | None] = {"pitch": None}
  lock = threading.Lock()
  stop = threading.Event()
  t0 = time.time()                    # 60 s 从这里开始算（回零已完成）

  # 起始 pitch：scan_all 第一次动的是 yaw，pitch 仍是当前位置
  cur_pitch = gimbal.read_angle('pitch')
  if cur_pitch is not None:
    pitch_state["pitch"] = float(cur_pitch)
  saved = load_pitch_center()
  if saved is not None:
    print(f"[A] 上次保存的视中心 pitch：{saved:+.2f}°")

  def _confirmed() -> list[int]:
    """按证据强度（命中帧数 × 最高分）排序的确认 ID，最多 TARGET_COUNT 个。"""
    ids = [d for d in hits
           if hits[d] >= CONFIRM_HITS and best.get(d, 0.0) >= CONFIRM_SCORE]
    ids.sort(key=lambda d: hits[d] * best[d], reverse=True)
    return ids[:TARGET_COUNT]

  def _worker() -> None:
    """后台识别线程：不断读帧 → 推理 → 累积各 ID 的命中证据。"""
    errors = 0
    while not stop.is_set():
      ok, frame = detector.cap.read()
      if not ok or frame is None:
        time.sleep(0.01)
        continue

      try:
        frame = detector.rotate_frame(frame)
        model_img, _ = detector.crop_for_model(frame)
        pts, digits, scores = detector.detect(model_img)
        errors = 0
      except Exception as exc:          # 显存 / 驱动异常时不要让线程静默死掉
        errors += 1
        if errors >= 20:
          print(f"!! 巡检识别连续失败 {errors} 次，停止识别线程：{exc}")
          stop.set()
          break
        time.sleep(0.05)
        continue

      new_ids: list[tuple[int, int, float]] = []
      enough = False
      # 检测框中心在模型输入里的归一化纵坐标（0.5 = 画面中心；裁切是居中的，
      # 所以与整帧画面的纵向中心一致）
      centers_y = pts[:, :, 1].mean(dim=1).tolist()
      with lock:
        # 到点后不再累积：清单按 60 s 截止时间冻结
        if time.time() - t0 >= SCAN_TIME_LIMIT:
          stop.set()
          break
        pitch_now = pitch_state["pitch"]
        for d, s, cy in zip(digits.tolist(), scores.tolist(), centers_y):
          d, s = int(d), float(s)
          if s < HIT_SCORE:
            continue
          hits[d] += 1
          best[d] = max(best.get(d, 0.0), s)
          if pitch_now is not None:
            samples.append((float(pitch_now), float(cy), s))
        confirmed = _confirmed()
        # 命中数刚好踩到门槛 = 首次确认，只打一条进度
        new_ids = [(d, hits[d], best[d]) for d in confirmed
                   if hits[d] == CONFIRM_HITS]
        enough = len(confirmed) >= TARGET_COUNT

      for d, n, s in new_ids:
        print(f"[巡检] 确认数字 {d}（命中 {n} 帧，最高分 {s:.2f}）")
      if enough:
        print("[巡检] 已集齐 5 个目标，识别提前结束（清单已锁定，云台走完当前路径）")
        stop.set()
        break

  print(f"[A] 自主巡检开始：yaw {hcfg.YAW_RANGE}°，pitch {hcfg.PITCH_RANGE}°，"
        f"限时 {SCAN_TIME_LIMIT:.0f}s")

  def _on_step(axis: str, angle: float, done: bool) -> None:
    """scan_all 每步的回调：跟踪当前 pitch，供识别线程给样本标注角度。"""
    if axis != "pitch":
      return                        # yaw 转动不影响俯仰角
    with lock:
      pitch_state["pitch"] = float(angle) if done else None

  thread = threading.Thread(target=_worker, name="scan-infer", daemon=True)
  thread.start()
  try:
    # 2) 矩形扫描：下排横扫 → 抬升 → 上排横扫，返回起点
    gimbal.scan_all({
        "yaw_range": hcfg.YAW_RANGE,
        "pitch_range": hcfg.PITCH_RANGE,
        "mode": SCAN_MODE,
        "gap": SCAN_GAP,
        "timeout": SCAN_TIMEOUT,
    }, on_step=_on_step)
  except Exception as exc:             # 串口 / 电机异常时保留已识别的结果
    print(f"!! 扫描过程中出错，提前结束：{exc}")
  finally:
    stop.set()
    thread.join(timeout=2.0)

  cost = time.time() - t0
  with lock:
    result = _confirmed()
    snap = list(samples)
  print(f"[A] 巡检结束：用时 {cost:.1f}s，确认 {len(result)} 个 ID：{result}")

  # 3) 目标大致在同一水平线上：拟合 pitch -> 画面中心 y，取 y=0.5 的 pitch
  pitch_center, detail = estimate_pitch_center(
      snap, min_hits=PITCH_MIN_LAYER_HITS)
  if pitch_center is None:
    print(f"!! 检测样本不足以估算视中心 pitch（分层 {detail}），本次不保存")
  else:
    path = save_pitch_center(pitch_center, samples=len(snap),
                             layers=detail, source="scan")
    print(f"[A] 视中心压在目标水平线上的 pitch：{pitch_center:+.2f}°"
          f"（样本 {len(snap)} 帧，分层 {detail}）")
    print(f"[A] 已保存 -> {path}")
  if cost > SCAN_TIME_LIMIT:
    print(f"!! 云台动作超过限时 {SCAN_TIME_LIMIT:.0f}s，清单已按截止时间冻结"
          f"（可调大 SCAN_RPM 或检查机械限位）")
  elif not result:
    print("!! 没有识别到任何数字：检查摄像头画面、目标是否在场、识别阈值")
  return result


def main(argv: list[str] | None = None) -> int:
  """交互入口：初始化云台 / 摄像头，按 A 执行自主巡检。"""
  del argv  # 预留：后续可接裁判指令（B/C/D）
  try:
    gimbal = Gimbal(hcfg.SERIAL_PORT, hcfg.SERIAL_BAUDRATE,
                    yaw_min=GIMBAL_YAW_MIN, pitch_min=GIMBAL_PITCH_MIN)
  except Exception as exc:
    print(f"打开云台失败（{hcfg.SERIAL_PORT}）：{exc}")
    return 1

  # 巡检用不到显示，no_show=True 省 CPU；识别参数在 build_detector 内部组装
  detector = build_detector(
      argparse.Namespace(
          camera=ccfg.CAMERA_INDEX,
          thr=SCAN_THR,
          topk=ccfg.TOPK,
          no_show=True,
          save=False,
          max_fps=ccfg.MAX_FPS,
          rotate=ccfg.ROTATE,
          input_mode=rtcfg.INPUT_MODE,
          view=rtcfg.VIEW_MODE,
          record=None,
          record_fps=rtcfg.RECORD_FPS,
          record_fourcc=rtcfg.RECORD_FOURCC,
          heatmap=False))

  with detector:
    if not detector.is_open:
      print(f"打开摄像头失败（index={ccfg.CAMERA_INDEX}）："
            "可能被其它程序占用，或换一个序号（0/1/2…）")
      return 1
    # 初始化云台
    print(f"摄像头 {ccfg.CAMERA_INDEX} 已打开，分辨率 ，")
    print("初始化云台")
    gimbal.set_speed(rpm=20,acc=0)
    gimbal.backhome(to_zero_point=False)

    while True:
      try:
        input_str = input("模式： A[自主巡检] / Q[退出] > ")
      except (EOFError, KeyboardInterrupt):
        print()
        break
      match input_str.strip().upper():
        case "A":
          scan_digits(gimbal, detector)
        case "Q" | "QUIT" | "EXIT":
          break
        case _:
          print("未知输入：输入 A 开始自主巡检，Q 退出")
  return 0


if __name__ == "__main__":
  sys.exit(main())

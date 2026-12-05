# src/cli/main.py
"""B 题上位机主入口（二维视觉巡检云台）。

当前实现：

**A 自主巡检**（`scan_digits`）：

- 云台先回到 yaw=0°、pitch=0°（API 角度，和题目要求的起始姿态一致）；
- 用 `Gimbal.scan_all` 走矩形扫描轨迹：yaw 拉到下限 → pitch 压到下限 →
  横扫整个 yaw 量程 → pitch 抬到上限 → 反向横扫回来，正好覆盖场内
  「高低两层交错」的目标；
- 摄像头在**后台线程**里持续识别，云台在转、识别不停；
- 限时 60 s，到点（或集齐 5 个 ID）立即冻结清单并输出；
- 结束后按检测样本估计「视中心压在目标水平线上」的 pitch 并保存。

**B 指定锁定**（`lock_target`）：

- 先低速直达 A 巡检记录的目标位置（保证目标已在视野内）；
- 再做视觉闭环微调，把目标拉到画面正中心并保持；
- 不做全范围搜索、不回零。

**X 手动预览**（`run_manual_preview`）：

- 弹窗实时显示识别结果；方向键（或 A/D、W/S）直接转云台；
- `+` / `-` 动态调整识别阈值，左上角 HUD 显示当前 yaw / pitch / 阈值。

用法::

    conda activate NNVN
    python src/cli/main.py
"""

# TODO: A -> B 注意目标重摆放

import argparse
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from configs.camera_cfg import CameraConfig as ccfg
from configs.hardware_cfg import HardwareConfig as hcfg
from configs.realtime_cfg import RealtimeConfig as rtcfg
from src.cli.realtime_infer import build_detector
from src.hardware.com import Gimbal
from src.hardware.command import set_quiet
from src.hardware.state import (estimate_pitch_center, load_id_poses,
                                load_pitch_center, save_id_poses,
                                save_pitch_center)

# ---------------- 云台标定量程 ----------------
# 与 teach_zero / setup_zero 时写进驱动器的零点一致：
# API 角度 = 驱动器内部角度 + 量程最小角
GIMBAL_YAW_MIN = -70.0
GIMBAL_PITCH_MIN = -50.0

# ---------------- A 自主巡检参数 ----------------
SCAN_TIME_LIMIT = 60.0     # s，题目规定的巡检时长（到点冻结清单）
SCAN_RPM = 3              # 扫描转速；实际转速远低于标称，太慢会超时
SCAN_GAP = 0.0             # 每步停稳后的额外等待（秒）
SCAN_MODE = "nearest"      # 每步就近转，避免绕一整圈
SCAN_TIMEOUT = 30.0        # 单步移动最长等待（s）；横扫 120° 在低速下会超过 10s

# 识别确认：同一 ID 要在多帧里稳定出现才上报，避免瞬时误检
SCAN_THR = 0.6            # 单帧检测分数阈值（巡检时适当放宽，靠多帧确认兜底）
HIT_SCORE = 0.45           # 低于该分数的检出不计入命中
CONFIRM_HITS = 5           # 同一 ID 至少命中多少帧才确认（约 0.2 s）
CONFIRM_SCORE = 0.60       # 确认还要求最高分达到该值
TARGET_COUNT = 5           # 场内静止目标数（集齐后可提前结束）

# 目标大致在同一水平线上：巡检结束后用扫描过程中积累的检测样本估算
# 「视中心正好压在这条水平线上」的 pitch，并保存到 configs/gimbal_state.json
PITCH_MIN_LAYER_HITS = 8   # 每个 pitch 层至少多少帧检测才参与估算
# 记录位置时取分数最高的前几帧，用「偏移矢量反推」后加权平均（多帧抵消抖动）
POSE_TOP_K = 10

# 运动门控（卡尔曼）：A 巡检时过滤「不随云台同步运动」的环境误检。
# 真数字固定在场内，云台左右扫时它在画面里的 x 位置按固定斜率移动；
# 镜头脏点 / 云台结构反射等假目标斜率≈0，背景随机误检的斜率则乱跳。
KF_MIN_FRAMES = 3        # 卡尔曼至少更新几帧才信任（前几帧只初始化，不计数）
KF_RESET_GAP = 1.0       # 同一 ID 超过该秒数没再出现就重建跟踪器（防串 ID）
KF_RESID_MAX = 0.20      # 单帧观测残差上限（归一化 cx）：超过视为跳变，丢弃该帧
KF_SLOPE_MIN = 0.004     # |d(cx)/d(yaw)| 下限（/度）：低于它=不随云台动的假目标
KF_SLOPE_MAX = 0.08      # 斜率上限（/度）：期望 ≈ 1/FOV ≈ 0.018，留足裕量
KF_R_MEAS = 1e-4         # 观测噪声方差（归一化 cx 的平方）

# ---------------- B 指定锁定参数 ----------------
# 题目：裁判依次指定 3 个不同 ID；每次从统一零位开始，20 s 内先在前 15 s
# 完成「连续 1 s 有效居中」，随后测量 5 s 保持效果
LOCK_TIME_LIMIT = 20.0      # 单次测试总时长（s，只用于报告）
LOCK_CENTER_WINDOW = 15.0   # 前 15 s 内必须完成连续居中
LOCK_HOLD_TIME = 5.0        # 之后的保持测量时长（s）
LOCK_CENTER_HOLD = 1.0      # 「有效居中」要求的连续时长（s）
LOCK_CENTER_TOL = 0.02      # 居中容差（归一化，0.02 ≈ 画面中心 ±2%，矢量基本归零）
LOCK_MISS_MAX = 3           # 连续漏检多少帧才判定目标真正丢失（偶发漏检不判丢失）
LOCK_MIN_SCORE = 0.4       # 低于该分数的检出直接丢弃
LOCK_DETECT_THR = 0.45     # B 识别阈值：低于 A 巡检的 0.6，确保闭环能持续检测到目标
# 画面视场角（度）：把「像素偏差」换算成云台角度；实测标定后改
# configs/camera_cfg.py::FOV_DEG 即可
LOCK_FOV_DEG = ccfg.FOV_DEG
# 闭环方向：把目标往中心推时越推越偏，就把对应符号改成 -1
LOCK_YAW_SIGN = -1          # 现场实测：yaw 正向修正会越修越偏，正确符号为 -1
LOCK_PITCH_SIGN = +1        # 目标偏下(cy>0.5)时要往下压(pitch 减小)：符号 +1
LOCK_GAIN = 0.8             # 比例增益（<1 更稳，>1 更快但易振荡）
LOCK_MAX_STEP = 3.0         # yaw 单次修正的最大角度（度），防止大偏差冲过头
LOCK_PITCH_MAX_STEP = 1.5   # pitch 单次修正上限（度）：俯仰比偏航更保守，防甩出视野
LOCK_MAX_ITERS = 8          # 闭环最多修正几轮（超出即放弃，避免电机持续转）
LOCK_SEARCH_STEP = 15.0     # 搜索航点的 yaw 间距（度，需小于视场角）
LOCK_SEARCH_RPM = 8         # 闭环微调时的转速（慢一点，防过冲）
LOCK_TRAVEL_RPM = 10        # 回零 / 去记录位置 / 航点间移动的转速（快）
LOCK_TRAVEL_TOL = 20        # 高速回位/航点的到位容差（脉冲，≈2.2°）
# 闭环 yaw 离量程端点多留一点：内部角 0°/360° 是固件编码边界，
# 顶到端点时 nearest 可能按正向绕一整圈，看起来就是“对准了又转一圈”。
LOCK_RANGE_MARGIN = 0.5
# 「停一下 → 检测 → 矫正 → 再停 → 再检测」：每次移动后先停稳再看几帧
LOCK_LOOK_SETTLE = 1      # 到位后等多久再开始检测（s，等画面不震；归位后要更稳）
LOCK_LOOK_FRAMES = 4        # 每次停下来看几帧（取最高分，避开偶然漏检）
LOCK_LOOK_DRAIN = 8         # 停下来先丢弃几帧相机缓冲（避免拿到运动中的旧画面）
# 闭环保护：修正把目标甩出画面 / 方向装反时的自动恢复
LOCK_LOST_BACKTRACK = 0.6   # 目标丢失超过该时长（s）就退回上一次看到它的位姿
LOCK_SIGN_FLIP_EPS = 0.03   # 修正后误差反而变大超过该值（归一化）-> 判定方向反了
LOCK_SIGN_FLIP_MIN_STEP = 0.3  # 单步小于该角度（度）时不做方向翻转判断（噪声）

# ---------------- C 平台锁定（跟踪）参数 ----------------
# 目标持续移动时，云台用「位置模式 + 帧率级小步进」跟随；卡尔曼估计目标
# 位置和速度，用速度做延迟补偿（瞄准它下一时刻应在的位置，避免走过头）。
TRACK_FOV_DEG = ccfg.FOV_DEG
TRACK_YAW_SIGN = -1         # 与 B 一致（现场已确认方向）
TRACK_PITCH_SIGN = +1       # 与 B 一致
LOCK_TRAKEING_THR = 0.55    # C 跟随阈值
TRACK_GAIN = 0.3             # 反馈增益
TRACK_MAX_STEP = 4.1        # yaw 单帧最大步进（度）
TRACK_PITCH_MAX_STEP = 2  # pitch 单帧最大步进（度）
# 死区要小：低通已把噪声抹平，死区只用来挡残余噪声。太大（比如 0.05=2.75°）
# 会让误差在 2.75° 内就不动，增益/步进再大也没用，表现为“不跟手、居中差一截”。
TRACK_DEADBAND = 0.008      # 死区（归一化，0.015≈0.8°）
TRACK_MISS_MAX = 5          # 连续漏检多少帧才停止跟随（预测期间仍跟随）
# 目标长期丢失后的处理：从边界消失->朝消失方向追；画面内消失->原地等；超时->回零
LOST_EDGE_THR = 0.12        # 最后位置离画面边缘这么近就算「从边界消失」
LOST_SEARCH_STEP = 2.5      # 搜索找回时每帧朝当前方向转多少度
LOST_SEARCH_TIME = 8.0      # 主动搜索找回最长时间（s）；超时才回零等待
LOST_WAIT_TIME = 2.0        # 画面内消失时先原地等多久（s），等不到再开始搜索
TRACK_LATENCY = 0.1         # 延迟补偿（秒）
TRACK_COMP_MAX = 0.03       # 延迟补偿量上限（归一化，≈1.65°），防目标急停时过冲
TRACK_LPF = 0.5             # 目标中心低通平滑系数（越大越平滑、越不超前）
TRACK_RPM = 15              # 跟踪转速（更快响应，快速目标才跟得上）
TRACK_TEST = False          # 测试开关：True 时 HUD 额外显示误差/速度/步进，便于调参
# D（遮挡重捕获）用 C 环路锁定时的「有效居中」判定：
# 目标停在死区边缘（偏一点点）是合理状态——容差在 B/C 的基础上再加一个死区，
# 避免「画面看着已经居中、程序却永远判不中」导致锁定 / 重捕获超时。
TRACK_CENTER_TOL = LOCK_CENTER_TOL + TRACK_DEADBAND   # 归一化容差
# 最小修正步长（度）：驱动器启动死区 ≈10 脉冲 ≈1.1°，误差确实超容差时
# 保证每步至少走这么多，否则「差一点点但电机不动」会死锁。
TRACK_MIN_STEP = 1.2

# ---------------- D 遮挡重捕获参数 ----------------
# 题目：先自动锁定目标 → 被完全遮挡 ~2s → 移除遮挡后 8s 内重新完成
#       「连续 1s 有效居中」；共 3 次；遮挡期间目标可能移动；不得锁定其他 ID。
# 搜索 / 锁定 / 重捕获全部复用 C 的帧级跟踪环路（_TrackLoop：卡尔曼 + 低通 +
# 实测角小步进 + 丢失自动搜索），和 C 完全一致；这里只控制各阶段时间窗口。
D_LOST_FRAMES = 6           # 连续多少帧看不到就判定「被遮挡」
# 锁定阶段不设时限：连续跟踪直到锁定或用户按 q/ESC 手动停止。
# 题目是「移除遮挡后 8s」，这里从「判定丢失」开始给 10s，含 ~2s 遮挡余量；
# 若现场偏紧可调大。
D_RECAP_WINDOW = 10.0       # 遮挡重捕获总窗口（s）
# search_target（保留的备用搜索工具）使用的扫描步长 / 转速
SEARCH_SWEEP_STEP = 3.0     # 每帧前进多少度（度/帧）
SEARCH_SWEEP_RPM = 15       # 扫描转速（rpm 决定电机实际跟随速度）

# ---------------- X 手动预览参数 ----------------
MANUAL_YAW_STEP = 2.0       # （无异步按键能力时的兑底）每次按键转多少度
MANUAL_PITCH_STEP = 2.0
MANUAL_RATE = 15.0          # 按住方向键时的转动速度（度/秒）
MANUAL_MAX_STEP = 3.0       # 单帧最多转多少度（防止卡顿后瞬移）
MANUAL_THR_STEP = 0.05      # 识别阈值每次调整幅度
MANUAL_RPM = 8              # 手动转动的转速
MANUAL_YAW_SIGN = -1        # 按「右」时 yaw 增大；实际方向反了就改 -1
MANUAL_PITCH_SIGN = -1      # 按「上」时 pitch 增大；实际方向反了就改 -1
# waitKeyEx 方向键码：Windows / Linux(GTK) / macOS 各一套，全部兼容
_MANUAL_KEY_LEFT = {2555904, 65363, 63235}
_MANUAL_KEY_RIGHT = {2424832, 65361, 63234}
_MANUAL_KEY_UP = {2490368, 65362, 63232}
_MANUAL_KEY_DOWN = {2621440, 65364, 63233}
# Windows 虚拟键码：用来判断「按键现在是否按住」（支持按住连续转、松开即停）
_VK_LEFT, _VK_UP, _VK_RIGHT, _VK_DOWN = 0x25, 0x26, 0x27, 0x28
_VK_A, _VK_D, _VK_W, _VK_S = 0x41, 0x44, 0x57, 0x53


def _key_held(vk: int) -> bool:
  """按键是否处于按住状态（Windows：GetAsyncKeyState；其他系统返回 False）。"""
  global _USER32
  if _USER32 is None:          # 首次调用时取一次 user32，避免每帧重复 import
    try:
      import ctypes
      _USER32 = ctypes.windll.user32
    except Exception:          # 非 Windows / 无 user32
      _USER32 = False
  if not _USER32:
    return False
  return bool(_USER32.GetAsyncKeyState(vk) & 0x8000)


_USER32 = None


def _preview_window_closed(name: str) -> bool:
  """预览窗口是否已被用户关掉（点 X / 系统关闭）。

  OpenCV 在窗口被销毁后再调 `imshow` 会重新建窗（就是「关不掉」的原因），
  所以每次显示前先查一下窗口是否还可见，不可见就不再重开。
  """
  try:
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
  except cv2.error:
    return True


def _interp_yaw(t: float, segments, initial: float) -> float:
  """根据扫掠记录 `(t0, t1, yaw0, yaw1)` 线性插值某一帧的 yaw（度）。

  A 巡检时 yaw 是连续扫的，检测帧只知道时间不知道角度；用每段移动的
  起止时间做线性插值即可得到「大概位置」（误差远小于 B 的 15° 航点搜索）。

  Args:
      t: 帧的采集时间（`time.time()`）。
      segments: `[(t0, t1, yaw0, yaw1), ...]`，按时间顺序。
      initial: 第一段之前的角度（扫描开始时的 yaw）。

  Returns:
      float: 估计的 yaw（度）。
  """
  yaw = initial
  for t0, t1, yaw0, yaw1 in segments:
    if t < t0:
      return yaw
    if t <= t1 and t1 > t0:
      return yaw0 + (yaw1 - yaw0) * (t - t0) / (t1 - t0)
    yaw = yaw1
  return yaw


def _draw_offset_vectors(vis, result) -> None:
  """在预览图上画每个目标中心 → 画面中心的偏移矢量箭头。

  箭头从目标中心指向画面中心：箭头越长 = 偏得越远；方向 = 该往哪边推。
  画面中心画一个白色十字作参考。
  """
  pts, _digits, _scores = result
  if pts is None or len(pts) == 0:
    return
  h, w = vis.shape[:2]
  cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
  cv2.drawMarker(vis, (int(round(cx0)), int(round(cy0))),
                 (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
  for pt in pts:
    cx = float(pt[:, 0].mean()) * (w - 1)
    cy = float(pt[:, 1].mean()) * (h - 1)
    cv2.arrowedLine(vis, (int(round(cx)), int(round(cy))),
                    (int(round(cx0)), int(round(cy0))),
                    (0, 200, 255), 2, cv2.LINE_AA, 0, 0.15)


# 低阈值可视化：识别阈值以下、但高于该值的候选用灰色方块标出
LOW_VIS_THR = 0.15
_LOW_CONF_EVERY = 3          # 每 N 帧才做一次低阈值前向（省 GPU，够看即可）
_low_conf_counter = 0


def _draw_low_conf(vis, detector, model_img) -> None:
  """把「低于识别阈值、但高于 LOW_VIS_THR」的候选用不显眼的灰色方块标出。

  识别阈值（detector.thr）以下的候选在 detect 阶段被过滤掉了，正常看不到；
  这里额外做一次低阈值前向，把它们的中心画成小灰框，方便判断阈值是否合适。
  每 _LOW_CONF_EVERY 帧才做一次，避免拖慢预览 / 识别线程。
  """
  global _low_conf_counter
  if not getattr(detector, "lowconf", True):
    return                       # 按需求临时关掉（跟踪/搜索要保帧率）
  _low_conf_counter += 1
  if _low_conf_counter % _LOW_CONF_EVERY != 0:
    return
  try:
    low = detector.inferrer.predict(detector.frame2tensor(model_img),
                                    thr=LOW_VIS_THR,
                                    topk=detector.topk)[0]
  except Exception:
    return
  h, w = vis.shape[:2]
  for pt, score in zip(low[0], low[2].tolist()):
    if float(score) >= float(detector.thr):
      continue                    # 已在彩色框里画过
    cx = float(pt[:, 0].mean()) * (w - 1)
    cy = float(pt[:, 1].mean()) * (h - 1)
    cv2.rectangle(vis, (int(cx) - 10, int(cy) - 10),
                  (int(cx) + 10, int(cy) + 10), (110, 110, 110), 1)


def show_preview(detector, model_img, result, label: str = "") -> None:
  """按 `detector.show` 弹出预览窗口（A / B 共用）。

  A/B 平时只调 `detector.detect()`，不会弹窗（只有 `CameraDetector.run()`
  会）；这里统一把「模型输入正方形 + 检测框」画出来。坐标本来就是模型输入的
  0~1，直接画在该图上即可，不用再换算。

  按 `q` / `ESC` 只关闭预览并继续无窗口运行，不会中断巡检 / 锁定。
  按 `+` / `-`（或 `]` / `[`）可**实时调整识别阈值**：直接改
  `detector.thr`，下一帧检测立即生效（不需要重启 / 重新进入模式）。

  Args:
      detector: `CameraDetector`（用它的 show / window_name / 绘制参数）。
      model_img: `crop_for_model` 得到的模型输入图（BGR 正方形）。
      result: `(pts_norm(K,4,2), digits(K,), scores(K,))`。
      label: 左上角状态文字（yaw / pitch / 搜索状态等）。
  """
  if not detector.show:
    return

  vis = detector.draw(model_img, result)
  # 偏移矢量可视化：每个目标中心 -> 画面中心 的箭头
  _draw_offset_vectors(vis, result)
  # 阈值以下的候选：灰色小方块
  _draw_low_conf(vis, detector, model_img)
  text = f"{label}  thr={detector.thr:.2f}" if label else f"thr={detector.thr:.2f}"
  # 把本帧实际检出的「数字:分数」也写进 HUD：屏幕显示和日志打印用的是同一份
  # result，窗口这一帧是什么、日志里就是什么，可直接对照。
  _pts, _digits, _scores = result
  if _digits is not None and getattr(_digits, "numel", lambda: 0)() > 0:
    seen = ", ".join(f"{int(d)} {float(s):.2f}"
                     for d, s in zip(_digits.tolist(), _scores.tolist()))
    text += f"  [{seen}]"
  cv2.putText(vis, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
              (0, 255, 255), 2, cv2.LINE_AA)
  try:
    global _PREVIEW_ANNOUNCED
    if not _PREVIEW_ANNOUNCED:
      # 显式建窗（imshow 隐式建窗在有 GUI 问题的环境里会静默不显示）
      cv2.namedWindow(detector.window_name, cv2.WINDOW_NORMAL)
      # 按图像实际尺寸开窗，避免初始被压扁
      vh, vw = vis.shape[:2]
      cv2.resizeWindow(detector.window_name, vw, vh)
      cv2.moveWindow(detector.window_name, 60, 60)
      ensure_threshold_trackbar(detector)     # 阈值滑条，拖动即生效
      _PREVIEW_ANNOUNCED = True
      print(f"[预览] 已打开窗口「{detector.window_name}」（q/ESC 或窗口 X 关闭）")
    elif _preview_window_closed(detector.window_name):
      # 用户点了窗口右上角 X：不要再用 imshow 把它重新建出来
      detector.show = False
      print("!! 预览窗口已被关闭，继续无窗口运行")
      return
    cv2.imshow(detector.window_name, vis)
    key = cv2.waitKey(1) & 0xFF
  except cv2.error as exc:           # 无 GUI 的 opencv（headless）会在这里报错
    detector.show = False
    print(f"!! 预览窗口不可用（OpenCV 可能无 GUI 支持）：{exc}")
    return

  if key in (27, ord("q")):
    detector.show = False
    cv2.destroyWindow(detector.window_name)
    print("!! 预览已关闭（q/ESC），继续无窗口运行")
  elif key in (ord('+'), ord('='), ord(']')):
    # 实时调高阈值：下一帧检测就用新值
    detector.thr = round(min(0.95, detector.thr + MANUAL_THR_STEP), 2)
    if getattr(detector, "_thr_trackbar", False):
      cv2.setTrackbarPos("thr", detector.window_name, int(detector.thr * 1000))
    print(f"[预览] 识别阈值 -> {detector.thr:.2f}（实时生效）")
  elif key in (ord('-'), ord('_'), ord('[')):
    # 实时调低阈值
    detector.thr = round(max(0.05, detector.thr - MANUAL_THR_STEP), 2)
    if getattr(detector, "_thr_trackbar", False):
      cv2.setTrackbarPos("thr", detector.window_name, int(detector.thr * 1000))
    print(f"[预览] 识别阈值 -> {detector.thr:.2f}（实时生效）")


# 预览窗口是否已经建过（全局只提示一次）
_PREVIEW_ANNOUNCED = False


def show_now(detector, label: str = "") -> None:
  """立刻取一帧并显示（进入 B 时先出窗口，不让用户等云台移动完）。"""
  if not detector.show:
    return
  ok, frame = detector.cap.read()
  if not ok or frame is None:
    return
  frame = detector.rotate_frame(frame)
  model_img, _ = detector.crop_for_model(frame)
  pts, digits, scores = detector.detect(model_img)
  show_preview(detector, model_img, (pts, digits, scores), label)


def close_preview(detector, note: str = "") -> None:
  """主动关掉预览窗口（回到菜单前调）。

  不关的话没人在主线程里 `waitKey`，窗口会进入 Windows「无响应」状态；
  下次启动模式时 `show_now`/`show_preview` 会重新建窗。
  """
  global _PREVIEW_ANNOUNCED
  if not detector.show:
    return
  try:
    cv2.destroyWindow(detector.window_name)
  except cv2.error:
    pass
  _PREVIEW_ANNOUNCED = False
  # 窗口销毁后滑条也一起没了：清掉“已建滑条”标志，下次建窗才会重新创建。
  # 否则再次进入 B/C 时阈值滑条会消失（用户报告的问题）。
  detector._thr_trackbar = False
  detector._track_trackbars = False
  if note:
    print(note)


def ensure_threshold_trackbar(detector) -> None:
  """在预览窗口上建一个阈值滑条（0.05~0.95），拖动即改 `detector.thr`。"""
  if getattr(detector, "_thr_trackbar", False):
    return
  try:
    cv2.createTrackbar("thr", detector.window_name,
                       int(round(float(detector.thr) * 1000)), 950,
                       lambda v: setattr(detector, "thr", v / 1000.0))
    if hasattr(cv2, "setTrackbarMin"):
      cv2.setTrackbarMin("thr", detector.window_name, 50)   # 下限 0.05
    detector._thr_trackbar = True
  except cv2.error:
    pass


def ensure_track_trackbars(detector) -> None:
  """在预览窗口上建跟踪参数滑条：gain / dead / lat / step（拖动即实时生效）。"""
  if getattr(detector, "_track_trackbars", False):
    return
  win = detector.window_name
  try:
    cv2.createTrackbar("gain", win, int(round(TRACK_GAIN * 100)), 150,
                       lambda v: None)
    cv2.createTrackbar("dead", win, int(round(TRACK_DEADBAND * 1000)), 100,
                       lambda v: None)
    cv2.createTrackbar("lat", win, int(round(TRACK_LATENCY * 100)), 50,
                       lambda v: None)
    cv2.createTrackbar("step", win, int(round(TRACK_MAX_STEP * 10)), 80,
                       lambda v: None)
    if hasattr(cv2, "setTrackbarMin"):
      cv2.setTrackbarMin("gain", win, 5)     # 0.05
      cv2.setTrackbarMin("dead", win, 5)     # 0.005
      cv2.setTrackbarMin("step", win, 2)     # 0.2°
    detector._track_trackbars = True
  except cv2.error:
    pass


def pump_preview(detector, label: str = "", detect: bool = False) -> None:
  """移动过程中由 on_tick 调用：保持窗口响应、不阻塞移动。

  移动中默认**不推理**（detect=False）：detect 一次要几十毫秒，挂在移动轮询
  里会把移动节奏拖成一顿一顿；只读帧 + 显示，停稳后的 stop_and_look 才真正
  检测识别。
  """
  if not detector.show:
    return
  ok, frame = detector.cap.read()
  if not ok or frame is None:
    return
  frame = detector.rotate_frame(frame)
  model_img, _ = detector.crop_for_model(frame)
  if detect:
    pts, digits, scores = detector.detect(model_img)
    show_preview(detector, model_img, (pts, digits, scores), label)
    return
  vis = model_img
  text = label or f"thr={detector.thr:.2f}"
  cv2.putText(vis, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
              (0, 255, 255), 2, cv2.LINE_AA)
  try:
    cv2.imshow(detector.window_name, vis)
    cv2.waitKey(1)
  except cv2.error:
    pass


def _wait_command(detector, prompt: str, tag: str = "[B]") -> str:
  """边刷新预览窗口边读控制台输入（避免窗口「未响应」）。

  Windows 用 `msvcrt` 轮询按键；其它平台退回普通 `input()`。
  返回去掉首尾空白后的输入行。
  """
  try:
    import msvcrt
  except ImportError:
    return input(prompt)

  print(prompt, end="", flush=True)
  buf: list[str] = []
  while True:
    if detector.show:                    # 每轮刷一帧预览 + waitKey，窗口保持响应
      pump_preview(detector, f"{tag} 输入数字，回车确认（空=返回）")
    if msvcrt.kbhit():
      ch = msvcrt.getwch()
      if ch in ("\r", "\n"):
        print()
        return "".join(buf).strip()
      if ch in ("\x08", "\x7f"):         # 退格
        if buf:
          buf.pop()
          print("\b \b", end="", flush=True)
      elif ch == "\x03":                 # Ctrl+C
        raise KeyboardInterrupt
      elif ch.isprintable():
        buf.append(ch)
        print(ch, end="", flush=True)


class MotionKF:
  """卡尔曼滤波：估计检测框中心 cx 随 yaw 的斜率，判断检测是否随云台同步运动。

  A 巡检时 yaw 连续左右扫，场内固定的真数字会随云台转动在画面里按固定斜率
  移动；而「镜头脏点 / 云台结构反射」这类假目标不随 yaw 动（斜率≈0），背景
  随机误检的斜率则乱跳。这里用卡尔曼把斜率估计出来，供调用方做运动门控。

  状态 x = [cx, slope]，slope = d(cx)/d(yaw_deg)（每度 yaw 对应的 cx 变化）。
  过程模型（每帧）：
      cx    = cx + slope * Δyaw + w1
      slope = slope + w2
  观测：z = cx + v
  """

  def __init__(self, cx0: float, yaw0: float, fov_deg: float) -> None:
    self.fov = float(fov_deg)
    self.yaw = float(yaw0)
    # 初始斜率取 0：必须真的观察到「cx 随 yaw 移动」后才会被判为真目标，
    # 从根上拦住「不随云台动」的假目标（斜率≈0）。
    self.x = np.array([float(cx0), 0.0], np.float64)
    self.P = np.diag([1e-2, 1e-1])      # cx 较确定；slope 初始不确定度大
    self.n = 0                          # 已更新的观测数（收敛帧数）
    self.last_t = 0.0                   # 最近一次更新的时刻（s）
    self.last_resid = 0.0               # 最近一次观测残差（归一化 cx）

  def predict(self, yaw: float) -> None:
    dy = float(yaw) - self.yaw
    F = np.array([[1.0, dy], [0.0, 1.0]], np.float64)
    Q = np.diag([1e-4, 1e-6])           # 过程噪声：cx 小、slope 基本不变
    self.x = F @ self.x
    self.P = F @ self.P @ F.T + Q
    self.yaw = float(yaw)

  def update(self, cx: float) -> float:
    H = np.array([[1.0, 0.0]], np.float64)
    z = np.array([float(cx)], np.float64)
    innov = z - H @ self.x             # (1,)
    S = float((H @ self.P @ H.T)[0, 0] + KF_R_MEAS)
    K = (self.P @ H.T) / S             # (2,1)
    self.x = self.x + (K @ innov).ravel()
    self.P = (np.eye(2) - K @ H) @ self.P
    self.last_resid = float(innov[0])
    self.n += 1
    return float(self.x[0])

  @property
  def slope(self) -> float:
    return float(self.x[1])

  @property
  def cx(self) -> float:
    return float(self.x[0])


def scan_digits(gimbal: Gimbal, detector) -> list[int]:
  """A 自主巡检：60 s 内扫描规定区域，返回确认的数字 ID 清单。

  云台动作在**主线程**串行执行（`scan_all` 本身自带停稳等待），摄像头
  采集 + 推理在**后台线程**并行执行；两边互不阻塞，扫描过程中经过的
  每个目标都能被连续多帧看到。

  扫描过程中还会按「当前 pitch」累计每个检测框的中心纵坐标；因为目标大致
  在同一水平线上，结束后拟合出「视中心正好压在这条线」的 pitch。同时按
  「检测帧的采集时刻」插值出 yaw，得到每个 ID 的大概位置一并保存到
  `configs/gimbal_state.json`；第二次（B 指定锁定）可直接过去微调。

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
  # 每条样本：(pitch, 检测中心 x, 检测中心 y, 分数, ID, 采集时刻)
  samples: list[tuple[float, float, float, float, int, float]] = []
  # 当前俯仰角（API 角度）：None = 该轴正在转动，角度不可信，样本丢弃
  pitch_state: dict[str, float | None] = {"pitch": None}
  # 最新一帧（供主线程刷新预览：OpenCV GUI 不能跨线程调用）
  preview_state: dict = {}
  # yaw 扫掠记录：[(t0, t1, yaw0, yaw1), ...]，用于事后给检测帧插值 yaw
  yaw_segments: list[tuple[float, float, float, float]] = []
  yaw_track: dict[str, float | None] = {"settled": 0.0, "from": 0.0,
                                        "t_start": None, "target": None}
  lock = threading.Lock()
  stop = threading.Event()
  t0 = time.time()                    # 60 s 从这里开始算（回零已完成）
  # 主线程 on_tick 缓存的最新 yaw（识别线程用它驱动卡尔曼运动门控）
  yaw_live: dict[str, float | None] = {"yaw": None, "t": 0.0}
  # 每个 ID 一个卡尔曼跟踪器：估计 cx 随 yaw 的斜率，过滤假目标
  kf_trackers: dict[int, MotionKF] = {}

  # 起始角度：scan_all 第一次动的是 yaw，pitch 仍是当前位置
  cur_pitch = gimbal.read_angle('pitch')
  if cur_pitch is not None:
    pitch_state["pitch"] = float(cur_pitch)
  cur_yaw = gimbal.read_angle('yaw')
  if cur_yaw is not None:
    yaw_track["settled"] = yaw_track["from"] = float(cur_yaw)
  initial_yaw = float(yaw_track["settled"])
  saved = load_pitch_center()
  if saved is not None:
    print(f"[A] 上次保存的视中心 pitch：{saved:+.2f}°")

  def _confirmed() -> list[int]:
    """按证据强度（命中帧数 × 最高分）排序的确认 ID，最多 TARGET_COUNT 个。"""
    ids = [d for d in hits
           if hits[d] >= CONFIRM_HITS and best.get(d, 0.0) >= CONFIRM_SCORE]
    ids.sort(key=lambda d: hits[d] * best[d], reverse=True)
    return ids[:TARGET_COUNT]

  def _motion_ok(d: int, cx: float, yaw_now: float, t: float) -> bool:
    """卡尔曼运动门控：该检测是否「随云台同步运动」的真目标。"""
    kf = kf_trackers.get(d)
    if kf is None or t - kf.last_t > KF_RESET_GAP:
      kf_trackers[d] = kf = MotionKF(cx, yaw_now, LOCK_FOV_DEG)
      kf.last_t = t
      return False                     # 首帧只初始化，不计数
    kf.last_t = t
    kf.predict(yaw_now)
    kf.update(cx)
    if kf.n < KF_MIN_FRAMES:
      return False
    if abs(kf.last_resid) > KF_RESID_MAX:
      return False
    slope = abs(kf.slope)
    return KF_SLOPE_MIN <= slope <= KF_SLOPE_MAX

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

      t_frame = time.time()          # 采集时刻，事后用来插值 yaw
      # 预览不能在这里画：OpenCV GUI 必须在主线程（后台线程 imshow 会导致
      # 窗口一闪就关 / 进程直接退出）。只缓存最新帧，由 _pump_preview 显示。
      with lock:
        segs = list(yaw_segments)
        pitch_live = pitch_state["pitch"]
        preview_state.update(
            model_img=model_img,
            result=(pts, digits, scores),
            label=(f"[A] yaw={_interp_yaw(t_frame, segs, initial_yaw):+.0f}° "
                   f"pitch={(pitch_live or 0.0):+.0f}°"))

      new_ids: list[tuple[int, int, float]] = []
      enough = False
      # 检测框中心在模型输入里的归一化坐标（0.5 = 画面中心；裁切是居中的，
      # 所以与整帧画面的中心一致）。cx 给运动门控用，cy 给 pitch 拟合用。
      centers_x = pts[:, :, 0].mean(dim=1).tolist()
      centers_y = pts[:, :, 1].mean(dim=1).tolist()
      with lock:
        # 到点后不再累积：清单按 60 s 截止时间冻结
        if time.time() - t0 >= SCAN_TIME_LIMIT:
          stop.set()
          break
        pitch_now = pitch_state["pitch"]
        # 当前 yaw：移动中优先用主线程 on_tick 缓存的实时值；
        # 停稳后（on_tick 不再回调）退回扫掠段线性插值
        if yaw_live["yaw"] is not None and t_frame - yaw_live["t"] < 0.3:
          yaw_now = float(yaw_live["yaw"])
        else:
          yaw_now = _interp_yaw(t_frame, list(yaw_segments), initial_yaw)
        for d, s, cx, cy in zip(digits.tolist(), scores.tolist(),
                                centers_x, centers_y):
          d, s = int(d), float(s)
          if s < HIT_SCORE:
            continue
          # 卡尔曼运动门控：只有「随云台同步运动」的检测才计为命中
          if not _motion_ok(d, float(cx), yaw_now, t_frame):
            continue
          hits[d] += 1
          best[d] = max(best.get(d, 0.0), s)
          if pitch_now is not None:
            samples.append((float(pitch_now), float(cx), float(cy),
                            s, d, t_frame))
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
    """scan_all 每步的回调：跟踪当前 pitch，并记录 yaw 扫掠区间供事后插值。"""
    now = time.time()
    with lock:
      if axis == "pitch":
        # pitch 转动期间样本的角度不可信（None 表示丢弃）
        pitch_state["pitch"] = float(angle) if done else None
      elif not done:                    # yaw 开始动：记下起点与起转时间
        yaw_track["from"] = yaw_track["settled"]
        yaw_track["t_start"] = now
        yaw_track["target"] = float(angle)
      else:                             # 停稳：记下整段，供事后线性插值
        t_start, target = yaw_track["t_start"], yaw_track["target"]
        if t_start is not None and target is not None:
          yaw_segments.append((t_start, now, float(yaw_track["from"]), target))
        yaw_track["settled"] = float(angle)
        yaw_track["t_start"] = yaw_track["target"] = None
    if done:
      _pump_preview()                   # 停稳时也刷一帧（主线程）

  def _pump_preview() -> None:
    """在主线程里刷新 A 巡检预览（OpenCV GUI 不能跨线程调用）。"""
    if not detector.show:
      return
    with lock:
      latest = dict(preview_state)
    if not latest:
      return
    show_preview(detector, latest["model_img"], latest["result"],
                 latest["label"])

  def _on_tick() -> None:
    """主线程移动轮询回调：刷预览 + 把实时 yaw 缓存给识别线程（卡尔曼用）。"""
    _pump_preview()
    y = gimbal.read_angle('yaw')
    if y is not None:
      with lock:
        yaw_live["yaw"] = float(y)
        yaw_live["t"] = time.time()

  def _yaw_at(t: float) -> float:
    """估计某一帧采集时刻的 yaw（按扫掠段线性插值）。"""
    with lock:
      return _interp_yaw(t, list(yaw_segments), initial_yaw)

  def _best_poses(batch: list[tuple[float, float, float, float, int, float]],
                  ) -> dict[int, tuple[float, float]]:
    """用「偏移矢量反推」估计每个 ID 的目标中心云台角度。

    每帧：把检测框相对画面中心的偏移 (cx-0.5, cy-0.5) 换算成角度，加到当时的
    云台角度上，得到「目标正好在画面中心时云台应指向的角度」：
        yaw_center   = yaw_t + (cx - 0.5) * FOV * LOCK_YAW_SIGN
        pitch_center = pitch - (cy - 0.5) * FOV * LOCK_PITCH_SIGN

    取分数最高的 POSE_TOP_K 帧按分数加权平均，再夹回云台可达量程。
    """
    by_id: dict[int, list[tuple[float, float, float, float, float]]] = {}
    for pitch, cx, cy, score, digit, t in batch:
      by_id.setdefault(digit, []).append((score, pitch, cx, cy, t))

    out: dict[int, tuple[float, float]] = {}
    for d, rows in by_id.items():
      rows.sort(key=lambda r: r[0], reverse=True)   # 分数高的在前
      rows = rows[:POSE_TOP_K]
      ys, ps, ws = [], [], []
      for score, pitch, cx, cy, t in rows:
        yaw_t = _yaw_at(t)
        ys.append(yaw_t + (cx - 0.5) * LOCK_FOV_DEG * LOCK_YAW_SIGN)
        ps.append(pitch - (cy - 0.5) * LOCK_FOV_DEG * LOCK_PITCH_SIGN)
        ws.append(score)
      wsum = sum(ws) or 1.0
      yaw_c = sum(e * w for e, w in zip(ys, ws)) / wsum
      pitch_c = sum(e * w for e, w in zip(ps, ws)) / wsum
      # 记录的位置必须是云台能去的地方
      yaw_c = _clamp_range(yaw_c, hcfg.YAW_RANGE)
      pitch_c = _clamp_range(pitch_c, hcfg.PITCH_RANGE)
      out[d] = (round(yaw_c, 1), round(pitch_c, 1))
    return out

  thread = threading.Thread(target=_worker, name="scan-infer", daemon=True)
  thread.start()
  try:
    # 2) 矩形扫描：下排横扫 → 抬升 → 上排横扫，返回起点
    # on_tick 在主线程的移动轮询里回调，用来刷新预览窗口
    gimbal.scan_all({
        "yaw_range": hcfg.YAW_RANGE,
        "pitch_range": hcfg.PITCH_RANGE,
        "mode": SCAN_MODE,
        "gap": SCAN_GAP,
        "timeout": SCAN_TIMEOUT,
    }, on_step=_on_step, on_tick=_on_tick)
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

  # 3) 记录每个确认 ID 的大概位置（第二次 B 可直接过去微调，省掉全范围搜索）
  poses = {d: pose for d, pose in _best_poses(snap).items() if d in result}
  if poses:
    pose_path = save_id_poses(poses)
    shown = "，".join(f"{d}@(yaw {yaw:+.0f}°, pitch {pitch:+.0f}°)"
                      for d, (yaw, pitch) in sorted(poses.items()))
    print(f"[A] 已记录 ID 的大概位置：{shown}")
    print(f"[A] 已保存 -> {pose_path}")

  # 4) 目标大致在同一水平线上：拟合 pitch -> 画面中心 y，取 y=0.5 的 pitch
  flat = [(pitch, cy, score) for pitch, _cx, cy, score, _d, _t in snap]
  pitch_center, detail = estimate_pitch_center(
      flat, min_hits=PITCH_MIN_LAYER_HITS)
  if pitch_center is None:
    print(f"!! 检测样本不足以估算视中心 pitch（分层 {detail}），本次不保存")
  else:
    # 拟合可能外推到量程外：略超 -> 夹到边界；远超 -> 不可信，不保存
    fitted = _fit_limited(float(pitch_center), hcfg.PITCH_RANGE,
                          "视中心 pitch")
    if fitted is None:
      print("!! 拟合出的视中心 pitch 不可信（远超量程），本次不保存；"
            "B 将直接使用记录位置")
    else:
      path = save_pitch_center(fitted, samples=len(snap),
                               layers=detail, source="scan")
      print(f"[A] 视中心压在目标水平线上的 pitch：{fitted:+.2f}°"
            f"（样本 {len(snap)} 帧，分层 {detail}）")
      print(f"[A] 已保存 -> {path}")
  if cost > SCAN_TIME_LIMIT:
    print(f"!! 云台动作超过限时 {SCAN_TIME_LIMIT:.0f}s，清单已按截止时间冻结"
          f"（可调大 SCAN_RPM 或检查机械限位）")
  elif not result:
    print("!! 没有识别到任何数字：检查摄像头画面、目标是否在场、识别阈值")
  close_preview(detector, "[A] 巡检结束，预览已关闭（回菜单后可重开）")
  return result


# ---------------------------------------------------------------- B 指定锁定
def _clip(value: float, limit: float) -> float:
  """把修正量夹到 `[-limit, limit]`（限幅的比例控制，避免大偏差冲过头）。"""
  return max(-limit, min(limit, value))


def _clamp_range(value: float, limits: tuple[float, float]) -> float:
  """把角度夹到 `limits` 区间内（闭环的绝对目标不能跑出软件量程）。"""
  low, high = sorted(limits)
  return max(low, min(high, value))


def _fit_limited(value: float, limits: tuple[float, float],
                 what: str) -> float | None:
  """按软限位处理目标角：容忍带内夹到边界，超出容忍返回 None（忽略）。

  与 `Gimbal._move` 的策略一致：
    - 略超量程（≤ `hcfg.LIMIT_TOL`）：朝该方向调整到量程边界，绝不越界；
    - 远超量程：这个「目标」不可能是场内的有效对象（误检 / 错误记录），
      打印说明后返回 None，由调用方忽略它。
  """
  low, high = sorted(limits)
  if low <= value <= high:
    return value
  tol = float(hcfg.LIMIT_TOL)
  if low - tol <= value <= high + tol:
    clamped = max(low, min(high, value))
    print(f"[限位] {what} {value:+.1f}° 略超量程 "
          f"[{low:+.1f}°, {high:+.1f}°]，按边界 {clamped:+.1f}° 执行")
    return clamped
  print(f"!! {what} {value:+.1f}° 远超量程 [{low:+.1f}°, {high:+.1f}°]"
        f"（容忍 ±{tol:.1f}°），忽略：并非有效目标对象")
  return None


def _yaw_clamp(value: float) -> float:
  """闭环用的 yaw 夹紧（两端各留 `LOCK_RANGE_MARGIN`，避开 0°/360° 边界）。"""
  low, high = sorted(hcfg.YAW_RANGE)
  return max(low + LOCK_RANGE_MARGIN, min(high - LOCK_RANGE_MARGIN, value))


def _pitch_layers() -> list[float]:
  """搜索用的俯仰层：先零位层（竖直视场一般已覆盖高低两层目标），再高低层。

  如果俯仰软限位本身很窄（宽度 < 10°），分层没意义（上下只有几度，
  视场早就盖住了），直接只在当前/零位层扫，避免云台上下乱跳浪费时间。
  """
  lo, hi = sorted(hcfg.PITCH_RANGE)
  if hi - lo < 10.0:
    return [0.0]
  layers = [0.0]
  for pitch in hcfg.PITCH_RANGE:
    if all(abs(pitch - q) > 1e-6 for q in layers):
      layers.append(float(pitch))
  return layers


def grab_target(detector, target_id: int,
                min_score: float = LOCK_MIN_SCORE,
                label: str = "",
                strict: bool = False,
                ) -> tuple[float, float, float] | None:
  """取一帧并检测，返回指定 ID 最高分检出的 `(cx, cy, score)`。

  目标 ID 偶尔被识别成别的数字时（比如 9 被认成 8/4/6），如果画面里只有
  一个候选，就用那个候选的位置兜底，不因一个标签错误就误判“丢失”。

  Args:
      detector: `src.serving.camera.CameraDetector`。
      target_id: 指定的数字 ID。
      min_score: 低于该分数的检出直接丢弃（避免把噪声当目标）。
      label: 预览窗口左上角的状态文字（空 = 默认，`detector.show` 为 False
          时不会弹窗）。

  Returns:
      `(cx, cy, score)`，坐标是模型输入方形画面的 0~1 归一化中心；
      没有检出（或取帧失败）时返回 None。
  """
  global _FALLBACK_NOTE_T
  ok, frame = detector.cap.read()
  if not ok or frame is None:
    return None
  frame = detector.rotate_frame(frame)
  model_img, _ = detector.crop_for_model(frame)
  pts, digits, scores = detector.detect(model_img)
  show_preview(detector, model_img, (pts, digits, scores), label)

  best: tuple[float, float, float] | None = None
  fallback: tuple[float, float, float] | None = None   # 分数最高但 ID 不匹配
  for pt, digit, score in zip(pts, digits.tolist(), scores.tolist()):
    s = float(score)
    if s < min_score:
      continue
    cx = float(pt[:, 0].mean())     # 四个角点中心 -> 目标中心
    cy = float(pt[:, 1].mean())
    if int(digit) == target_id:
      if best is None or s > best[2]:
        best = (cx, cy, s)
    elif fallback is None or s > fallback[2]:
      fallback = (cx, cy, s)

  if best is None and fallback is not None and not strict:
    # ID 都不匹配时按最高分框兜底：B 已到记录位置，画面里的框就是目标，
    # 不因一个数字标签错误（如 6 被认成 5）或同时出现多个噪声框而误判“丢失”。
    # strict=True（D 遮挡重捕获）时**不兜底**，绝不能锁定别的数字代替。
    now = time.time()
    if now - _FALLBACK_NOTE_T > 2.0:
      _FALLBACK_NOTE_T = now
      # 屏幕上的框和这行日志是「同一帧、同一个结果」：seen 就是本帧窗口
      # 框上写的标签。
      seen = [(int(d), round(float(s), 2))
              for d, s in zip(digits.tolist(), scores.tolist())]
      print(f"[B] ID={target_id}：本帧窗口框上的标签={seen}（没有 {target_id}），"
            f"位置仍按最高分框锁定，不影响对准")
    return fallback
  return best


_FALLBACK_NOTE_T = 0.0


def _pick_target(pts, digits, scores, target_id: int,
                 min_score: float = LOCK_MIN_SCORE
                 ) -> tuple[float, float, float] | None:
  """从检测结果里挑目标：**严格匹配 target_id**。

  C 平台锁定必须只跟指定的数字：摆一个别的数字（比如指定 9、摆 6）时，
  找不到 9 就返回 None（按漏检处理，卡尔曼预测顶上、连续漏检后停跟），
  绝不把别的数字当目标跟着走。
  """
  best: tuple[float, float, float] | None = None
  for pt, digit, score in zip(pts, digits.tolist(), scores.tolist()):
    s = float(score)
    if s < min_score:
      continue
    if int(digit) == target_id:
      cx = float(pt[:, 0].mean())
      cy = float(pt[:, 1].mean())
      if best is None or s > best[2]:
        best = (cx, cy, s)
  return best


def _draw_track_box(vis, cx: float, cy: float,
                    color: tuple = (0, 255, 255), predicted: bool = False) -> None:
  """画跟踪目标框：检测到 = 黄色实线框；预测（漏检）= 黄色十字。"""
  h, w = vis.shape[:2]
  x = int(round(cx * (w - 1)))
  y = int(round(cy * (h - 1)))
  if predicted:
    cv2.drawMarker(vis, (x, y), color, cv2.MARKER_CROSS, 20, 1)
  else:
    cv2.rectangle(vis, (x - 12, y - 12), (x + 12, y + 12), color, 2)


def stop_and_look(detector, target_id: int, label: str = "",
                  frames: int = LOCK_LOOK_FRAMES,
                  settle: float = LOCK_LOOK_SETTLE,
                  strict: bool = False,
                  ) -> tuple[float, float, float] | None:
  """停稳后连续看几帧再判断（比单帧可靠，避开运动余震 / 偶然漏检）。

  B 的节奏：云台转过去 → **停下** → 等 `settle` → 连看 `frames` 帧 →
  取分数最高的那个做矫正依据；边走边看会和运动模糊混在一起，不可靠。

  Args:
      detector: 已打开的 `CameraDetector`。
      target_id: 指定的数字 ID。
      label: 预览窗口左上角状态文字。
      frames: 停稳后看几帧。
      settle: 到位后先等多久再开始看（秒）。

  Returns:
      `(cx, cy, score)`（最高分那一帧）；没看到返回 None。
  """
  if settle > 0:
    time.sleep(settle)
  # 相机可能还压着运动中的旧帧：先丢几帧，否则会把旧误差当新误差
  grab = getattr(detector.cap, "grab", None)
  if grab is not None:
    for _ in range(max(0, LOCK_LOOK_DRAIN)):
      try:
        grab()
      except cv2.error:
        break
  best: tuple[float, float, float] | None = None
  for _ in range(max(1, int(frames))):
    det = grab_target(detector, target_id, label=label, strict=strict)
    if det is not None and (best is None or det[2] > best[2]):
      best = det
  return best


def _center_error(cx: float, cy: float,
                  sign_yaw: float = LOCK_YAW_SIGN,
                  sign_pitch: float = LOCK_PITCH_SIGN) -> tuple[float, float]:
  """目标中心相对画面中心的偏差 -> 云台需要转动的角度 `(dyaw, dpitch)`（度）。

  `sign_yaw` / `sign_pitch` 是方向符号：闭环发现「越修正越偏」会自动翻。
  """
  # y 轴向下为正，所以俯仰方向要取反：目标偏下（cy>0.5）时云台要往下压
  return ((cx - 0.5) * LOCK_FOV_DEG * sign_yaw,
          -(cy - 0.5) * LOCK_FOV_DEG * sign_pitch)


def _is_centered(cx: float, cy: float) -> bool:
  """目标中心是否落在画面中心的容差框内（有效居中）。"""
  return (abs(cx - 0.5) <= LOCK_CENTER_TOL
          and abs(cy - 0.5) <= LOCK_CENTER_TOL)


def search_target(gimbal: Gimbal, detector,
                  target_id: int,
                  deadline: float,
                  strict: bool = False,
                  tag: str = "[D]",
                  ) -> tuple[float, float] | None:
  """像 C 一样**边转边扫**地找目标（不停下来抽帧）。

  每帧检测一次：没看到就基于**实测角**再往前转 `SEARCH_SWEEP_STEP` 度，
  用 `wait=False` 连发绝对目标，云台连续平滑地扫、画面不中断；
  转到 yaw 量程端点自动换向，来回各一趟算这一层扫完，然后换下一 pitch 层
  （层间才停稳一次，不是逐点停-看-停-看）。

  只依赖现场画面，不使用任何预存位置。

  Args:
      gimbal: 已打开的云台。
      detector: 已打开的 `CameraDetector`。
      target_id: 指定的数字 ID。
      deadline: `time.time()` 时间戳；超过它立即放弃。
      strict: True 时只认 `target_id` 本身，绝不拿别的数字兜底。
      tag: 预览窗口标签前缀。

  Returns:
      看到目标时的 `(yaw, pitch)`（实测角，度）；`deadline` 前没找到返回 None。
  """
  lo, hi = sorted(hcfg.YAW_RANGE)
  lo, hi = lo + LOCK_RANGE_MARGIN, hi - LOCK_RANGE_MARGIN
  if hi <= lo:
    lo, hi = sorted(hcfg.YAW_RANGE)

  cur_yaw, cur_pitch = _pose_now(gimbal)
  # 固定从零位层开始扫（不要按「离当前最近」排序）：上次若停在上层，
  # 按最近优先会又从上层开始，一旦目标在上方就在天花板处命中，
  # 留给居中闭环的抬头空间几乎为零。零位层视场已覆盖 ±27°，先扫它最省事。
  for pitch in _pitch_layers():
    if time.time() >= deadline:
      return None
    pitch = _clamp_range(pitch, hcfg.PITCH_RANGE)
    if abs(pitch - cur_pitch) > 1e-3:
      try:                          # 换层：只有这里要等一次到位
        gimbal.adjust_posi(cur_yaw, pitch, tol=LOCK_TRAVEL_TOL)
      except Exception as exc:      # noqa: BLE001
        gimbal.emergency_stop()
        print(f"!! {tag} 换层移动异常，已急停：{exc}")
        return None
      cur_pitch = pitch

    yaw = float(cur_yaw)
    direction = 1.0
    ends = 0                        # 撞到端点的次数（2 = 来回一趟扫完）
    while time.time() < deadline:
      r = _detect_once(detector,
                       f"{tag} 扫描 {target_id} yaw={yaw:+.0f}° "
                       f"pitch={pitch:+.0f}°")
      if r is not None:
        det = _pick_target(r[0], r[1], r[2], target_id)
        if det is None and not strict:
          # 非严格模式：按画面里最高分框兜底
          best = None
          for pt, _d, s in zip(r[0], r[1].tolist(), r[2].tolist()):
            s = float(s)
            if s < LOCK_MIN_SCORE:
              continue
            if best is None or s > best[2]:
              best = (float(pt[:, 0].mean()), float(pt[:, 1].mean()), s)
          det = best
        if det is not None:
          y_m = gimbal.read_angle('yaw')
          return (float(y_m) if y_m is not None else yaw, pitch)

      # 没看到：基于实测角继续朝当前方向推进，边转边找
      y_m = gimbal.read_angle('yaw')
      yaw = (float(y_m) if y_m is not None else yaw) \
          + direction * SEARCH_SWEEP_STEP
      if direction > 0 and yaw >= hi:
        yaw, direction, ends = hi, -1.0, ends + 1
      elif direction < 0 and yaw <= lo:
        yaw, direction, ends = lo, 1.0, ends + 1
      if ends >= 2:
        break                       # 这一层来回扫完，换层
      try:
        gimbal.goto(yaw=yaw, pitch=pitch, wait=False)
      except Exception as exc:      # noqa: BLE001
        gimbal.emergency_stop()
        print(f"!! {tag} 扫描运动异常，已急停：{exc}")
        return None
    cur_yaw = _yaw_clamp(yaw)
  return None


def _safe_adjust(gimbal: Gimbal, yaw=None, pitch=None) -> bool:
  """带急停保护的移动：成功返回 True；串口/限位异常时急停并返回 False。

  两轴都有目标时用 `goto_both`（新固件双轴独立伺服，同时动）；单轴用 `goto`。
  """
  try:
    if yaw is not None and pitch is not None:
      gimbal.goto_both(yaw=yaw, pitch=pitch)
    else:
      gimbal.goto(yaw=yaw, pitch=pitch)
    return True
  except Exception as exc:
    gimbal.emergency_stop()
    print(f"!! 云台运动异常，已急停：{exc}")
    return False


class CenterKF:
  """B 居中的卡尔曼滤波：状态/观测都是 (cx, cy)，恒位置模型。

  用于平滑检测框中心的抖动；偶发漏检时用预测位置顶上，
  只有连续漏检 LOCK_MISS_MAX 帧才判定目标真正丢失。
  """

  def __init__(self, cx0: float, cy0: float) -> None:
    self.x = np.array([cx0, cy0], np.float64)
    self.P = np.eye(2) * 1e-3
    self.miss = 0

  def predict(self) -> None:
    # 恒位置 + 小过程噪声（B 是“停稳后再看”，目标在画面里基本不动）
    self.P = self.P + np.eye(2) * 1e-4

  def update(self, cx: float, cy: float) -> tuple[float, float]:
    H = np.eye(2)
    R = np.eye(2) * 1e-3
    z = np.array([cx, cy], np.float64)
    S = self.P + R
    K = self.P @ np.linalg.inv(S)
    self.x = self.x + K @ (z - self.x)
    self.P = (np.eye(2) - K) @ self.P
    self.miss = 0
    return float(self.x[0]), float(self.x[1])


class TrackKF:
  """C 平台锁定的卡尔曼：状态 [cx, cy, vx, vy]，匀速模型。

  同时估计目标在画面里的位置与速度；用速度做「延迟补偿」（瞄准目标下一时刻
  应在的位置，而不是上一帧的位置），避免追着走、走过头。
  漏检时用预测位置顶上，连续漏检 TRACK_MISS_MAX 帧才判丢失。
  """

  def __init__(self, cx0: float, cy0: float, dt: float) -> None:
    self.x = np.array([cx0, cy0, 0.0, 0.0], np.float64)
    self.P = np.eye(4) * 1e-2
    self.dt = max(float(dt), 1e-3)

  def predict(self, dt: float | None = None) -> None:
    if dt is None:
      dt = self.dt
    F = np.array([[1.0, 0.0, dt, 0.0],
                  [0.0, 1.0, 0.0, dt],
                  [0.0, 0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]], np.float64)
    # 速度分量给稍大的过程噪声：目标急停/变向时速度能较快收敛，
    # 但不要过大，否则静止时速度噪声会让延迟补偿把云台推得来回晃。
    Q = np.diag([1e-5, 1e-5, 3e-4, 3e-4])
    self.x = F @ self.x
    self.P = F @ self.P @ F.T + Q
    self.dt = max(float(dt), 1e-3)

  def update(self, cx: float, cy: float) -> None:
    H = np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0, 0.0]], np.float64)
    R = np.eye(2) * 1e-3
    z = np.array([cx, cy], np.float64)
    S = H @ self.P @ H.T + R
    K = self.P @ H.T @ np.linalg.inv(S)
    self.x = self.x + K @ (z - H @ self.x)
    self.P = (np.eye(4) - K @ H) @ self.P

  def compensated(self, latency: float) -> tuple[float, float]:
    """延迟补偿后的位置：p + v * latency（**补偿量限幅**）。

    速度很小时不做补偿：静止目标的检测噪声会让速度估计抖动，
    补偿反而放大误差、导致云台来回晃。
    目标突然停下时，卡尔曼速度要几帧才归零；这里把补偿量封顶
    `TRACK_COMP_MAX`，云台不会朝原方向多转一大截、把目标甩出画面。
    """
    vx = float(self.x[2]) if abs(self.x[2]) > 0.05 else 0.0
    vy = float(self.x[3]) if abs(self.x[3]) > 0.06 else 0.0
    dvx = max(-TRACK_COMP_MAX, min(TRACK_COMP_MAX, vx * latency))
    dvy = max(-TRACK_COMP_MAX, min(TRACK_COMP_MAX, vy * latency))
    return (float(self.x[0]) + dvx,
            float(self.x[1]) + dvy)


class _TrackLoop:
  """C / D 共用的帧级跟踪环路（检测 → 卡尔曼 + 低通 → 实测角小步进）。

  D（遮挡重捕获）的搜索 / 锁定 / 重捕获直接复用 C（平台锁定）的这一套
  控制环路，保证两者的居中和丢失处理行为完全一致：

  - 每帧检测一次，卡尔曼估计位置/速度，低通平滑（只平滑、不预测）；
  - 以云台**实测角**为基准做比例定位，小步 `goto(wait=False)` 连续跟随；
  - 目标静止（最近几帧 cx 不变）时冻结，不再下发；
  - 丢失时：边界消失直接双向扫描找回，画面内消失先原地等，
    搜索超时后回零等待（`home_on_timeout=True`）或继续搜索。

  调用方每个循环迭代调一次 `step()`，并自行决定何时退出。
  """

  def __init__(self, yaw: float, pitch: float) -> None:
    self.yaw = float(yaw)             # 最近一次下发的指令角
    self.pitch = float(pitch)
    self.kf: TrackKF | None = None
    self.sx = self.sy = 0.5           # 低通平滑后的目标中心
    self.miss = 0                     # 连续漏检帧数
    self.cx_hist: list[float] = []    # 最近几帧观测 cx（目标静止检测）
    # 丢失处理状态：None / 'search'（双向扫描）/ 'wait'（先原地等）/ 'home'
    self.lost_mode: str | None = None
    self.lost_since = 0.0
    self.lost_cx = self.lost_cy = 0.5
    self.scan_dir = 1.0               # 搜索找回时的扫描方向（+1 / -1）
    self.last_t = time.time()
    self.found = False                # 本帧是否看到目标
    self.moving = True                # 目标是否在画面里移动
    self.ex = self.ey = 0.0           # 本帧用于控制的位置误差
    self.step_yaw = self.step_pitch = 0.0   # 本帧实际下发的修正量（度）
    self.dead = False                 # 运动异常已急停，调用方应退出

  def step(self, gimbal: Gimbal, detector, target_id: int, *,
           gain: float, deadband: float, max_step: float,
           tag: str = "[C]",
           home_on_timeout: bool = True,
           wait_time: float = LOST_WAIT_TIME,
           freeze_static: bool = True,
           center_tol: float = LOCK_CENTER_TOL,
           min_step: float = 0.0,
           ) -> tuple | None:
    """跑一帧：取帧 → 检测 → 滤波 → 小步进下发。

    Args:
        gain / deadband / max_step: 跟踪参数（C 可用滑条实时调）。
        freeze_static: 目标静止（画面里不移动）时是否冻结不下发。
            C 用 True（防旧积分器式的“结尾猛冲”）；D 用 False——D 需要
            主动收敛到中心，静止但偏离目标仍要微调。
        center_tol: 「居中」判定容差（归一化）。D 传入含死区的宽容差。
        min_step: 最小修正步长（度，0 = 不启用）。误差超容差时保证电机
            能越过启动死区，避免「差一点点但电机不动」的死锁。

    Returns:
        `(vis, centered)`：`vis` 是画好的预览图（调用方负责 imshow），
        `centered` 表示平滑后的目标中心是否落在居中容差内；
        取帧失败返回 None。
    """
    ok, frame = detector.cap.read()
    if not ok or frame is None:
      return None

    frame = detector.rotate_frame(frame)
    model_img, _ = detector.crop_for_model(frame)
    pts, digits, scores = detector.detect(model_img)

    vis = detector.draw(model_img, (pts, digits, scores))
    _draw_offset_vectors(vis, (pts, digits, scores))
    # 注意：跟踪**不做** _draw_low_conf 的额外低阈值推理——那次前向
    # 要几十 ms，会明显拉高控制延迟（帧率低→延迟大→临界增益很低，
    # 增益高了就震、低了就不跟手）。跟踪只要主推理就够。

    now = time.time()
    dt = min(max(now - self.last_t, 0.0), 0.2)
    self.last_t = now

    det = _pick_target(pts, digits, scores, target_id)
    self.found = det is not None
    if det is not None:
      cx, cy, _score = det
      self.miss = 0
      if self.lost_mode is not None:
        print(f"{tag} 重新找到目标，恢复跟踪")
        self.lost_mode = None
        self.cx_hist.clear()
      if self.kf is None:
        self.kf = TrackKF(cx, cy, dt)
        self.sx, self.sy = cx, cy
      else:
        self.kf.predict(dt)
        self.kf.update(cx, cy)
        # 低通平滑：**只平滑、不预测**。目标停下时低通值只会停在原地，
        # 不会像匀速模型那样继续往前飞——从结构上杜绝“结尾猛冲”。
        self.sx = TRACK_LPF * self.sx + (1.0 - TRACK_LPF) * cx
        self.sy = TRACK_LPF * self.sy + (1.0 - TRACK_LPF) * cy
      _draw_track_box(vis, cx, cy)
      self.cx_hist.append(float(cx))
      if len(self.cx_hist) > 4:
        self.cx_hist.pop(0)
    else:
      self.miss += 1
      if self.kf is not None:
        self.kf.predict(dt)
      if self.miss <= TRACK_MISS_MAX:
        # 短时漏检：按漏检容忍，预测位置顶上，不急着处置
        if self.kf is not None:
          _draw_track_box(vis, self.sx, self.sy, predicted=True)
      else:
        self._on_lost(gimbal, detector, now, tag=tag,
                      home_on_timeout=home_on_timeout,
                      wait_time=wait_time)

    # 宽容差不能小于死区，否则「不修正又判不中」会死锁
    center_tol = max(float(center_tol), float(deadband))
    centered = (self.found
                and abs(self.sx - 0.5) <= center_tol
                and abs(self.sy - 0.5) <= center_tol)

    # 目标静止检测：看最近 4 帧观测 cx 是否**单调**变化。
    # 单调 = 在移动（哪怕很慢）；没有方向 = 噪声 = 已经停下。
    # 停在原地时必须冻结 goto，否则“指令角”会继续向前累加，云台就
    # 朝那个虚高的指令角冲出去（「末尾加速冲出去」）。
    self.moving = True
    if len(self.cx_hist) >= 4:
      diffs = [self.cx_hist[i + 1] - self.cx_hist[i]
               for i in range(len(self.cx_hist) - 1)]
      same_dir = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
      span = abs(self.cx_hist[-1] - self.cx_hist[0])
      self.moving = bool(same_dir and span > 0.01)

    self.ex = self.ey = 0.0
    self.step_yaw = self.step_pitch = 0.0
    if self.kf is not None and self.miss <= TRACK_MISS_MAX:
      # 用低通平滑后的位置算误差（无预瞄、无预测超前）
      self.ex = self.sx - 0.5
      self.ey = self.sy - 0.5
      if not self.moving and freeze_static:
        self.ex = self.ey = 0.0        # 目标停了：冻结，不再下发
      elif abs(self.ex) > deadband or abs(self.ey) > deadband:
        dyaw = self.ex * TRACK_FOV_DEG * TRACK_YAW_SIGN
        dpitch = -self.ey * TRACK_FOV_DEG * TRACK_PITCH_SIGN
        # 关键：以云台**实测**角度为基准做比例定位，而不是自己累加的虚拟角。
        # 之前 `yaw += step` 等价于积分器，在「相机+推理+电机」的固定延迟下
        # 形成负阻尼——越矫正越过头、震荡越来越大。比例定位不累积，
        # 从根上消除发散，也不会在目标停下后继续累加把镜头带走。
        cur_yaw = gimbal.read_angle('yaw')
        cur_pitch = gimbal.read_angle('pitch')
        base_yaw = float(cur_yaw) if cur_yaw is not None else float(self.yaw)
        base_pitch = (float(cur_pitch) if cur_pitch is not None
                      else float(self.pitch))
        self.step_yaw = _clip(dyaw * gain, max_step)
        self.step_pitch = _clip(dpitch * gain, max_step * 0.5)
        # 最小步长：误差确实超容差时，保证电机能越过启动死区（否则不动）
        if min_step > 0:
          if abs(self.ex) > center_tol and abs(self.step_yaw) < min_step:
            self.step_yaw = min_step if dyaw > 0 else -min_step
          if abs(self.ey) > center_tol and abs(self.step_pitch) < min_step:
            self.step_pitch = min_step if dpitch > 0 else -min_step
        new_yaw = _yaw_clamp(base_yaw + self.step_yaw)
        new_pitch = _clamp_range(base_pitch + self.step_pitch,
                                 hcfg.PITCH_RANGE)
        self.yaw, self.pitch = new_yaw, new_pitch
        try:
          gimbal.goto(yaw=new_yaw, pitch=new_pitch, wait=False)
        except Exception as exc:        # noqa: BLE001
          gimbal.emergency_stop()
          print(f"!! {tag} 跟踪运动异常，已急停：{exc}")
          self.dead = True

    return vis, centered

  def _on_lost(self, gimbal: Gimbal, detector, now: float, *,
               tag: str, home_on_timeout: bool, wait_time: float) -> None:
    """长期丢失处理：边界消失→朝消失方向追；画面内→先等；超时→回零/继续搜。"""
    if self.lost_mode is None:
      self.lost_cx, self.lost_cy = self.sx, self.sy
      self.lost_since = now
      edge = (self.lost_cx < LOST_EDGE_THR
              or self.lost_cx > 1.0 - LOST_EDGE_THR
              or self.lost_cy < LOST_EDGE_THR
              or self.lost_cy > 1.0 - LOST_EDGE_THR)
      if edge:
        self.lost_mode = 'search'
        # 先朝目标消失的方向扫（大概率就在那边）
        self.scan_dir = (1.0 if (self.lost_cx - 0.5) * TRACK_YAW_SIGN > 0
                         else -1.0)
        print(f"{tag} 目标从边界消失（x={self.lost_cx:.2f} "
              f"y={self.lost_cy:.2f}），开始搜索找回"
              f"（最多 {LOST_SEARCH_TIME:.0f}s）…")
      else:
        self.lost_mode = 'wait'
        print(f"{tag} 目标在画面内消失（x={self.lost_cx:.2f} "
              f"y={self.lost_cy:.2f}），原地等 {wait_time:.0f}s"
              f"（等不到就全范围搜索）…")

    if self.lost_mode == 'wait':
      if now - self.lost_since >= wait_time:
        print(f"{tag} 等待超时，开始全范围搜索找回…")
        self.lost_mode = 'search'
        self.lost_since = now
        self.scan_dir = 1.0
    elif self.lost_mode == 'search':
      if now - self.lost_since < LOST_SEARCH_TIME:
        # 双向扫描（到 yaw 端点自动换向），边转边找；每帧以实测角为基准
        cur = gimbal.read_angle('yaw')
        base = float(cur) if cur is not None else float(self.yaw)
        ny = base + self.scan_dir * LOST_SEARCH_STEP
        lo, hi = sorted(hcfg.YAW_RANGE)
        lo, hi = lo + LOCK_RANGE_MARGIN, hi - LOCK_RANGE_MARGIN
        if self.scan_dir > 0 and ny >= hi:
          ny, self.scan_dir = hi, -1.0
        elif self.scan_dir < 0 and ny <= lo:
          ny, self.scan_dir = lo, 1.0
        self.yaw = _yaw_clamp(ny)
        try:
          gimbal.goto(yaw=self.yaw, pitch=self.pitch, wait=False)
        except Exception as exc:        # noqa: BLE001
          gimbal.emergency_stop()
          print(f"!! {tag} 搜索运动异常，已急停：{exc}")
          self.dead = True
      elif home_on_timeout:
        print(f"{tag} 搜索超时未找回，回零等待…")
        self.lost_mode = 'home'
        self.lost_since = now
        self.yaw, self.pitch = 0.0, 0.0
        self._back_home_wait(gimbal, detector, tag)
      else:
        # 窗口有限（如 D 重捕获）：不回零，从当前位置继续一轮搜索
        print(f"{tag} 搜索一轮未找回，继续搜索…")
        self.lost_since = now
        self.scan_dir = 1.0
    # lost_mode == 'home'：回零后停在那继续等，找到目标会自动恢复

  @staticmethod
  def _back_home_wait(gimbal: Gimbal, detector, tag: str) -> bool:
    """回零并停在那等待（阻塞，带异常保护）。"""
    try:
      gimbal.set_speed(rpm=LOCK_TRAVEL_RPM, acc=1)
      gimbal.backhome(to_zero_point=False, tol=LOCK_TRAVEL_TOL,
                      on_tick=lambda: pump_preview(detector,
                                                   f"{tag} 回零等待…"))
      gimbal.set_speed(rpm=TRACK_RPM, acc=1)
      return True
    except Exception as exc:            # noqa: BLE001
      gimbal.emergency_stop()
      print(f"!! {tag} 回零失败：{exc}")
      return False


def center_target(gimbal: Gimbal, detector, target_id: int,
                  deadline: float, pose: tuple[float, float],
                  strict: bool = False,
                  tag: str = "[B]",
                  ) -> tuple[bool, float, tuple[float, float], float, float]:
  """视觉闭环把目标拉到画面中心，并要求连续 `LOCK_CENTER_HOLD` 秒在容差内。

  闭环**只用自己维护的指令位姿**累加修正量（`adjust_posi` 绝对定位），
  不再每帧 `read_angle`：串口回读偶尔会拿到上一段运动的旧位置，
  「旧角度 + 修正量」会算出离谱的目标，把云台甩出去（看起来就是
  「明明对准了又突然抬头」）。

  另外带两个保护：
    - 修正后目标丢失：退回修正前（能看到目标）的位姿；
    - 越修正误差越大：判定该轴装反，自动翻转方向符号并退回重建。

  Args:
      gimbal: 已打开的云台。
      detector: 已打开的 `CameraDetector`。
      target_id: 指定的数字 ID。
      deadline: 完成时限（`time.time()` 时间戳）。
      pose: 当前所在的 `(yaw, pitch)`（调用方刚移动到的位置，已知且准确）。

  Returns:
      `(是否成功, 耗时秒, 结束位姿, yaw 符号, pitch 符号)`；
      括号里的符号是本次闭环实际生效的方向（自动翻转后的结果）。
  """
  t0 = time.time()
  yaw, pitch = float(pose[0]), float(pose[1])
  sign_yaw, sign_pitch = float(LOCK_YAW_SIGN), float(LOCK_PITCH_SIGN)
  in_since: float | None = None       # 连续居中的计时起点
  prev: dict | None = None            # 上一轮修正：误差 / 修正前位姿 / 步长
  lost_since: float | None = None     # 目标开始丢失的时刻
  need_look = True                    # 刚动过（或刚进入）：先停稳再看
  iters = 0                           # 已执行的修正轮数（防止持续转）
  kf: CenterKF | None = None          # 目标中心的卡尔曼跟踪
  miss = 0                            # 连续漏检帧数

  while time.time() < deadline:
    if need_look:
      # 停下 → 等等画面不震 → 连看几帧，而不是边走边判断
      det = stop_and_look(detector, target_id,
                          label=f"{tag} 居中 ID={target_id}", strict=strict)
      need_look = False
    else:
      det = grab_target(detector, target_id,
                        label=f"{tag} 居中 ID={target_id}", strict=strict)
    if det is None:
      # 偶发漏检：让卡尔曼预测位置顶上，连续漏检 LOCK_MISS_MAX 帧才判丢失
      miss += 1
      if kf is not None:
        kf.predict()
      if miss <= LOCK_MISS_MAX:
        continue
      # 真正丢失：等一下，必要时退回上一位姿
      in_since = None
      if lost_since is None:
        lost_since = time.time()
      elif prev is not None and time.time() - lost_since >= LOCK_LOST_BACKTRACK:
        yaw, pitch = prev["before"]
        if not _safe_adjust(gimbal, yaw, pitch):
          return False, time.time() - t0, (yaw, pitch), sign_yaw, sign_pitch
        print(f"!! 目标丢失，退回上一位姿 yaw={yaw:+.1f}° pitch={pitch:+.1f}°")
        prev, lost_since = None, None
        need_look = True
      continue

    lost_since = None
    miss = 0
    cx, cy, _score = det
    # 卡尔曼平滑中心，减少单帧检测抖动导致的误判 / 来回微调
    if kf is None:
      kf = CenterKF(cx, cy)
    else:
      cx, cy = kf.update(cx, cy)
    ex, ey = cx - 0.5, cy - 0.5

    if abs(ex) <= LOCK_CENTER_TOL and abs(ey) <= LOCK_CENTER_TOL:
      prev = None
      if in_since is None:
        in_since = time.time()
      if time.time() - in_since >= LOCK_CENTER_HOLD:
        return True, time.time() - t0, (yaw, pitch), sign_yaw, sign_pitch
      continue

    in_since = None

    iters += 1
    if iters > LOCK_MAX_ITERS:
      print(f"!! {tag} 闭环修正超过 {LOCK_MAX_ITERS} 轮仍未居中，放弃（防止持续转动）")
      return False, time.time() - t0, (yaw, pitch), sign_yaw, sign_pitch

    dyaw, dpitch = _center_error(cx, cy, sign_yaw, sign_pitch)
    step_yaw = _clip(dyaw * LOCK_GAIN, LOCK_MAX_STEP)
    step_pitch = _clip(dpitch * LOCK_GAIN, LOCK_PITCH_MAX_STEP)
    prev = {"ex": ex, "ey": ey, "before": (yaw, pitch),
            "step_yaw": step_yaw, "step_pitch": step_pitch}
    new_yaw = _yaw_clamp(yaw + step_yaw)
    new_pitch = _clamp_range(pitch + step_pitch, hcfg.PITCH_RANGE)
    # 目标没变就别再发运动指令（避免“已经对准了还动一下/绕一圈”）
    move_yaw = abs(new_yaw - yaw) > 1e-3
    move_pitch = abs(new_pitch - pitch) > 1e-3
    yaw, pitch = new_yaw, new_pitch
    if move_yaw or move_pitch:
      if not _safe_adjust(gimbal, yaw if move_yaw else None,
                          pitch if move_pitch else None):
        return False, time.time() - t0, (yaw, pitch), sign_yaw, sign_pitch
    need_look = True                  # 转过去之后先停下再看

  return False, time.time() - t0, (yaw, pitch), sign_yaw, sign_pitch


def track_until_centered(gimbal: Gimbal, detector, target_id: int,
                         deadline: float | None, pose: tuple[float, float],
                         tag: str = "[D]",
                         home_on_timeout: bool = False,
                         wait_time: float = LOST_WAIT_TIME,
                         stop_on_key: bool = True,
                         ) -> tuple[bool, tuple[float, float]]:
  """用 C 的跟踪环路把目标锁进画面中心，直到「连续 LOCK_CENTER_HOLD 秒」居中。

  D（遮挡重捕获）的搜索 / 锁定 / 重捕获都走这里，和 C（平台锁定）共用
  `_TrackLoop` 的同一套控制：卡尔曼 + 低通 + 实测角小步进 + 丢失自动搜索，
  行为与 C 完全一致。区别只在于：这里一旦达成连续居中就返回（C 是一直跟到
  用户按 q 退出）。

  Args:
      gimbal: 已打开的云台。
      detector: 已打开的 `CameraDetector`。
      target_id: 指定的数字 ID（只认它本身，绝不拿别的数字代替）。
      deadline: 完成时限（`time.time()` 时间戳）；**None = 不限时**，
          持续跟踪直到达成居中或用户手动停止（D 锁定阶段用）。
      pose: 初始 `(yaw, pitch)`（读不到实测角时的备胎）。
      tag: 日志 / 预览窗口标签前缀。
      home_on_timeout: 丢失搜索超时后是否回零等待；D 用 False（继续搜索）。
      wait_time: 画面内消失后先原地等多久再开始搜索（s）。
      stop_on_key: True 时预览窗口里按 q / ESC 可随时手动停止（返回 False）。

  Returns:
      `(是否达成连续居中, 结束时的 (yaw, pitch))`。
  """
  st = _TrackLoop(*pose)
  in_since: float | None = None       # 连续居中的计时起点
  shown = False                       # 预览窗口是否已显示过
  while deadline is None or time.time() < deadline:
    out = st.step(gimbal, detector, target_id,
                  gain=TRACK_GAIN, deadband=TRACK_DEADBAND,
                  max_step=TRACK_MAX_STEP, tag=tag,
                  home_on_timeout=home_on_timeout, wait_time=wait_time,
                  freeze_static=False, center_tol=TRACK_CENTER_TOL,
                  min_step=TRACK_MIN_STEP)
    if out is None:
      time.sleep(0.01)
      continue
    vis, centered = out
    if st.dead:
      break

    if centered:
      if in_since is None:
        in_since = time.time()
      if time.time() - in_since >= LOCK_CENTER_HOLD:
        return True, (st.yaw, st.pitch)
    else:
      in_since = None

    if detector.show:
      state = st.lost_mode or ("居中" if centered else "跟踪")
      hud = (f"{tag} ID={target_id} yaw={st.yaw:+.1f} pitch={st.pitch:+.1f} "
             f"miss={st.miss} {state}")
      cv2.putText(vis, hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                  (0, 255, 255), 2, cv2.LINE_AA)
      try:
        if shown and _preview_window_closed(detector.window_name):
          # 锁定阶段不限时，无窗口就没法按键停下：关窗口也视为手动停止
          print(f"{tag} 预览窗口已关闭，手动停止")
          return False, (st.yaw, st.pitch)
        cv2.imshow(detector.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if stop_on_key and key in (27, ord('q'), ord('Q')):
          print(f"{tag} 手动停止（q/ESC）")
          return False, (st.yaw, st.pitch)
        shown = True
      except cv2.error:
        detector.show = False
  return False, (st.yaw, st.pitch)


def hold_target(gimbal: Gimbal, detector, target_id: int,
                seconds: float, pose: tuple[float, float],
                sign_yaw: float = LOCK_YAW_SIGN,
                sign_pitch: float = LOCK_PITCH_SIGN) -> float:
  """保持居中 `seconds` 秒，返回容差内的帧占比 H（0~1，对应保持分）。

  和 `center_target` 一样用自维护位姿做小幅修正（不回读角度），
  目标短暂丢失则计入「不居中」的帧。
  """
  t0 = time.time()
  yaw, pitch = float(pose[0]), float(pose[1])
  total = good = 0
  need_look = True
  while time.time() - t0 < seconds:
    if need_look:
      det = stop_and_look(detector, target_id,
                          label=f"[B] 保持 ID={target_id}  H={good / max(total, 1):.0%}")
      need_look = False
    else:
      det = grab_target(detector, target_id,
                        label=f"[B] 保持 ID={target_id}  H={good / max(total, 1):.0%}")
    total += 1
    if det is None:
      continue

    cx, cy, _score = det
    if _is_centered(cx, cy):
      good += 1
      continue

    dyaw, dpitch = _center_error(cx, cy, sign_yaw, sign_pitch)
    new_yaw = _yaw_clamp(yaw + _clip(dyaw * LOCK_GAIN, LOCK_MAX_STEP))
    new_pitch = _clamp_range(pitch + _clip(dpitch * LOCK_GAIN,
                                           LOCK_PITCH_MAX_STEP),
                             hcfg.PITCH_RANGE)
    move_yaw = abs(new_yaw - yaw) > 1e-3
    move_pitch = abs(new_pitch - pitch) > 1e-3
    yaw, pitch = new_yaw, new_pitch
    if move_yaw or move_pitch:
      if not _safe_adjust(gimbal, yaw if move_yaw else None,
                          pitch if move_pitch else None):
        return good / max(total, 1)
    need_look = True
  return good / max(total, 1)


class StatusLine:
  """rich 单行状态：原地刷新、退出时抹掉（不刷屏）。

  rich 不可用时退回普通 print（只打一次）。
  """

  def __init__(self, text: str = "") -> None:
    self._Text = None
    self._live = None
    try:
      from rich.console import Console
      from rich.live import Live
      from rich.text import Text
      self._Text = Text
      self._live = Live(Text(text), console=Console(),
                        refresh_per_second=10, transient=True)
      self._live.start()
      self._live.update(Text(text))
    except Exception:          # 没装 rich / 终端不支持
      if text:
        print(text)

  def update(self, text: str) -> None:
    if self._live is not None and self._Text is not None:
      self._live.update(self._Text(text))

  def close(self) -> None:
    if self._live is not None:
      try:
        self._live.stop()
      except Exception:
        pass
      self._live = None

  def __enter__(self) -> "StatusLine":
    return self

  def __exit__(self, *exc) -> bool:
    self.close()
    return False


def lock_target(gimbal: Gimbal, detector, target_id: int) -> dict:
  """B 指定锁定：先直达 A 记录的位置，再视觉闭环居中。

  A 巡检记录的是「扫到目标那一帧」的大概位置（yaw 是线性插值、pitch 是分层），
  不是正中心；直接过去会偏。所以流程分两步：
    1) 低速直达记录位姿（每轴各动一次），保证目标已在视野内；
    2) 视觉闭环微调几度，直到连续 `LOCK_CENTER_HOLD` 秒有效居中。
  不再回零、不再全范围搜索。

  Args:
      gimbal: 已打开的云台。
      detector: 已打开的 `CameraDetector`（用于视觉居中 + 出预览）。
      target_id: 裁判指定的数字 ID（0~9）。

  Returns:
      dict: `locked`（是否拿到记录位置并到位）、`pose`（使用的 `(yaw, pitch)`）、
      `used`（用时秒）。
  """
  report = {"locked": False, "pose": None, "used": 0.0}
  pose = load_id_poses().get(target_id)
  if pose is None:
    print(f"[B] ID={target_id} 没有记录位置：请先跑一次 A 自主巡检")
    return report

  # 记录位置 / 视中心 pitch 也可能是错的（A 拟合外推、文件手改等）：
  # 略超量程 -> 夹到边界；远超量程 -> 忽略该值（并非有效目标）。
  yaw_fit = _fit_limited(float(pose[0]), hcfg.YAW_RANGE,
                         f"ID={target_id} 记录 yaw")
  pitch_fit = _fit_limited(float(pose[1]), hcfg.PITCH_RANGE,
                           f"ID={target_id} 记录 pitch")
  start_pose = [yaw_fit if yaw_fit is not None else 0.0,
                pitch_fit if pitch_fit is not None else 0.0]

  # 俯仰初值优先用 A 估算的「视中心 pitch」（目标大致同水平线），比「扫到
  # 目标时的分层 pitch」更接近目标中心高度，闭环只需小幅微调、动作更小。
  pitch_center = load_pitch_center()
  if pitch_center is not None:
    center_fit = _fit_limited(float(pitch_center), hcfg.PITCH_RANGE,
                              "视中心 pitch")
    if center_fit is not None:
      start_pose[1] = center_fit
    else:
      print(f"[B] 忽略记录的视中心 pitch，沿用记录位置 "
            f"pitch={start_pose[1]:+.1f}°")

  gimbal.set_speed(rpm=LOCK_SEARCH_RPM, acc=1)
  t0 = time.time()
  try:
    with StatusLine(f"[B] ID={target_id}：前往 yaw={start_pose[0]:+.1f}° "
                    f"pitch={start_pose[1]:+.1f}°…") as status:
      show_now(detector, f"[B] 待机 ID={target_id}")
      # 第一步：低速直达（两轴同时动，新固件双轴独立伺服）
      gimbal.goto_both(*start_pose,
                       on_tick=lambda: pump_preview(
                           detector, f"[B] ID={target_id} 前往记录位置…"))
  except Exception as exc:
    report["used"] = time.time() - t0
    gimbal.emergency_stop()
    print(f"!! [B] 定位失败，已急停：{exc}")
    return report

  # 第二步：视觉闭环居中。center_target 自带方向翻转 / 丢失退回 / 软限位 /
  # 步数上限保护，任何运动异常都会急停并安全返回。
  try:
    ok, _elapsed, end_pose, _sy, _sp = center_target(
        gimbal, detector, target_id,
        time.time() + LOCK_CENTER_WINDOW, tuple(start_pose))
  except Exception as exc:
    gimbal.emergency_stop()
    print(f"!! [B] 居中异常，已急停：{exc}")
    return report

  report["used"] = time.time() - t0
  report["locked"] = ok
  report["pose"] = end_pose
  if ok:
    print(f"[B] 已锁定 ID={target_id}：yaw={end_pose[0]:+.1f}° "
          f"pitch={end_pose[1]:+.1f}°（视觉居中，用时 {report['used']:.1f}s）")
  else:
    print(f"!! [B] ID={target_id} 未能在 {LOCK_CENTER_WINDOW:.0f}s 内居中："
          f"停在 yaw={end_pose[0]:+.1f}° pitch={end_pose[1]:+.1f}°"
          f"（用时 {report['used']:.1f}s）")
  return report


def run_locked_mode(gimbal: Gimbal, detector) -> None:
  """B 指定锁定交互：数字 = 对准记录位置并视觉居中，R = 回零，回车 = 返回菜单。

  锁定后预览窗口**保持打开**：等待输入期间会持续刷新窗口（不会未响应）。
  """
  print("[B] 指定锁定：数字=对准记录位置并视觉居中，R=回零，直接回车返回菜单")
  # 每次进入 B 都重置窗口状态：上次退出时窗口已销毁、滑条已清掉，
  # 这里重新打开并重建阈值滑条（否则第二次进 B 滑条会消失）。
  detector.show = True
  global _PREVIEW_ANNOUNCED
  _PREVIEW_ANNOUNCED = False
  saved_thr = float(detector.thr)
  detector.thr = LOCK_DETECT_THR
  try:
    while True:
      try:
        raw = _wait_command(detector, "指定目标 ID (0-9 / R 回零) > ")
      except KeyboardInterrupt:
        print()
        return
      if not raw:
        return
      if raw.upper() == "R":
        gimbal.set_speed(rpm=LOCK_TRAVEL_RPM, acc=1)
        with StatusLine("[B] 回零…") as status:
          gimbal.backhome(to_zero_point=False, tol=LOCK_TRAVEL_TOL,
                          on_tick=lambda: pump_preview(detector, "[B] 回零…"))
        continue
      if not raw.isdigit() or not 0 <= int(raw) <= 9:
        print(f"!! 无效输入：{raw}（0~9 对准，R 回零）")
        continue
      lock_target(gimbal, detector, int(raw))
      # 不关窗口：继续显示锁定后的画面，等待下一个输入时仍会刷新
  finally:
    detector.thr = saved_thr
    close_preview(detector, "[B] 已退出指定锁定，预览已关闭（回菜单后可重开）")


def _detect_once(detector, label: str = ""):
  """取一帧检测并刷新预览，返回 `(pts, digits, scores)` 或 None。"""
  ok, frame = detector.cap.read()
  if not ok or frame is None:
    return None
  frame = detector.rotate_frame(frame)
  model_img, _ = detector.crop_for_model(frame)
  pts, digits, scores = detector.detect(model_img)
  show_preview(detector, model_img, (pts, digits, scores), label)
  return pts, digits, scores


def _pose_now(gimbal: Gimbal) -> tuple[float, float]:
  """读当前 yaw/pitch（读不到用 0）。"""
  y = gimbal.read_angle('yaw')
  p = gimbal.read_angle('pitch')
  return (float(y) if y is not None else 0.0,
          float(p) if p is not None else 0.0)


def _wait_target_lost(detector, target_id: int, need_frames: int,
                      timeout: float = 15.0) -> bool:
  """等目标被遮挡到「连续 need_frames 帧看不到」；超时返 False。"""
  miss = 0
  t0 = time.time()
  while time.time() - t0 < timeout:
    r = _detect_once(detector, f"[D] 等待遮挡（目标 {target_id}）…")
    if r is None:
      time.sleep(0.02)
      continue
    pts, digits, scores = r
    if _pick_target(pts, digits, scores, target_id) is None:
      miss += 1
      if miss >= need_frames:
        return True
    else:
      miss = 0
  return False


def _recapture_round(gimbal: Gimbal, detector, target_id: int) -> bool:
  """跑一轮 D：搜索并锁定 → 等遮挡 → 重捕获（连续 1s 居中）。

  搜索 / 锁定 / 重捕获都用 C 平台锁定的帧级跟踪环路（`_TrackLoop`）：
  找到目标即一边跟一边居中，丢失时自动扫描找回，不再「停下抽帧」。
  锁定阶段不限时，连续跟踪直到锁定或用户按 q/ESC 手动停止。
  """
  print(f"[D] 搜索并锁定目标 {target_id}（C 风格帧级跟踪，q/ESC 可停止）…")
  ok, pose = track_until_centered(
      gimbal, detector, target_id,
      deadline=None,                    # 不限时：连续跟踪直到锁定或手动停止
      pose=_pose_now(gimbal), tag="[D]", wait_time=1.0)
  if not ok:
    print("[D] 锁定已停止（未达成连续居中）")
    return False
  print(f"[D] 已锁定目标 {target_id}（yaw={pose[0]:+.1f}° "
        f"pitch={pose[1]:+.1f}°）：请遮挡（约 2s 后移除）…")

  if not _wait_target_lost(detector, target_id, D_LOST_FRAMES):
    print("!! [D] 没检测到遮挡（目标一直可见）")
    return False
  print("[D] 目标已丢失（遮挡中），开始重捕获…")

  t0 = time.time()
  ok, pose = track_until_centered(
      gimbal, detector, target_id,
      deadline=t0 + D_RECAP_WINDOW,
      pose=_pose_now(gimbal), tag="[D]", wait_time=1.0)
  used = time.time() - t0
  if ok:
    print(f"[D] ✓ 重捕获成功：{used:.1f}s 内重新连续居中"
          f"（yaw={pose[0]:+.1f}° pitch={pose[1]:+.1f}°）")
  else:
    print(f"!! [D] 重捕获失败：{D_RECAP_WINDOW:.0f}s 内没重新居中")
  return ok


def run_recapture_mode(gimbal: Gimbal, detector) -> None:
  """D 遮挡捕捉：输入 ID 跑一轮，跑完回到输入提示（和 B 一样）。

  一轮 = 搜索并锁定 → 等待遮挡 → 遮挡移除后重捕获。
  搜索 / 锁定 / 重捕获全部复用 C 的帧级跟踪环路（`_TrackLoop`），
  只认指定 ID，绝不拿别的数字代替。不做自动多次循环。
  """
  detector.show = True
  global _PREVIEW_ANNOUNCED
  _PREVIEW_ANNOUNCED = False
  saved_thr = float(detector.thr)
  saved_lowconf = getattr(detector, "lowconf", True)
  detector.thr = LOCK_DETECT_THR
  detector.lowconf = False        # 搜索期间关掉低阈值可视化，保帧率
  gimbal.set_speed(rpm=TRACK_RPM, acc=1)
  # 和 C 一样切位置模式：两轴同时下发绝对目标，驱动器各自闭环；
  # 速度模式下小步进既可能不动（启动死区），又容易冲过头。
  gimbal.set_move_mode('position')
  print("[D] 遮挡捕捉：输入数字=跑一轮（搜索→锁定→等遮挡→重捕获），"
        "R=回零，回车返回菜单；想再来一轮再输一次数字")
  try:
    while True:
      try:
        raw = _wait_command(
            detector, "重捕获目标 ID (0-9 / R 回零 / 回车返回) > ", tag="[D]")
      except KeyboardInterrupt:
        print()
        return
      if not raw:
        return
      if raw.upper() == "R":
        gimbal.set_speed(rpm=LOCK_TRAVEL_RPM, acc=1)
        with StatusLine("[D] 回零…"):
          gimbal.backhome(to_zero_point=False, tol=LOCK_TRAVEL_TOL,
                          on_tick=lambda: pump_preview(detector, "[D] 回零…"))
        gimbal.set_speed(rpm=TRACK_RPM, acc=1)
        continue
      if not raw.isdigit() or not 0 <= int(raw) <= 9:
        print(f"!! 无效输入：{raw}（0~9 跑一轮，R 回零，回车返回）")
        continue
      _recapture_round(gimbal, detector, int(raw))
  finally:
    gimbal.set_move_mode('velocity')       # 退出恢复速度模式
    detector.thr = saved_thr
    detector.lowconf = saved_lowconf
    close_preview(detector, "[D] 已退出遮挡捕捉，预览已关闭")


def run_tracking_mode(gimbal: Gimbal, detector) -> None:
  """C 平台锁定：持续跟踪指定数字，保持它在画面中心。

  每帧：检测目标 → 卡尔曼估计位置/速度 → 低通平滑 → 算角度误差 →
  小步进 goto（位置模式 + 帧率级连续跟随）。检测不到时用卡尔曼预测顶上，
  连续漏检 TRACK_MISS_MAX 帧才停止跟随。q / ESC / 窗口 X 退出。

  控制环路封装在 `_TrackLoop` 里，与 D（遮挡重捕获）共用：D 的搜索 /
  锁定 / 重捕获就是同一套循环，只是「连续 1s 居中」即结束。
  """
  try:
    raw = input("跟踪目标 ID (0-9) > ")
  except (EOFError, KeyboardInterrupt):
    print()
    return
  raw = raw.strip()
  if not raw.isdigit() or not 0 <= int(raw) <= 9:
    print(f"!! 无效输入：{raw}")
    return
  target_id = int(raw)

  detector.show = True
  global _PREVIEW_ANNOUNCED
  _PREVIEW_ANNOUNCED = False

  saved_thr = float(detector.thr)
  detector.thr = LOCK_TRAKEING_THR

  yaw = gimbal.read_angle('yaw')
  pitch = gimbal.read_angle('pitch')
  yaw = float(yaw) if yaw is not None else 0.0
  pitch = float(pitch) if pitch is not None else 0.0

  gimbal.set_speed(rpm=TRACK_RPM, acc=1)
  # 切位置模式：两轴可同时下发绝对目标、驱动器各自闭环（两轴同时启动）。
  # 速度模式下固件只有一个单轴伺服状态机，两轴同时运动会互相覆盖。
  gimbal.set_move_mode('position')

  # 实时可调参数（初始取常量，运行中按键调整）
  gain = float(TRACK_GAIN)
  deadband = float(TRACK_DEADBAND)
  latency = float(TRACK_LATENCY)
  test = bool(TRACK_TEST)

  try:
    cv2.namedWindow(detector.window_name, cv2.WINDOW_NORMAL)
  except cv2.error as exc:
    print(f"!! 预览窗口不可用（OpenCV 可能无 GUI 支持）：{exc}")
    detector.show = False
    detector.thr = saved_thr
    gimbal.set_move_mode('velocity')
    return
  ensure_threshold_trackbar(detector)
  ensure_track_trackbars(detector)      # gain / dead / lat / step 滑条

  st = _TrackLoop(yaw, pitch)
  shown = False
  print(f"[C] 平台锁定：跟踪数字 {target_id}，q/ESC 退出"
        f"（若画面暂无目标，请先把云台大致对准再进）")

  try:
    while True:
      if shown and _preview_window_closed(detector.window_name):
        print("!! 预览窗口已关闭，退出跟踪")
        break

      # 从滑条读实时参数（拖动滑条即生效）
      win = detector.window_name
      try:
        gain = cv2.getTrackbarPos("gain", win) / 100.0
        deadband = cv2.getTrackbarPos("dead", win) / 1000.0
        latency = cv2.getTrackbarPos("lat", win) / 100.0
        max_step = max(0.2, cv2.getTrackbarPos("step", win) / 10.0)
      except cv2.error:
        gain, deadband, latency = TRACK_GAIN, TRACK_DEADBAND, TRACK_LATENCY
        max_step = TRACK_MAX_STEP

      out = st.step(gimbal, detector, target_id, gain=gain,
                    deadband=deadband, max_step=max_step, tag="[C]")
      if out is None:
        time.sleep(0.01)
        continue
      vis, _centered = out
      if st.dead:
        break

      if test:
        vx = float(st.kf.x[2]) if st.kf is not None else 0.0
        vy = float(st.kf.x[3]) if st.kf is not None else 0.0
        hud = (f"[C] ID={target_id} gain={gain:.2f} dead={deadband:.3f} "
               f"lat={latency:.2f} stepmax={max_step:.1f} | ex={st.ex:+.3f} "
               f"ey={st.ey:+.3f} v=({vx:+.2f},{vy:+.2f}) "
               f"step=({st.step_yaw:+.1f},{st.step_pitch:+.1f})")
      else:
        hud = (f"[C] ID={target_id} yaw={st.yaw:+.1f} pitch={st.pitch:+.1f} "
               f"miss={st.miss} | 滑条调参 t=测试 q=退出")
      cv2.putText(vis, hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                  (0, 255, 255), 2, cv2.LINE_AA)
      try:
        cv2.imshow(detector.window_name, vis)
        if not shown:
          vh, vw = vis.shape[:2]
          cv2.resizeWindow(detector.window_name, vw, vh)
        shown = True
      except cv2.error as exc:
        print(f"!! 预览窗口不可用：{exc}")
        break

      key = cv2.waitKeyEx(1) if hasattr(cv2, "waitKeyEx") else cv2.waitKey(1)
      code = key & 0xFF if key >= 0 else -1
      if key == 27 or code in (ord('q'), ord('Q')):
        break
      if code in (ord('t'), ord('T')):
        test = not test
  finally:
    try:
      gimbal.goto(yaw=st.yaw, pitch=st.pitch, wait=True, timeout=5.0,
                  tol=LOCK_TRAVEL_TOL)
    except Exception:
      gimbal.emergency_stop()
    gimbal.set_move_mode('velocity')      # 退出恢复速度模式
    detector.thr = saved_thr
    close_preview(detector, "[C] 已退出平台锁定，预览已关闭")

  print(f"[C] 退出跟踪：yaw={st.yaw:+.1f}° pitch={st.pitch:+.1f}°")


def run_manual_preview(gimbal: Gimbal, detector) -> None:
  """X 手动预览：方向键控制云台 + 实时数字识别 + 动态调阈值。

  按键（预览窗口需要获得焦点）：
    按住 左 / 右（或 A / D）：yaw 持续左转 / 右转，松开立即停
    按住 上 / 下（或 W / S）：pitch 持续上转 / 下转，松开立即停
    点按方向键：至少走 `MANUAL_YAW_STEP` / `MANUAL_PITCH_STEP`
    + / -（或 ] / [）：识别阈值 + / - `MANUAL_THR_STEP`（下一帧生效）
    q / ESC / 窗口右上角 X：退出

  云台角度用自己维护的指令值累加（不再每次回读，避免串口旧值把云台甩飞）；
  转动速度由 `MANUAL_RATE`（度/秒）控制，单帧步长封顶 `MANUAL_MAX_STEP`。
  """
  # 手动预览模式：进入就强制打开窗口（即使之前按 q / 点 X 关过）
  detector.show = True
  global _PREVIEW_ANNOUNCED
  _PREVIEW_ANNOUNCED = False

  # 起始角只在入口读一次；之后用指令值累加
  yaw = gimbal.read_angle('yaw')
  pitch = gimbal.read_angle('pitch')
  yaw = float(yaw) if yaw is not None else 0.0
  pitch = float(pitch) if pitch is not None else 0.0
  thr = float(detector.thr)

  gimbal.set_speed(rpm=MANUAL_RPM, acc=1)
  print(f"[X] 手动预览：←→ / A D 转 yaw，↑↓ / W S 转 pitch，"
        f"+ - 调阈值，Q 退出")
  print(f"    起始姿态 yaw={yaw:+.1f}° pitch={pitch:+.1f}° thr={thr:.2f}")

  # 建窗 + 阈值滑条（拖动即改 detector.thr）
  try:
    cv2.namedWindow(detector.window_name, cv2.WINDOW_NORMAL)
  except cv2.error as exc:
    print(f"!! 预览窗口不可用（OpenCV 可能无 GUI 支持）：{exc}")
    detector.show = False
    return
  ensure_threshold_trackbar(detector)

  last_t = time.time()
  shown = False
  while True:
    # 点了窗口右上角 X：直接退出（否则下一帧 imshow 又会把窗口建回来）
    if shown and _preview_window_closed(detector.window_name):
      print("!! 预览窗口已关闭，退出手动预览")
      break

    ok, frame = detector.cap.read()
    if not ok or frame is None:
      time.sleep(0.01)
      continue

    frame = detector.rotate_frame(frame)
    model_img, _ = detector.crop_for_model(frame)
    thr = float(detector.thr)               # 滑条 / 按键都可能改动阈值
    detector.thr = thr
    pts, digits, scores = detector.detect(model_img)

    vis = detector.draw(model_img, (pts, digits, scores))
    _draw_offset_vectors(vis, (pts, digits, scores))
    _draw_low_conf(vis, detector, model_img)
    hud = (f"[X] yaw={yaw:+.1f} pitch={pitch:+.1f} thr={thr:.2f} "
           f"| hold <- ->/AD yaw  ^ v/WS pitch  +/- thr  Q quit")
    cv2.putText(vis, hud, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 2, cv2.LINE_AA)
    try:
      cv2.imshow(detector.window_name, vis)
      if not shown:
        # 第一次显示时按图像实际尺寸开窗，避免初始被压扁
        vh, vw = vis.shape[:2]
        cv2.resizeWindow(detector.window_name, vw, vh)
      shown = True
    except cv2.error as exc:
      print(f"!! 预览窗口不可用：{exc}")
      break

    # ---- 按住方向键连续转，松开立即停 ----
    # 用 Windows 的按键按住状态（GetAsyncKeyState），而不是按键事件：
    # 事件只在按下/系统重复时来一次，松开后队列里残留的事件会让云台多转。
    now = time.time()
    dt = min(max(now - last_t, 0.0), 0.2)   # 卡顿保护：一帧最多按 0.2s 算
    last_t = now
    step = min(MANUAL_MAX_STEP, MANUAL_RATE * dt)

    dir_yaw = ((1 if _key_held(_VK_RIGHT) or _key_held(_VK_D) else 0)
               - (1 if _key_held(_VK_LEFT) or _key_held(_VK_A) else 0))
    dir_pitch = ((1 if _key_held(_VK_UP) or _key_held(_VK_W) else 0)
                 - (1 if _key_held(_VK_DOWN) or _key_held(_VK_S) else 0))

    new_yaw = _yaw_clamp(yaw + dir_yaw * step * MANUAL_YAW_SIGN)
    new_pitch = _clamp_range(pitch + dir_pitch * step * MANUAL_PITCH_SIGN,
                             hcfg.PITCH_RANGE)
    moved_yaw, moved_pitch = new_yaw != yaw, new_pitch != pitch
    yaw, pitch = new_yaw, new_pitch

    key = cv2.waitKeyEx(1) if hasattr(cv2, "waitKeyEx") else cv2.waitKey(1)
    code = key & 0xFF if key >= 0 else -1
    if key == 27 or code in (ord('q'), ord('Q')):
      break

    # 点按兜底：快速点一下方向键（按住状态没采到）也走一小步
    if not moved_yaw and not moved_pitch and key >= 0:
      if key in _MANUAL_KEY_LEFT or code in (ord('a'), ord('A')):
        yaw = _yaw_clamp(yaw - MANUAL_YAW_STEP * MANUAL_YAW_SIGN)
        moved_yaw = True
      elif key in _MANUAL_KEY_RIGHT or code in (ord('d'), ord('D')):
        yaw = _yaw_clamp(yaw + MANUAL_YAW_STEP * MANUAL_YAW_SIGN)
        moved_yaw = True
      elif key in _MANUAL_KEY_UP or code in (ord('w'), ord('W')):
        pitch = _clamp_range(pitch + MANUAL_PITCH_STEP * MANUAL_PITCH_SIGN,
                             hcfg.PITCH_RANGE)
        moved_pitch = True
      elif key in _MANUAL_KEY_DOWN or code in (ord('s'), ord('S')):
        pitch = _clamp_range(pitch - MANUAL_PITCH_STEP * MANUAL_PITCH_SIGN,
                             hcfg.PITCH_RANGE)
        moved_pitch = True

    if code in (ord('+'), ord('='), ord(']')):
      thr = round(min(0.95, thr + MANUAL_THR_STEP), 2)
      if getattr(detector, "_thr_trackbar", False):
        cv2.setTrackbarPos("thr", detector.window_name, int(thr * 1000))
      print(f"[X] 识别阈值 -> {thr:.2f}")
    elif code in (ord('-'), ord('_'), ord('[')):
      thr = round(max(0.05, thr - MANUAL_THR_STEP), 2)
      if getattr(detector, "_thr_trackbar", False):
        cv2.setTrackbarPos("thr", detector.window_name, int(thr * 1000))
      print(f"[X] 识别阈值 -> {thr:.2f}")

    if moved_yaw or moved_pitch:
      # wait=False：连发目标做平滑拖动；松开后电机停在最后一个目标
      gimbal.goto(yaw=yaw if moved_yaw else None,
                  pitch=pitch if moved_pitch else None, wait=False)

  # 退出前确保电机停稳到位：X 用 wait=False 连发目标，可能还有残留运动；
  # 不停稳的话，下一次 B 的绝对定位会读到错误当前位置，导致方向判断错乱。
  try:
    gimbal.goto(yaw=yaw, pitch=pitch, wait=True, timeout=5.0,
                tol=LOCK_TRAVEL_TOL)
  except Exception as exc:
    gimbal.emergency_stop()
    print(f"!! 退出时停稳失败：{exc}")

  print(f"[X] 退出手动预览：yaw={yaw:+.1f}° pitch={pitch:+.1f}° thr={thr:.2f}")
  close_preview(detector, "[X] 预览已关闭（回菜单后可重开）")


def main(argv: list[str] | None = None) -> int:
  """交互入口：先连云台，再加载模型/摄像头，按菜单选择 A/B/X。"""
  del argv  # 预留：后续可接裁判指令（C/D）
  set_quiet(True)      # 关闭 TX/ACK 与逐帧到位刷屏，只看自己的状态行
  try:
    gimbal = Gimbal(hcfg.SERIAL_PORT, hcfg.SERIAL_BAUDRATE,
                    yaw_min=GIMBAL_YAW_MIN, pitch_min=GIMBAL_PITCH_MIN)
    # 软限位：任何目标角度超出该范围都会被拒绝并急停（防撞限位/基座）
    gimbal.set_limits(yaw=hcfg.YAW_RANGE, pitch=hcfg.PITCH_RANGE)
  except Exception as exc:
    print(f"打开云台失败（{hcfg.SERIAL_PORT}）：{exc}")
    return 1

  # 先连云台：模型加载 / 摄像头打开比较慢（~10-20s），不能让它挡住电机通讯。
  # （以前 build_detector 在模块导入时就执行，导致「模型加载完才连得上电机」。）
  print(f"云台已连接（{hcfg.SERIAL_PORT} @ {hcfg.SERIAL_BAUDRATE}），开始加载模型…")
  t_load = time.time()
  detector = build_detector(
      argparse.Namespace(
          camera=ccfg.CAMERA_INDEX,
          thr=SCAN_THR,
          topk=ccfg.TOPK,
          no_show=False,
          save=False,
          max_fps=ccfg.MAX_FPS,
          rotate=ccfg.ROTATE,
          input_mode=rtcfg.INPUT_MODE,
          view=rtcfg.VIEW_MODE,
          record=None,
          record_fps=rtcfg.RECORD_FPS,
          record_fourcc=rtcfg.RECORD_FOURCC,
          heatmap=False))
  print(f"模型 / 摄像头已就绪（{time.time() - t_load:.1f}s）")

  with detector:
    if not detector.is_open:
      print(f"打开摄像头失败（index={ccfg.CAMERA_INDEX}）："
            "可能被其它程序占用，或换一个序号（0/1/2…）")
      return 1
    # 初始化云台
    print(f"摄像头 {ccfg.CAMERA_INDEX} 已打开，分辨率 ，")
    print("初始化云台")
    gimbal.set_speed(rpm=LOCK_TRAVEL_RPM, acc=1)
    # tol：允许差 ~2° 算到位并主动停住，否则固件在目标附近来回蹭会等到 10s 超时
    gimbal.backhome(to_zero_point=False, tol=LOCK_TRAVEL_TOL)

    while True:
      try:
        input_str = input("模式： A[自主巡检] / B[指定锁定] / C[平台锁定] / D[遮挡重捕获] / X[手动预览] / Q[退出] > ")
      except (EOFError, KeyboardInterrupt):
        print()
        break
      match input_str.strip().upper():
        case "A":
          scan_digits(gimbal, detector)
        case "B":
          run_locked_mode(gimbal, detector)
        case "C":
          run_tracking_mode(gimbal, detector)
        case "D":
          run_recapture_mode(gimbal, detector)
        case "X":
          run_manual_preview(gimbal, detector)
        case "Q" | "QUIT" | "EXIT":
          break
        case _:
          print("未知输入：A 自主巡检 / B 指定锁定 / C 平台锁定 / "
                "D 遮挡重捕获 / X 手动预览 / Q 退出")
  return 0


if __name__ == "__main__":
  sys.exit(main())

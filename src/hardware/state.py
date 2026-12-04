"""云台标定状态：跨次运行复用的「视中心 pitch」等数据。

A 自主巡检时目标大致排在**同一根水平线**上。扫描过程中按每个 pitch 层累计
检测框的中心纵坐标，扫描结束后拟合 `pitch -> 画面中心 y` 的直线，取
`y = 0.5`（画面正中心）对应的 pitch，写进 `configs/gimbal_state.json`；
后续模式（B/C/D）可以直接 :func:`load_pitch_center` 读取，不必重新扫一遍。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from configs.camera_cfg import CameraConfig
from src.utils.file_operation import save_json

ROOT = Path(__file__).resolve().parents[2]
# 标定结果落盘位置（JSON，便于人工查看 / 删除后重新标定）
STATE_FILE: Path = ROOT / "configs" / "gimbal_state.json"

# 每层（同一个 pitch）至少要有多少帧检测才参与拟合，避免个别噪声帧带偏
MIN_LAYER_HITS = 8
# 只有一层数据时的兜底：按竖直视场角把「像素偏移」换算成角度（度）
DEFAULT_FOV_V = CameraConfig.FOV_DEG


def estimate_pitch_center(samples,
                          *, min_hits: int = MIN_LAYER_HITS,
                          fov_v: float = DEFAULT_FOV_V
                          ) -> tuple[float | None, dict[str, int]]:
  """估计「视中心对准目标水平线」时的 pitch。

  依据：目标大致在同一水平线上，则相机俯仰角与检测中心在画面里的纵坐标
  近似成线性关系；扫描时 pitch 分两层（低层 / 高层），用两层的均值拟合斜率，
  再求 `y = 0.5` 对应的 pitch。

  Args:
      samples: `[(pitch, y_norm, score), ...]`；`y_norm` 是检测框中心在模型输入
          中的归一化纵坐标（0.5 = 画面中心，越小越靠上）。
      min_hits: 每层至少多少帧才参与拟合。
      fov_v: 竖直视场角（度），只在只有一层证据时用于兜底换算。

  Returns:
      `(pitch, detail)`：`pitch` 为 None 表示证据不足；`detail` 是
      `{层 pitch: 帧数}`，用于日志说明。
  """
  layers: dict[float, list[float]] = {}
  for pitch, y, _score in samples:
    layers.setdefault(round(float(pitch), 2), []).append(float(y))

  detail = {f"{p:+.2f}": len(ys) for p, ys in sorted(layers.items())}
  usable = {p: ys for p, ys in layers.items() if len(ys) >= min_hits}
  if not usable:
    return None, detail

  if len(usable) >= 2:
    # 加权最小二乘（权重 = 该层帧数）：y = mean_y + slope * (pitch - mean_pitch)
    total_w = sum(len(ys) for ys in usable.values())
    mean_p = sum(p * len(ys) for p, ys in usable.items()) / total_w
    mean_y = sum(sum(ys) for ys in usable.values()) / total_w
    var = sum(len(ys) * (p - mean_p) ** 2 for p, ys in usable.items())
    cov = sum(len(ys) * (p - mean_p) * (sum(ys) / len(ys) - mean_y)
              for p, ys in usable.items())
    if var > 1e-9:
      slope = cov / var
      # 合理斜率区间：0.004/° ≈ 250° 视场，0.2/° ≈ 5° 视场，离谱就退回单层
      if 0.004 <= abs(slope) <= 0.2:
        return mean_p + (0.5 - mean_y) / slope, detail

  # 单层兜底：假定 pitch 增大 = 视线上抬（目标在画面里下移），
  # 于是 y = 0.5 + (pitch - pitch_best) / fov_v
  pitch, ys = max(usable.items(), key=lambda kv: len(kv[1]))
  mean_y = sum(ys) / len(ys)
  return pitch - (mean_y - 0.5) * fov_v, detail


def save_pitch_center(pitch: float, path: Path | str | None = None,
                      **meta) -> Path:
  """把标定出的视中心 pitch 写进 :data:`STATE_FILE`（原子写）。

  Args:
      pitch: 视中心对准目标水平线时的 API 俯仰角（度）。
      path: 目标文件；None 时写 :data:`STATE_FILE`（测试可传临时路径）。
      **meta: 额外记录的信息（如 `samples` / `layers` / `source`）。

  Returns:
      实际写入的文件路径。
  """
  return _write_state({"pitch_center": float(pitch), **meta}, path)


def load_pitch_center(default: float | None = None,
                      path: Path | str | None = None) -> float | None:
  """读回上次保存的视中心 pitch；文件不存在或损坏时返回 `default`。"""
  value = _read_state(path).get("pitch_center")
  if value is None:
    return default
  try:
    return float(value)
  except (TypeError, ValueError):
    return default


def save_id_poses(poses: dict[int, tuple[float, float]],
                  path: Path | str | None = None) -> Path:
  """记录各 ID 的「大概位置」，合并进状态文件（不覆盖已有的 pitch_center）。

  Args:
      poses: `{digit: (yaw, pitch)}`，现场扫描时看到该 ID 的云台角度（度）。
      path: 目标文件；None 时写 :data:`STATE_FILE`。

  Returns:
      实际写入的文件路径。
  """
  merged = _read_state(path).get("id_poses") or {}
  for digit, (yaw, pitch) in poses.items():
    merged[str(int(digit))] = [round(float(yaw), 1), round(float(pitch), 1)]
  return _write_state({"id_poses": merged}, path)


def load_id_poses(path: Path | str | None = None) -> dict[int, tuple[float, float]]:
  """读回各 ID 的大概位置 `{digit: (yaw, pitch)}`；没记录过时返回空字典。"""
  poses: dict[int, tuple[float, float]] = {}
  for key, value in (_read_state(path).get("id_poses") or {}).items():
    try:
      poses[int(key)] = (float(value[0]), float(value[1]))
    except (TypeError, ValueError, IndexError):
      continue
  return poses


def _read_state(path: Path | str | None = None) -> dict:
  """读状态文件；文件不存在 / 损坏时返回空字典。"""
  import json

  try:
    data = json.loads((STATE_FILE if path is None else Path(path))
                      .read_text(encoding="utf-8"))
  except (OSError, ValueError):
    return {}
  return data if isinstance(data, dict) else {}


def _write_state(patch: dict, path: Path | str | None = None) -> Path:
  """把 `patch` 合并进状态文件（保留其他键）后原子写回。"""
  data = _read_state(path)
  data.update(patch)
  data["updated_at"] = datetime.now().isoformat(timespec="seconds")
  return save_json(data, STATE_FILE if path is None else path)

from __future__ import annotations

"""硬件配置参数。"""

DEVICE = "cuda"

class HardwareConfig:
  # --------连接---------
  # 串口号
  SERIAL_PORT: str = "COM4"
  # 串口波特率
  SERIAL_BAUDRATE: int = 115200
  
  # ————————控制——————————
  TIME_INTERVAL: float = 0.05  # 控制循环间隔（单位：秒）
  YAW_RANGE: tuple[float, float] = (-50.0, 50.0)  # 云台偏航角度范围（单位：度）
  # 俯仰量程：原来只有 ±8°，目标在画面上方时抬头到 +8 就被软限位卡死，
  # 电机不会再动（看起来“根本没往上摆”）。这里放开到 ±22°。
  # ⚠ 先用 X 手动预览上下走到两端，确认机械不会撞到限位 / 基座再跑 A/B/C/D。
  PITCH_RANGE: tuple[float, float] = (-9.0, 9.0)  # 云台俯仰角度范围（单位：度）
  # 软限位容忍带（度）：目标角略超量程但在该范围内时，自动夹到量程边界执行
  # （尽量朝该方向调整但不越界）；超过该范围说明目标不可能是场内的有效对象
  # （误检 / 错误记录），直接忽略，不再急停打断流程。
  LIMIT_TOL: float = 2.0

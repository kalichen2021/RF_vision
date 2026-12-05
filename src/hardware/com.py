import serial
import time
from .command import (move,
                      home,
                      set_zero,
                      set_enable,
                      soft_home,
                      describe,
                      send,
                      build_frame,
                      parse_all,
                      open_port,
                      wait_still,
                      read_pos,
                      )
from . import command as cmd

from configs.hardware_cfg import HardwareConfig as hcfg
PORT, BAUD, TIME_INTERVAL = hcfg.SERIAL_PORT, hcfg.SERIAL_BAUDRATE, hcfg.TIME_INTERVAL


class Gimbal:
  def __init__(self, port, baudrate=115200, yaw_min=0.0, pitch_min=0.0,
               move_mode='velocity'):
    """yaw_min / pitch_min：各轴量程的**最小角**（度）。

    驱动器零点应该在量程最下端（`setup_zero(最小角, axis)`），这里传入同一角度，
    类内部会自动换算：内部角度 = API 角度 - 最小角，所以：

        gimbal = Gimbal('COM4', yaw_min=-70, pitch_min=-20)
        gimbal.adjust_posi(0, -20)     # 真的走到物理 -20°（内部 0°）
        gimbal.scan_all({"yaw_range": (-70, 70), "pitch_range": (-20, 20)})

    move_mode：'velocity'（默认，速度模式 + 位置反馈闭环） / 'position'（位置模式）。
      位置读取仍需驱动器处于**闭环模式**。
    """
    self._enabled = False
    self._zeroed = False
    self._port = port
    self._baudrate = baudrate
    self._min = {'yaw': float(yaw_min), 'pitch': float(pitch_min)}
    self._limits: dict[str, tuple[float, float] | None] = {'yaw': None,
                                                           'pitch': None}
    # 自维护的指令内部角度（度）：用于算最短路径，不读串口（避免旧值/污染 ACK）
    self._pose: dict[str, float | None] = {'yaw': None, 'pitch': None}
    # 软限位「忽略目标」日志的节流时间戳（每轴每秒最多提示一次，避免刷屏）
    self._limit_note_t: dict[str, float] = {'yaw': 0.0, 'pitch': 0.0}
    open_port(port, baudrate)
    cmd.set_move_mode(move_mode)

  def set_move_mode(self, mode='velocity'):
    """切换运动方式：'velocity'（默认）/ 'position'。"""
    return cmd.set_move_mode(mode)

  def set_min(self, yaw=None, pitch=None):
    """设置各轴量程的最小角（度）。

    例：量程 yaw −70~+70、pitch −20~+20 → set_min(yaw=-70, pitch=-20)
    """
    if yaw is not None:
      self._min['yaw'] = float(yaw)
    if pitch is not None:
      self._min['pitch'] = float(pitch)
    print(f"   量程最小角: yaw={self._min['yaw']:+.1f}°  "
          f"pitch={self._min['pitch']:+.1f}°  "
          f"(内部偏移 yaw={-self._min['yaw']:+.1f}°, pitch={-self._min['pitch']:+.1f}°)")

  def set_speed(self, rpm=None, acc=None):
    """运行时设置运动速度/加速度（两轴共用，不写 EEPROM）。

    rpm: 电机转速 RPM（越小越慢）；acc: 加速度档位 0~255（0 = 直接启动）。
    例：gimbal.set_speed(rpm=1)   # 最慢
    """
    return cmd.set_speed(rpm=rpm, acc=acc)

  def set_limits(self, yaw=None, pitch=None):
    """设置软限位（API 角度闭区间）。

    略超限位但在 `hcfg.LIMIT_TOL` 容忍带内的目标会夹到边界执行（不越界）；
    远超限位的目标视为无效（误检 / 错误记录），忽略且不运动。
    这是防止撞限位 / 撞基座的最后一道软件防线。

    例：gimbal.set_limits(yaw=(-70, 70), pitch=(-8, 8))
    """
    if yaw is not None:
      lo, hi = sorted(yaw)
      self._limits['yaw'] = (float(lo), float(hi))
    if pitch is not None:
      lo, hi = sorted(pitch)
      self._limits['pitch'] = (float(lo), float(hi))

  def emergency_stop(self):
    """安全急停：即使串口已经异常也不抛出（撞限位时的最后防线）。"""
    try:
      cmd.stop()
    except Exception:
      pass

  def _move(self, axis, deg, mode='nearest', bypass_limits=False, **kwargs):
    """内部用：API 角度 -> 固件内部角度（减去量程最小角），带软限位保护。

    软限位外的处理策略：
      - 超出量程但仍在 `hcfg.LIMIT_TOL` 容忍带内：夹到量程边界执行
        （尽量朝该方向调整，但不越界）；
      - 超出容忍带：这个角度不可能是场内有效目标（误检 / 错误记录），
        忽略该目标（不运动、不急停、不抛异常），仅节流提示。
    bypass_limits=True 供回驱动器零点等「合法越界」场景使用。
    """
    lim = self._limits.get(axis)
    if lim is not None and not bypass_limits:
      lo, hi = lim
      if deg < lo or deg > hi:
        tol = float(hcfg.LIMIT_TOL)
        if lo - tol <= deg <= hi + tol:
          clamped = min(max(deg, lo), hi)
          print(f'[限位] {axis} 目标 {deg:+.1f}° 略超安全量程 '
                f'[{lo:+.1f}°, {hi:+.1f}°]，按边界 {clamped:+.1f}° 执行')
          deg = clamped
        else:
          now = time.time()
          if now - self._limit_note_t.get(axis, 0.0) >= 1.0:
            self._limit_note_t[axis] = now
            print(f'!! {axis} 目标 {deg:+.1f}° 远超安全量程 '
                  f'[{lo:+.1f}°, {hi:+.1f}°]（容忍 ±{tol:.1f}°），'
                  f'忽略该目标：并非有效目标对象')
          return None
    internal = deg - self._min[axis]
    self._pose[axis] = internal
    return move(axis, internal, mode=mode, **kwargs)

  def read_angle(self, axis):
    """读当前 API 角度（度）；读不到返回 None。

    换算：脉冲 * 360 / (PPR * 减速比) + 量程最小角。
    与 `_move` 的换算互逆，可直接用于增量闭环控制。
    """
    pos = read_pos(axis)
    if pos is None:
      return None
    return pos * 360.0 / 3200.0 + self._min[axis]

  def jog(self, dyaw=0.0, dpitch=0.0, mode='nearest', timeout=2.0, on_tick=None):
    """相对当前角度转动（先 yaw 后 pitch），返回 (yaw_ack, pitch_ack)。

    用于视觉闭环：读不到角度时跳过该轴。
    timeout 默认较短（2s），避免某一轴卡住时把预览窗口冻住；
    on_tick 在移动过程中周期性回调，可用来刷新画面。
    """
    ack_y = ack_p = None
    if dyaw:
      cur = self.read_angle('yaw')
      if cur is not None:
        ack_y = self._move('yaw', cur + dyaw, mode=mode,
                           timeout=timeout, on_tick=on_tick)
    if dpitch:
      cur = self.read_angle('pitch')
      if cur is not None:
        ack_p = self._move('pitch', cur + dpitch, mode=mode,
                           timeout=timeout, on_tick=on_tick)
    return ack_y, ack_p

  def scan_all(self, scan_config, on_step=None, on_tick=None):
    """按扫描范围依次转四个角。返回四步的结果列表（失败项为 None）。

    scan_config 可带：
      'mode' : 'nearest'（默认）/ 'farthest'
      'gap'  : 每步停稳后再等多久（秒，默认 0.1）
      'timeout' : 单步移动的最长等待时间（秒，默认 10）；横扫 120° 这类
                  长距离在低速下很容易超过 10 s，按需放大
    每步之后会等“两轴位置连续不变”才发下一步，保证严格串行、不会一起动。

    on_step: 可选回调 `on_step(axis, angle, done)`。每步开始前以
      `done=False` 调用（此时该轴在动，角度不可信），停稳后以 `done=True`
      调用（`axis='pitch'` 时可据此知道当前俯仰角）。巡检端用它把检测样本
      和当时的 pitch 对应起来。

    on_tick: 可选回调，直接透传给 `move()` 的轮询（运动中每隔几十 ms 调用
      一次，适合在主线程里刷预览窗口；不要在别的线程里调 OpenCV GUI）。

    扫描速度直接用 `set_speed(rpm=...)` 调（速度模式下调 RPM 即可）。
    """
    yaw_range = scan_config['yaw_range']
    pitch_range = scan_config['pitch_range']
    mode = scan_config.get('mode', 'nearest')
    gap = scan_config.get('gap', 0.1)
    timeout = scan_config.get('timeout', 10.0)

    steps = [
        ('yaw', yaw_range[0]),
        ('pitch', pitch_range[0]),
        ('yaw', yaw_range[1]),
        ('pitch', pitch_range[1]),
        ('yaw', yaw_range[0])
    ]

    results = []
    for axis, angle in steps:
      if on_step is not None:
        on_step(axis, angle, False)      # 该轴开始动，角度暂不可信
      results.append(self._move(axis, angle, mode=mode, timeout=timeout,
                                on_tick=on_tick))
      still = wait_still(timeout=max(5.0, timeout))
      if on_step is not None:
        on_step(axis, angle, still)      # still=False 时角度仍不可信
      if not still:
        print('!! 等待两轴停稳超时，后面的步骤已跳过')
        break
      time.sleep(gap)
    return results

  def backhome(self, sequential=True, mode='nearest', to_zero_point=True,
               tol=0, on_tick=None):
    """回零。

    to_zero_point=True （默认）：回到**驱动器零点**（量程最下端，内部 0°），
                                 即 API 角度 = -offset，两轴依次执行。
    to_zero_point=False        ：回到 API 的 0°（偏移后的中位）。
    sequential=False           ：用固件 0x05 让两轴同时回零（旧行为）。
    tol                        ：到位容差（脉冲，0 = 精确回零）。
    on_tick                    ：移动轮询回调（主线程刷预览，避免窗口卡死）。
    """
    if not sequential:
      home(0)
      self._zeroed = True
      self._pose = {'yaw': 0.0, 'pitch': 0.0}   # 固件回零 -> 内部 0°
      return None

    if to_zero_point:
      # 回到驱动器零点（内部 0° = API 的量程最小角）
      # 这是「合法越界」：目标就是量程最小角本身，绕过软限位检查
      pitch_done = self._move('pitch', self._min['pitch'], mode=mode,
                              tol=tol, on_tick=on_tick, bypass_limits=True)
      wait_still()
      yaw_done = self._move('yaw', self._min['yaw'], mode=mode,
                            tol=tol, on_tick=on_tick, bypass_limits=True)
      wait_still()
    else:
      pitch_done = self._move('pitch', 0, mode=mode, tol=tol, on_tick=on_tick)
      wait_still()
      yaw_done = self._move('yaw', 0, mode=mode, tol=tol, on_tick=on_tick)
      wait_still()

    self._zeroed = True
    return pitch_done, yaw_done

  def teach_zero(self, seconds=10, store=True, yaw_min=None, pitch_min=None):
    """交互式设定 0 点（半自动标定）。

    流程：
      1) 松开电机（失能）——可以用手自由扳动云台；
      2) 等 `seconds` 秒，这段时间你把它摆到想要的位置；
      3) 重新上锁（使能）；
      4) 把当前位置写成 0 点（store=True 会写进驱动器 EEPROM）。

    参数：
      seconds   : 留给手动调整的时间（秒）
      store     : True=掉电保存（推荐，标定一次即可）；False=只本次有效
      yaw_min / pitch_min : 如果给了，会同时把「量程最小角」更新成这个值，
                            这样 API 角度可以直接用负数（例：-70 / -20）。

    注意：`set_zero(store=True)` 会写 EEPROM，别频繁调用。
    """
    print('1) 松开电机（可以用手扳动）…')
    set_enable(False)

    print(f'2) 请把云台摆到目标位置，{seconds:g} 秒后自动上锁…')
    end = time.time() + float(seconds)
    while True:
      left = end - time.time()
      if left <= 0:
        break
      print(f'   剩余 {left:4.1f}s', end='\r')
      time.sleep(0.1)
    print(' ' * 20, end='\r')

    print('3) 重新上锁…')
    set_enable(True)
    time.sleep(0.3)            # 等闭环建立

    print('4) 把当前位置设为 0 点…')
    ack = set_zero(store=store)
    self._zeroed = True

    if (yaw_min is not None) or (pitch_min is not None):
      self.set_min(yaw=yaw_min, pitch=pitch_min)

    print('   完成：现在这里是内部 0°' + ('（已存入驱动器）' if store else ''))
    return ack

  def slide_to_limit(self, axis, step_deg=1.0, max_steps=120, stall_pulses=2):
    """一格格朝「下限」方向走，直到顶住限位（位置不再变化）或到内部 0°。

    用来把云台可靠地压到机械下限，**不用靠手**估角度：
      - 内部角度 = 驱动器坐标（set_min 之前的那套），这里直接以「内部角度」下发；
      - 每走一步读一次位置，连续不动（变化 < stall_pulses）就认为到底了。

    返回最后读到的位置脉冲；到内部 0° 仍未顶住时返回 None 并提示。
    到底后在这里 set_zero(store=True)，再把行程下限设成比它高 1~2°，用余量吸收误差。
    """
    pos = read_pos(axis)
    if pos is None:
      print(f'!! 读不到 {axis} 的位置')
      return None

    full = 3200.0
    cur_deg = pos * 360.0 / full            # 当前内部角度
    print(f'   {axis} 当前内部角度 ≈ {cur_deg:.1f}°（{pos} 脉冲），开始往下限走…')

    last = pos
    for i in range(1, max_steps + 1):
      target = cur_deg - i * step_deg
      if target < 0.0:
        print(f'!! 已到内部 0°（驱动器零点）仍未顶住限位，说明零点不在行程下端')
        return None

      move(axis, target, timeout=3.0)
      wait_still()
      now = read_pos(axis)
      print(f'   目标 {target:+.1f}° -> cpos={now}')

      if now is None or abs(now - last) < stall_pulses:
        print(f'   已顶住限位（位置不再变化），当前位置 {now}')
        return now
      last = now

    print('!! 步数用尽仍未顶住，检查限位或加大 max_steps')
    return read_pos(axis)

  def adjust_posi(self, yaw, pitch, mode='nearest', on_tick=None, tol=0):
    """两轴依次走到指定 API 角度；`tol` 为到位容差（脉冲，0 = 精确定位）。"""
    r1 = self._move('yaw', yaw, mode=mode, on_tick=on_tick, tol=tol)
    r2 = self._move('pitch', pitch, mode=mode, on_tick=on_tick, tol=tol)
    return [r1, r2]

  def goto(self, yaw=None, pitch=None, mode='nearest', wait=True,
           timeout=10.0, on_tick=None, tol=0):
    """走到指定 API 角度，**只动传了值的轴**；返回各轴结果列表。

    与 `adjust_posi` 的区别：
      - 没传的轴完全不动（适合「只转 yaw」的按键控制）；
      - `wait=False` 时不等待到位（连续发目标做平滑拖动，松开后自然停在
        最后一个目标）。

    Args:
        yaw / pitch: 目标 API 角度（度）；None 表示该轴不动。
        wait: True 等到位；False 发完目标就返回。
        timeout: 单轴移动的最长等待时间（秒）。
        on_tick: 移动过程中周期性回调（主线程刷预览用）。
    """
    out = []
    if yaw is not None:
      out.append(self._move('yaw', yaw, mode=mode, wait=wait,
                            timeout=timeout, on_tick=on_tick, tol=tol))
    if pitch is not None:
      out.append(self._move('pitch', pitch, mode=mode, wait=wait,
                            timeout=timeout, on_tick=on_tick, tol=tol))
    return out

  def goto_both(self, yaw, pitch, mode='nearest', wait=True,
                timeout=10.0, on_tick=None, tol=0):
    """两轴**同时**走到各自 API 角度。

    只在位置模式（`set_move_mode('position')`）下使用：先同时下发两轴目标
    （不等待），驱动器各自位置环同时启动；速度模式下固件只有一个单轴速度
    伺服，两轴同时运动会互相覆盖，所以不要用本方法。
    """
    ack_y = self._move('yaw', yaw, mode=mode, wait=False,
                       timeout=timeout, on_tick=on_tick, tol=tol)
    ack_p = self._move('pitch', pitch, mode=mode, wait=False,
                       timeout=timeout, on_tick=on_tick, tol=tol)
    if wait:
      wait_still(timeout=timeout, on_tick=on_tick)
    return [ack_y, ack_p]


if __name__ == '__main__':
  # from hardware import command as c
  # c.open_port('COM4', 115200)

  # c.move('yaw', 15)                      # 应朝一个方向转 ~44 脉冲
  # c.move('yaw', -15)                     # 应该“退回来”！
  # c.home(0)                               # 驱动器回零

  # gimbal = Gimbal('COM4', yaw_min=70, pitch_min=20)
  # # gimbal.adjust_posi(0, -20, mode='nearest')
  # gimbal.backhome()
  # time.sleep(1)
  # gimbal.scan_all({
  #     "yaw_range": (-70, 70),
  #     "pitch_range": (-20, 20),
  #     "mode": "nearest",
  #     "gap": 0,
  # })
  # gimbal.backhome(sequential=True, mode='nearest')

  # ---- 以下为排查/维护入口，需要时取消注释 ----
  # from hardware import command as c
  # c.open_port('COM4', 115200)
  # c.query_status()                    # ackMask / txFail / busOff
  # # c.reset_clog()                      # 解除堵转保护 + 重新使能
  # c.vel_test('yaw', rpm=30)         # 速度模式测试（不走位置闭环）
  # c.encoder_cal('pitch')              # ⚠ 必须空载！编码器校准
  # c.stop()                            # 两轴急停
  # c.set_enable(False)                 # 松轴

  # from hardware import command as c
  # c.open_port('COM4', 115200)
  # c.listen(5)
  # c.check_can('yaw')
  # c.can_reset()

  # c.check_can('yaw')
  

  # 交互式标定 0 点：先松轴 → 15 秒内用手摆到位 → 上锁 → 写 0 点
  gimbal = Gimbal(PORT, BAUD, yaw_min=-70, pitch_min=-55)
  # gimbal.teach_zero(seconds=10, store=True, yaw_min=-70, pitch_min=-20)
  # gimbal.adjust_posi(-70, -20)
  gimbal.set_speed(rpm=20,acc=0)
  gimbal.backhome(to_zero_point=False)
  print("开始扫描：yaw -70~+70，pitch -8~+8")
  gimbal.set_speed(rpm=3,acc=1)
  gimbal.scan_all({
      "yaw_range": (-70, 70),
      "pitch_range": (-8, 8),
      # "step_deg": 0, 
      "mode": "nearest",
      "dwell": 0.000000,
      "gap": 0,
  })
  gimbal.backhome(to_zero_point=False)
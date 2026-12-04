import functools
import serial
import time
import struct
from functools import reduce
from operator import xor

HEAD1, HEAD2, TAIL = 0xAA, 0x55, 0x0D
CMD_YAW, CMD_PITCH = 0x01, 0x02
MAX_DATA = 0x40
CMD_HOME, CMD_SET_ZERO = 0x05, 0x06
CMD_ENABLE = 0x07
CMD_SOFT_HOME = 0x08
CMD_QUERY_ARRIVE = 0x09     # 查询某轴是否已到位，应答 0x89
CMD_STOP = 0x0A             # 两轴立即停止（Emm_V5 0xFE），应答 0x8A
CMD_RESET_CLOG = 0x0D       # 解除堵转保护 + 重新使能，应答 0x8D
CMD_VEL_TEST = 0x0E         # 速度模式测试（排查位置模式不动），应答 0x8E
CMD_ENC_CAL = 0x0F          # 触发编码器校准（必须空载！），应答 0x8F
CMD_CAN_RESET = 0x12        # 强制重启 CAN 总线，应答 0x92
CMD_SET_MOTION = 0x13       # 运行时设速度/加速度，应答 0x93
CMD_SET_MODE = 0x14         # 设置运动方式：0=位置 1=速度（默认），应答 0x94

MOVE_MODE_POSITION = 0
MOVE_MODE_VELOCITY = 1

_quiet = False


def set_quiet(on: bool = True) -> None:
  """打开后不再打印 TX / ACK / 逐帧到位细节（CLI 用 rich 状态行代替）。"""
  global _quiet
  _quiet = bool(on)


def is_quiet() -> bool:
  return _quiet


def _log(*args, **kwargs) -> None:
  """受静默开关控制的 print。"""
  if not _quiet:
    print(*args, **kwargs)


STATUS = {
    0x00: 'OK',
    0x01: 'ERR_LEN',
    0x02: 'ERR_RANGE',
    0x03: 'ERR_MOTOR',
    0x04: 'ERR_CMD',
    0x05: 'ERR_SELFTEST',
    0x06: 'ERR_ENABLE',
    0x07: 'ERR_SOFT_HOME',
    0x08: 'ERR_TIMEOUT',
    0x09: 'ERR_BUSY',
}

_seq = 0


def next_seq():
  """序号 0x01~0xFF 循环"""
  global _seq
  _seq = _seq % 0xFF + 1
  return _seq


def checksum(data: bytes) -> int:
  """数据区逐字节异或（与 STM32 端实现一致）"""
  return reduce(xor, data, 0)


def build_frame(cmd: int, data: bytes, seq: int = None) -> bytes:
  if seq is None:
    seq = next_seq()
  assert 1 <= len(data) <= MAX_DATA, 'LEN 必须在 1~0x40'
  return bytes([HEAD1, HEAD2, cmd, seq, len(data)]) + data + bytes([checksum(data), TAIL])


def angle_to_data(deg: float) -> bytes:
  """角度(度) -> 2 字节大端，单位 0.1°；0° 与 360° 都写作 3600"""
  raw = int(round(deg * 10.0)) % 3600
  if raw == 0:
    raw = 3600
  return struct.pack('>H', raw)


def frame_yaw(deg, seq=None):
  return build_frame(CMD_YAW, angle_to_data(deg), seq)


def frame_pitch(deg, seq=None):
  return build_frame(CMD_PITCH, angle_to_data(deg), seq)


def hexs(b: bytes) -> str:
  return ' '.join(f'{x:02X}' for x in b)


PORT = 'COM4'      # 改成设备管理器里 USB-TTL 的串口号
BAUD = 115200

ser = None


def open_port(port, baud):
  """打开串口并绑定到本模块的全局 ser，供 send() 使用"""
  global ser
  ser = serial.Serial(port, baud, timeout=0.2)
  time.sleep(0.2)
  ser.reset_input_buffer()
  _log(f'已打开 {port} @ {baud}')
  return ser


def parse_all(buf: bytearray):
  """从接收缓冲区取出所有完整帧，返回 [(cmd, seq, data)]，并就地删除已消费字节"""
  frames = []
  while True:
    start = -1
    for i in range(len(buf) - 1):
      if buf[i] == HEAD1 and buf[i + 1] == HEAD2:
        start = i
        break
    if start < 0:
      # 末尾可能是半个帧头，先留着
      if len(buf) >= 1 and buf[-1] == HEAD1:
        del buf[:-1]
      else:
        buf.clear()
      return frames

    del buf[:start]
    if len(buf) < 5:
      return frames

    ln = buf[4]
    if ln < 1 or ln > MAX_DATA:
      del buf[:2]
      continue

    total = 7 + ln          # 5 个头字段 + data + xor + tail
    if len(buf) < total:
      return frames

    data = bytes(buf[5:5 + ln])
    if buf[5 + ln] != checksum(data) or buf[6 + ln] != TAIL:
      del buf[:2]          # 坏帧，向后挪一个字节重新找帧头
      continue

    frames.append((buf[2], buf[3], data))
    del buf[:total]


def describe(frames):
  if _quiet:
    return
  for cmd, seq, data in frames:
    status = data[0] if data else None
    name = STATUS.get(status, f'0x{status:02X}' if status is not None else '-')
    print(f'ACK cmd=0x{cmd:02X} seq={seq:3d} len={len(data):d} -> {name}')





def send(frame: bytes, timeout=0.5, verbose=True):
  """发一帧并等待应答，返回 [(cmd, seq, data)]"""
  if ser is None:
    raise RuntimeError('请先 open_port()')
  ser.write(frame)
  ser.flush()
  if verbose and not _quiet:
    print('TX:', hexs(frame))

  buf = bytearray()
  deadline = time.time() + timeout
  while time.time() < deadline:
    buf += ser.read(ser.in_waiting or 1)
    frames = parse_all(buf)
    if frames:
      return frames
  return []


DRIVE_STATUS = {
    0x01: '已执行',
    0x02: '已接收',
    0xE2: '参数错误',
    0xEE: '命令错误',
}


def query_arrived(axis: str, timeout=0.3):
  """查询某轴是否已经转到目标位置（固件命令 0x09 → 应答 0x89）。

  返回：
    (arrived, err, cpos, ack)  arrived=bool，err=目标脉冲-当前脉冲，
                               cpos=驱动器实时位置(无效为 None)，
                               ack=(驱动器最近应答的功能码, 状态字节)
    'unsupported'              固件是旧版，不认识 0x09
    ('err', status)            本轮查询失败（0x08 驱动器超时 / 0x09 忙）
    None                       完全没收到应答
  """
  idx = 1 if axis == 'pitch' else 0
  frames = send(build_frame(CMD_QUERY_ARRIVE, bytes([idx])), timeout=timeout,
                verbose=False)
  if not frames:
    return None

  cmd, seq, data = frames[0]
  if cmd != (CMD_QUERY_ARRIVE | 0x80):
    return None

  if len(data) == 1:                 # 错误 ACK
    if data[0] == 0x04:              # ERR_CMD：旧固件没有这条命令
      return 'unsupported'
    return ('err', data[0])

  if len(data) >= 11:                # flags | err(4) | cpos(4) | posStatus | enStatus
    flags = data[0]
    err = struct.unpack('>i', data[1:5])[0]
    cpos = struct.unpack('>i', data[5:9])[0] if (flags & 0x02) else None
    return (bool(flags & 0x01), err, cpos, (data[9], data[10]))

  if len(data) >= 9:                 # 上一版：flags | err(4) | cpos(4)
    flags = data[0]
    err = struct.unpack('>i', data[1:5])[0]
    cpos = struct.unpack('>i', data[5:9])[0] if (flags & 0x02) else None
    return (bool(flags & 0x01), err, cpos, None)

  if len(data) >= 5:                 # 旧格式：arrived | err(4)
    return (data[0] != 0, struct.unpack('>i', data[1:5])[0], None, None)

  return None


def read_pos(axis: str):
  """只读某轴的实时位置（脉冲）；读不到返回 None。"""
  res = query_arrived(axis)
  if isinstance(res, tuple) and len(res) == 4 and isinstance(res[0], bool):
    return res[2]
  return None


def wait_still(axes=('yaw', 'pitch'), stable=2, timeout=5.0, poll=0.03,
               on_tick=None):
  """等到指定轴的位置连续 stable 次不再变化（默认两轴都真正停稳）。

  用于串行扫描：保证上一步完全停下再发下一步，避免两轴看起来“一起动”。
  on_tick: 等待期间周期性回调（主线程刷预览，避免窗口未响应）。
  返回 True=已停稳，False=超时（此时不建议继续发命令）。
  """
  prev = {}
  same = {a: 0 for a in axes}
  fails = 0
  t0 = time.time()

  while time.time() - t0 < timeout:
    if on_tick is not None:
      try:
        on_tick()
      except Exception:      # noqa: BLE001
        pass
    got_any = False
    for a in axes:
      cur = read_pos(a)
      if cur is not None:
        got_any = True
      if cur is not None and prev.get(a) == cur:
        same[a] += 1
      else:
        same[a] = 0
      prev[a] = cur

    # 连续读不到位置（总线/固件忙）时立即退出，避免把固件主循环堵死
    fails = 0 if got_any else fails + 1
    if fails >= 5:
      _log('   !! 连续多次读不到位置，停止等待（检查 CAN / 重新上电）')
      return False

    if all(same[a] >= stable for a in axes):
      return True
    time.sleep(poll)

  return False


def set_speed(rpm=None, acc=None):
  """运行时设置两轴的运动速度/加速度（不写 EEPROM，掉电恢复固件默认）。

  rpm: 电机转速，**支持小数**（如 0.5、1.5）。
       >=1 且为整数时按整数 RPM 下发；否则切到 0.1 RPM 单位（0.1 分辨率）。
  acc: 加速度档位 0~255（0 = 直接启动、无加减速曲线），不给则保持当前值。

  ⚠ 0.1 RPM 依赖驱动器「命令速度值缩小 10 倍」参数（Emm_V5 Y42 才有）；
    如果设完没变慢，说明这颗驱动器不支持该参数。
  ⚠ 速度调很慢后，move() 的 timeout 也要相应加大。
  """
  if rpm is None and acc is None:
    _log('!! 至少给 rpm 或 acc 之一')
    return None

  if rpm is None:
    unit, vel = 0, 0                       # 只改加速度
    text = '速度不变'
  else:
    r = float(rpm)
    if r >= 1.0 and abs(r - round(r)) < 1e-9:
      unit, vel = 0, int(round(r))         # 整数 RPM
      text = f'{vel} RPM'
    else:
      unit, vel = 1, max(1, int(round(r * 10)))
      text = f'{vel / 10:.1f} RPM'

  a = 0xFF if acc is None else (int(acc) & 0xFF)
  data = bytes([unit]) + struct.pack('>H', max(0, min(vel, 65535))) + bytes([a])

  ack = send(build_frame(CMD_SET_MOTION, data))
  if ack:
    describe(ack)
    _log(f'   速度已设为 {text}' + ('' if acc is None else f', acc={a}'))
  else:
    _log('!! 设置速度命令没收到应答')
  return ack


def set_move_mode(mode='velocity'):
  """设置固件的运动方式（两轴共用）。

  'velocity'（默认）：速度模式 + 位置反馈闭环——固件自己读 CPOS，
                      到窗口就停、方向偏了自动反向，不依赖驱动器位置模式。
  'position'        ：位置模式（发绝对目标，依赖驱动器位置环）。

  注意：位置读取仍然需要驱动器处于**闭环模式**（cpos 才有意义）。
  """
  m = MOVE_MODE_POSITION if str(mode).lower().startswith('p') else MOVE_MODE_VELOCITY
  ack = send(build_frame(CMD_SET_MODE, bytes([m])))
  if ack:
    describe(ack)
    _log(f"   运动方式: {'位置模式' if m == MOVE_MODE_POSITION else '速度模式(默认)'}")
  else:
    _log('!! 设置运动方式命令没收到应答')
  return ack


def listen(seconds=3.0, show_all=True):
  """直接监听串口，把收到的每一帧打印出来（不断发命令，只看）。

  用途：判断 STM32 主循环 / UART 是否还活着。
    - 每秒能看到 0x90 心跳：固件活着、UART TX 正常
    - 什么都收不到：STM32 侧挂了，或 TX 线/COM 口问题
  """
  if ser is None:
    raise RuntimeError('请先 open_port()')

  ser.reset_input_buffer()
  buf = bytearray()
  t0 = time.time()
  print(f'监听 {seconds:.0f}s …')

  while time.time() - t0 < seconds:
    buf += ser.read(ser.in_waiting or 1)
    for cmd, seq, data in parse_all(buf):
      name = {0x90: 'HEARTBEAT', 0x83: 'STATUS', 0x89: 'ARRIVE', 0x8D: 'CLOG',
              0x92: 'CAN_RESET', 0x93: 'SET_MOTION', 0x8A: 'STOP',
              0x81: 'YAW', 0x82: 'PITCH', 0x8E: 'VEL', 0x8F: 'ENCCAL'}.get(cmd, '')
      extra = ''
      if cmd == 0x90 and len(data) >= 3:
        extra = f'  count={data[0]} txFail低8={data[1]} 队列={data[2]}'
      elif show_all:
        extra = f'  data={data.hex(" ")}'
      print(f'  {time.time() - t0:5.1f}s  cmd=0x{cmd:02X}({name}) seq={seq}{extra}')

  return None


def check_can(axis='yaw'):
  """CAN 链路自检：做一次会真正往 CAN 发帧的操作，比较 txFail 前后变化。

  返回 True=发送正常，False=发送失败（总线/接线/驱动器问题），None=串口不通。

  注意：`ackMask` 是粘性标志（收到过一次就一直是 1），不能用来判断“现在通不通”；
  `txFail / errCnt` 是累计值，必须比较**前后差值**。
  """
  info1 = query_status()
  if not info1:
    return None

  query_arrived(axis)          # 会触发固件发 0x36 读位置（一次 CAN 发送）

  info2 = query_status()
  if not info2:
    return None

  d_tx = info2['txFail'] - info1['txFail']
  d_err = info2['errCnt'] - info1['errCnt']
  ok = (d_tx == 0)

  print(f"CAN 自检: txFail +{d_tx}, errCnt +{d_err} -> "
        f"{'正常' if ok else '发送失败'}")
  print(f"  ackMask={info2['ackMask']}")
  if not ok:
    print('  处理：1) 断电重启驱动器  2) 查 CAN_H/CAN_L、两端 120Ω、共地  '
          '3) c.can_reset()（需固件支持 0x12）')
  return ok


def move(axis: str, deg: float, mode='nearest', wait=True, timeout=10.0, poll=0.02,
         settle=0.05, on_tick=None, tol=0):
  """axis: 'yaw' / 'pitch'，deg: 0~360 度

  mode: 'nearest'（就近，最短角度） / 'farthest'（就远，反方向绕一整圈）
  wait=True 时本函数会阻塞，直到驱动器真的到了目标位置。
  settle: 判定到位后再确认位置稳定的时间（秒），避免上一轴还没停稳就发下一轴。
  on_tick: 可选回调，每次轮询时调用一次（用于移动期间刷新预览/处理事件）。
  tol: 到位容差（脉冲）。>0 时“接近目标且位置稳定”也算到位，并在容差内
       主动 stop()——固件在目标附近经常 ±15 脉冲来回蹭，否则会一直等到超时。

  返回: 动作命令的 ACK 列表（send() 的结果），失败返回 None。
  """
  m = 1 if mode == 'farthest' else 0
  cmd = CMD_YAW if axis == 'yaw' else CMD_PITCH
  frame = build_frame(cmd, angle_to_data(deg) + bytes([m]))
  ack = send(frame)
  if not ack:
    _log('!! 没收到应答：检查接线 / 波特率 / STM32 是否在跑协议模式')
    return None
  describe(ack)

  cmd, seq, data = ack[0]
  if data and data[0] != 0:        # 固件拒绝（角度超范围 / CAN 发不出去 …）
    return ack

  if not wait:
    return ack

  # 轮询“到位”状态，直到超时
  t0 = time.time()
  first = True
  last_err = None
  shown = None
  still_cpos = None          # 到位后用于确认位置不再变化
  bad = 0                    # 连续无应答计数
  best_abs_err = None        # 反馈不收敛看门狗：历史最小 |err|
  improve_t = 0.0            # 上次 |err| 改善的时刻
  while time.time() - t0 < timeout:
    if on_tick is not None:
      try:
        on_tick()
      except Exception:      # noqa: BLE001
        pass
    res = query_arrived(axis)

    if res == 'unsupported':
      _log('!! 固件不支持到位查询(0x09)，请先更新 RF_hardware 固件；本次不再等待')
      return ack
    if res is None:
      bad += 1
      if bad >= 10:
        _log(f'   !! {axis} 连续 {bad} 次没应答，停止轮询（固件/CAN 可能卡住）')
        return ack
      time.sleep(poll)
      continue
    bad = 0
    if isinstance(res, tuple) and res[0] == 'err':
      if first:
        _log(f'   {axis} 到位查询失败: {STATUS.get(res[1], hex(res[1]))}')
        first = False
      time.sleep(poll)               # ERR_TIMEOUT / ERR_BUSY：下一轮再问
      continue

    arrived, err, cpos, ack = res
    last_err = err

    # 反馈不收敛看门狗：位置真实可读，但误差长时间不向 0 靠近，
    # 说明电机可能在空转/狂转（方向错、CPOS 换算错、账本漂移）。
    # 连续 2s 没改善就主动急停，绝不让它自己转下去。
    if cpos is not None and err is not None:
      ae = abs(err)
      if best_abs_err is None or ae < best_abs_err - 3:
        best_abs_err = ae
        improve_t = time.time()
      elif ae > 40 and time.time() - improve_t > 2.0:
        _log(f'!! {axis} 位置误差 {err} 脉冲连续 2s 不收敛，主动急停')
        stop()
        return ack

    if (arrived, err, cpos) != shown:          # 只在变化时打印，避免刷屏
      ack_text = ''
      if ack:
        pos_st, en_st = ack
        ack_text = (f" pos=0x{pos_st:02X}({DRIVE_STATUS.get(pos_st, '?')})"
                    f" en=0x{en_st:02X}({DRIVE_STATUS.get(en_st, '?')})")
      _log(f'   {axis}: arrived={int(arrived)} err={err} cpos={cpos}{ack_text}')
      shown = (arrived, err, cpos)
      first = False
    near = bool(tol) and cpos is not None and err is not None and abs(err) <= tol
    if arrived or near:
      if arrived and cpos is None:
        # 固件按运动时长估算到位（CPOS 读不到时的 fallback）：
        # 估算不可靠，电机可能还在转，先主动急停一次再返回。
        _log(f'   ! {axis} 没有真实的实时位置回读，固件按运动时长判定到位，主动急停确认')
        stop()
        return ack
      if cpos is None:
        # CPOS 无效且固件没判到位：电机可能还在转，绝不能提前撒手
        time.sleep(poll)
        continue
      # arrived 时要求完全停住；容差到位时允许 ±3 脉冲的微抖（否则会一直等超时）
      limit = 1 if (arrived and not near) else 3
      if still_cpos is None or abs(cpos - still_cpos) > limit:
        still_cpos = cpos            # 确认真的停住
        time.sleep(poll)
        continue
      time.sleep(settle)             # 额外稳定时间，保证完全停下
      if near and not arrived:
        stop()                       # 容差内但固件未判到位：主动停住，别来回蹭
      return ack
    time.sleep(poll)

  _log(f'!! {axis} 等待到位超时（{timeout:.1f}s）'
       f'，最后状态 err={last_err if last_err is not None else "未知"} 脉冲，自动急停')
  stop()
  return ack


def can_reset():
  """让 STM32 重新初始化 CAN 总线（清错误计数、丢弃挂起的重传）。

  用途：诊断里 txFail 暴涨 / lastError 非 0 / 连急停都回 ERR_MOTOR 时，
       说明总线进入 error-passive、帧无限重传卡死。先试这个，不行就断电重启。
  """
  ack = send(build_frame(CMD_CAN_RESET, bytes([0x00])))
  if ack:
    describe(ack)
  else:
    print('!! 重启 CAN 命令没收到应答')
  return ack


def stop():
  """两轴立即停止（驱动器 Emm_V5 0xFE，固件会重发几次）。"""
  ack = send(build_frame(CMD_STOP, bytes([0x00])))
  if ack:
    describe(ack)
  else:
    print('!! 急停命令没收到应答')
  return ack


def setup_zero(min_angle_deg: float, axis='', store=True):
  """把**当前位置**设为驱动器零点，并打印需要在 Gimbal.h 里填的偏移值。

  用法：手动把云台摆到工作范围的最小角（例如 yaw 摆到 -50°），然后调用：

      setup_zero(-50, axis='yaw')   -> 打印 GIMBAL_YAW_ZERO_OFFSET_X10 = 500
      setup_zero(-20, axis='pitch') -> 打印 GIMBAL_PITCH_ZERO_OFFSET_X10 = 200

  为什么要这么做：这颗驱动器只接受非负绝对目标，零点必须在工作范围一端，
  否则反向运动会被迫绕一整圈。
  """
  ack = set_zero(store=store)
  off = int(round(abs(min_angle_deg) * 10))
  name = f'GIMBAL_{axis.upper()}_ZERO_OFFSET_X10' if axis else 'GIMBAL_*_ZERO_OFFSET_X10'
  print(f'   已把当前位置设为零点；请在 Gimbal.h 里填：')
  print(f'     #define {name}  {off}U      /* {abs(min_angle_deg):.1f}° */')
  return ack


def reset_clog():
  """解除两台驱动器的堵转保护，并重新使能。

  用途：堵转保护生效后，所有位置命令都会被忽略，
       电机看起来“怎么发都不动”。
  """
  ack = send(build_frame(CMD_RESET_CLOG, bytes([0x00])))
  if ack:
    describe(ack)
  else:
    print('!! 解除堵转保护命令没收到应答')
  return ack


def vel_test(axis: str, rpm=30, direction=0, seconds=1.0):
  """让某轴以速度模式转一小会儿（不依赖位置闭环/编码器），用于排查。

  能转 -> 电机、接线、使能都正常，问题在位置闭环/编码器；
  不能转 -> 电机/驱动/接线问题。转完自动 stop()。
  """
  idx = 1 if axis == 'pitch' else 0
  data = bytes([idx, 1 if direction else 0]) + struct.pack('>H', rpm)
  ack = send(build_frame(CMD_VEL_TEST, data))
  if ack:
    describe(ack)
  else:
    print('!! 速度模式命令没收到应答')
    return ack

  time.sleep(seconds)
  stop()
  return ack


def encoder_cal(axis: str, wait=10.0):
  """触发驱动器编码器校准（Emm_V5 0x06 0x45 0x6B）。

  ⚠ 必须先把电机从负载上拆下（空载）！带负载校准会把错误数据写进去。
  校准期间电机会自动正反转，不要断电、不要触碰。

  用途：位置模式下电机不动、实时位置恒为 0（闭环建不起来）时恢复。
  """
  idx = 1 if axis == 'pitch' else 0
  ack = send(build_frame(CMD_ENC_CAL, bytes([idx])))
  if not ack:
    print('!! 编码器校准命令没收到应答')
    return None
  describe(ack)

  print(f'   {axis} 编码器校准中，等 {wait:.0f} 秒（电机可能自动正反转）…')
  time.sleep(wait)

  # 校准完成后重新使能，并读一下位置，确认反馈非 0
  set_enable(True)
  res = query_arrived(axis)
  print(f'   {axis} 校准后查询: {res}')
  return ack


def move_both(deg: float, mode='nearest'):
  """命令字 0x00：两台电机一起动到同一角度

  固件会分别按 yaw / pitch 各自的增量下发位置命令，
  不依赖两台驱动器地址是否相同。mode: 'nearest' / 'farthest'。
  """
  m = 1 if mode == 'farthest' else 0
  ack = send(build_frame(0x00, angle_to_data(deg) + bytes([m])))
  if ack:
    describe(ack)
  else:
    print('!! 没收到应答：检查串口 / STM32 是否在跑协议模式')
  return ack


def can_selftest(timeout=1.0):
  """发 0x04 让固件切到 LOOPBACK 模式自发自收一帧（再自动切回正常模式）

  应答 0x84，STATUS:
    0x00 = 通过：单片机 CAN 外设 / 过滤器 / 中断 / 接收队列都正常
    0x05 = 不通过：问题在单片机侧（PB8/PB9 复用、AFIO 时钟、NVIC 中断）

  用途：区分「固件/单片机」与「外部收发器/接线」问题。
  自检期间约 50ms 电机会暂停响应，属正常现象。
  """
  frames = send(build_frame(0x04, bytes([0x00])), timeout=timeout)
  if not frames:
    print('!! 没收到自检应答：固件是不是还没更新到带 0x04 的版本？')
    return None

  cmd, seq, data = frames[0]
  if cmd != 0x84 or not data:
    print(f'!! 自检应答格式不对: cmd=0x{cmd:02X} len={len(data)}')
    return None

  status = data[0]
  if status == 0x00:
    print('CAN 回环自检: 通过 -> 单片机侧接收链路正常')
    print('   Bus-Off 就是外部问题：查收发器 RXD 是否接到 PB8、共地、CANH/CANL、120Ω')
  else:
    print(f'CAN 回环自检: 失败 (0x{status:02X}) -> 单片机侧接收链路异常')
    print('   查 PB8/PB9 remap、AFIO 时钟、NVIC 中断使能')
  return status


def query_status(timeout=0.5):
  """发 0x03 查询 CAN 诊断计数（固件 Gimbal.c 的 Gimbal_SendStatus）

  应答 0x83，20 字节大端（旧固件为 16 字节）：
    txFail(4) | busOff(4) | errCnt(4) | lastError(4) | ackMask(4)
  ackMask: bit0 = 地址 1(yaw) 回过应答，bit1 = 地址 2(pitch) 回过应答
    -> 若 ackMask 只有 0x01，说明 pitch 驱动器根本没回话
       （多半是它的 ID 还不是 2，或者没上电 / 没在 CAN 模式）
  """
  frames = send(build_frame(0x03, bytes([0x00])), timeout=timeout)
  if not frames:
    print('!! 没收到状态应答：固件可能是旧版本，或串口没通')
    return None

  cmd, seq, data = frames[0]
  if cmd != 0x83 or len(data) not in (16, 20):
    print(f'!! 应答格式不对: cmd=0x{cmd:02X} len={len(data)}')
    return None

  tx_fail, bus_off, err_cnt, last_err = struct.unpack('>IIII', data[:16])

  if len(data) >= 20:
    ack_mask = struct.unpack('>I', data[16:20])[0]
    ack_text = (f'0x{ack_mask:08X}  '
                f'yaw={"在线" if ack_mask & 0x1 else "无应答"}  '
                f'pitch={"在线" if ack_mask & 0x2 else "无应答"}')
  else:
    ack_text = '旧固件无此字段'

  info = {
      'txFail': tx_fail,
      'busOff': bus_off,
      'errCnt': err_cnt,
      'lastError': f'0x{last_err:08X}',
      'ackMask': ack_text,
  }
  print('CAN 诊断:', info)
  return info


# def port_test(func):
#   """装饰器：在函数前后自动 open_port() / ser.close()"""
#   @functools.wraps(func)
#   def wrapper(*args, **kwargs):
#     open_port()
#     try:
#       return func(*args, **kwargs)
#     finally:
#       ser.close()
#   return wrapper


def home(mode=0):
  """触发回零：0=单圈就近，1=单圈方向，2=多圈无限位碰撞，3=多圈有限位开关

  注意：回零是回到驱动器里**已存储的零点**。如果电机本来就在零点附近，
  不会看到任何动作——这是正常的，不是命令没发出去。
  """
  ack = send(build_frame(CMD_HOME, bytes([mode])))
  if ack:
    describe(ack)
  else:
    print('!! 没收到应答')
  return ack


def set_zero(store=True):
  """把当前位置设为零点

  store=True  -> 写入驱动器（掉电保存），装配/标定时做一次就够
  store=False -> 只在本次上电有效
  """
  ack = send(build_frame(CMD_SET_ZERO, bytes([1 if store else 0])))
  if ack:
    describe(ack)
  else:
    print('!! 没收到应答')
  return ack


def set_enable(on: bool):
  """使能/失能两台电机

  on=True  -> 上锁（闭环保持力矩，手拧不动）
  on=False -> 松开（可以自由拨动）
  """
  ack = send(build_frame(CMD_ENABLE, bytes([1 if on else 0])))
  if ack:
    describe(ack)
  else:
    print('!! 没收到应答')
  return ack


def soft_home():
  """软回零：用绝对位置模式回到 0，不依赖驱动器的回零流程（0x9A）

  用途：
    - home(0) 电机不动、但 soft_home() 能动  -> 驱动器拒绝了回零命令
    - 两者都不动                              -> 零点不在原处/被限位挡住
  """
  ack = send(build_frame(CMD_SOFT_HOME, bytes([0x00])))
  if ack:
    describe(ack)
  else:
    print('!! 没收到应答')
  return ack


if __name__ == '__main__':
  # 自测：只验证帧格式和解析，不需要接串口
  print('yaw 90.0°  :', hexs(frame_yaw(90.0, seq=1)))
  print('pitch 45.5°:', hexs(frame_pitch(45.5, seq=1)))

  _buf = bytearray(bytes([HEAD1, HEAD2, 0x81, 0x01, 0x01, 0x00, 0x00, TAIL]))
  describe(parse_all(_buf))

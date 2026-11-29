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
                      )

from configs.hardware_cfg import HardwareConfig as hcfg
PORT, BAUD, TIME_INTERVAL = hcfg.SERIAL_PORT, hcfg.SERIAL_BAUDRATE, hcfg.TIME_INTERVAL


class Gimbal:
  def __init__(self, port, baudrate=115200):
    self._enabled = False
    self._zeroed = False
    self._port = port
    self._baudrate = baudrate
    open_port(port, baudrate)

  def scan_all(self, scan_config):
    yaw_range = scan_config['yaw_range']
    pitch_range = scan_config['pitch_range']
    move('yaw', yaw_range[0])
    move('pitch', pitch_range[0])
    move('yaw', yaw_range[1])
    move('pitch', pitch_range[1])

  def backhome(self):
    home(0)
    self._zeroed = True

  def adjust_posi(self, yaw, pitch):
    r1 = move('yaw', yaw)
    time.sleep(TIME_INTERVAL)
    r2 = move('pitch', pitch)
    return [r1, r2]


if __name__ == '__main__':
  # gimbal = Gimbal('COM4')
  # gimbal.scan_all({
  #     "yaw_range": (-20, 20),
  #     "pitch_range": (-20, 20),
  # })
  from hardware import command as c
  c.open_port('COM4', 115200)

  c.query_status()      # 看 ackMask / txFail / busOff
  c.reset_clog()        # 解除堵转保护 + 重新使能

  for axis in ('yaw', 'pitch'):
    print(f'==== {axis} 位置模式 ====')
    c.move(axis, 20, timeout=3)

  # pitch 在位置模式下不动，单独用速度模式验证「电机/接线」是否正常：
  #   能转 -> 电机和接线没问题，问题在编码器/闭环配置
  #   不能转 -> 电机/驱动器/接线问题
  print('==== pitch 速度模式测试 ====')
  c.vel_test('pitch', rpm=30, seconds=1.0)

  # 速度模式能转、位置模式不动 => 编码器反馈有问题。
  # ⚠ 做这一步前务必把 pitch 电机从云台上拆下来（空载），否则校准会写错数据。
  # c.encoder_cal('pitch')
  # c.move('pitch', 20, timeout=3)

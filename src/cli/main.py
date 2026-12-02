# src/cli/main.py
import argparse
import sys
import threading

from src.inference import run        
from src.utils import transform
from src.hardware.com import Gimbal

gimbal = Gimbal('COM4', yaw_min=-70, pitch_min=-20)      
gimbal.backhome(to_zero_point=False) 


stop = threading.Event()  # 用于停止扫描线程
def scan_digits():

  
  print()
  




"""训练相关参数（数据管线 / 超参 / 学习率调度）。

用法::

    from configs.training_cfg import TrainingConfig

    TrainingConfig.BATCH_SIZE
"""

from __future__ import annotations


class TrainingConfig:
  """训练侧全部参数。"""

  # 训练用数据集："0" = 自动选最新；也可以写具体目录名
  SELECT_IMGSET_ID: str = "0"

  EPOCHS_HEAD: int = 15        # 阶段一：冻结 backbone，只训 head
  EPOCHS_FINETUNE: int = 25    # 阶段二：解冻 backbone，整体微调
  # 8G 显存跑 384 输入：batch 32 约占 1.2GB，64 约占 2.2GB，完全放得下。
  # batch 越大，每个 step 的 Python / 同步开销摊得越薄，GPU 利用率越高。
  BATCH_SIZE: int = 32

  # --------数据管线（GPU 利用率低通常是这里没配好）--------
  # DataLoader 子进程数：0 = 主进程里读图（GPU 会等 CPU，利用率自然低）
  # 每个进程常驻约 0.6~1GB（torch + cv2），16G 内存的机器不要超过 4~6，
  # 否则会和训练主进程 / CUDA 抢内存，表现为主机内存暴涨、GPU 反而空转
  NUM_WORKERS: int = 4
  # 每个 worker 预取的 batch 数：越大越能掩盖读图抖动，但内存线性增长
  PREFETCH_FACTOR: int = 4
  # 锁页内存：配合 .to(non_blocking=True) 做异步 H2D 拷贝（仅 CUDA 有意义）
  PIN_MEMORY: bool = True
  # 混合精度训练（RTX 30 系 Tensor Core 收益明显；显存也更省）
  USE_AMP: bool = True
  # cudnn 自动选最快卷积算法；环境不稳时可能以 “CUDA error” 形式后面才炸，
  # 显存紧张 / 驱动不匹配时可改回 False
  CUDNN_BENCHMARK: bool = True
  # 主进程 torch 运算线程数（0 = 用 torch 默认 = CPU 逻辑核数）
  # 经验值：TORCH_NUM_THREADS + NUM_WORKERS ≈ 物理核数
  TORCH_NUM_THREADS: int = 28
  # 每个 DataLoader worker 内部线程数（读图 / Resize 不需要多线程）
  WORKER_TORCH_THREADS: int = 1

  TRAININGSET_RATIO: float = 0.8

  # --------三路联合监督的权重--------
  # "uncertainty"：可学习的不确定性加权（Kendall & Gal）
  #   L = Σ 0.5*exp(-s_i)*L_i + 0.5*s_i，s_i = log σ_i²，随模型一起训练
  # "fixed"      ：按 LOSS_WEIGHTS 固定加权（即旧行为，只是权重可配）
  LOSS_WEIGHT_MODE: str = "uncertainty"
  # fixed 模式的三路权重 (heatmap, offset, classification)
  LOSS_WEIGHTS: tuple[float, float, float] = (1.0, 1.0, 0.5)
  # uncertainty 模式的 log σ² 初值：0 = σ=1，等价于按原始量级相加
  LOSS_LOGVAR_INIT: float = 0.0
  # 有效权重 exp(-s) 的上下限：cls 的原始量级比 hm 小 2 个数量级，
  # 不限幅时它会被自动抬到几百倍，可能反过来干扰 heatmap 的共享特征
  LOSS_WEIGHT_CLAMP: tuple[float, float] = (0.05, 10.0)
  # 各分量 loss 的 EMA 系数（只用于日志 / 记录，不参与反传）
  LOSS_EMA_BETA: float = 0.98

  # --------训练超参--------
  DROPOUT: float = 0.3              # head 里的 Dropout2d 概率（0 表示不加）
  EARLY_STOPPING_PATIENCE: int = 4  # 连续多少轮监控指标没变好就停
  LR_HEAD: float = 5e-4             # 阶段一：冻结 backbone，只训 head
  LR_FINETUNE: float = 6e-5         # 阶段二：解冻 backbone（必须比阶段一小）

  # 每个 epoch 在验证集上跑一次：best 权重 / 早停 / 调度器全部以 val loss 为准
  # （训练 loss 受 Dropout2d 和 BN batch 统计影响，跟泛化能力不是一回事）
  VALIDATE_EVERY_EPOCH: bool = True
  # 每隔多少轮跑一次验证（1 = 每轮；>1 时只在验证轮更新 best / 早停 / 降 lr）
  VAL_INTERVAL: int = 1

  # 验证监控指标（best / 早停 / 降 lr 用它）：
  #   "hm"       = 未加权 heatmap loss（推荐，跨轮可比）
  #   "sum"      = 三路未加权 loss 之和
  #   "weighted" = 加权总 loss（含 0.5*Σlogσ²，权重一变 total 就变，不适合比较）
  VAL_MONITOR: str = "hm"
  # GT 峰值统计窗口（奇数）：取 GT 中心格周围 window×window 的最大值，
  # 与推理端 3x3 maxpool NMS 一致；避免中心量化错一格时峰值被压到 ~0.3
  HM_PEAK_WINDOW: int = 3

  # 训练记录（每轮 train / val 指标）写到 dataset/log/train/<uuid>.json
  SAVE_TRAIN_LOG: bool = True
  # 交互终端里用 rich 实时表格展示每轮指标（重定向 / pytest 捕获时自动关闭）
  RICH_DISPLAY: bool = True

  # ReduceLROnPlateau：val loss 连续 LR_PLATEAU_PATIENCE 轮没变好就乘 LR_PLATEAU_FACTOR
  LR_PLATEAU_FACTOR: float = 0.5
  LR_PLATEAU_PATIENCE: int = 2
  LR_MIN: float = 1e-6              # 降 lr 的下限

  # 输入尺寸 (高, 宽)：**唯一真源**。
  # 训练（DigitDataset）/ 推理（Inferer）/ 摄像头（CameraDetector）/ 评估全部读这里，
  # 改这一处就整体切换；不要在各模块里写死 384 或 640。
  # 384 推荐（算力与内存友好）；试 640 时把这里改成 (640, 640)，
  # 并把 BATCH_SIZE / NUM_WORKERS 按注释推荐值调低即可。
  IMG_SIZE: tuple[int, int] = (640, 640)

  # 特征图下采样倍数（head 工作在 stride 上）：
  #   4 = 384 输入 -> 96x96 特征图（定位更细，head 算力约 x4）← 默认
  #   8 = 384 输入 -> 48x48 特征图（旧行为）
  # 只影响 build_target 的格子数；解码端是尺寸无关的，不用改。
  FEAT_STRIDE: int = 4

  # 高斯标签半径（**格数**，不是像素）。像素宽度 = HM_RADIUS * FEAT_STRIDE，
  # 维持在 4~8px 就够，目的是给「中心格量化误差」留一点容忍：
  #   stride 4（96x96 特征图）-> 1（约 4px）← 默认
  #   stride 8（48x48 特征图）-> 2（旧行为，约 16px）
  # 取太大：软标签那圈值会把笔画本身「摊平」，max 值上不去
  # （stride 4 还用 2 时 GT 峰值只有 0.72~0.78，heatmap loss 也翻倍）；
  # 取太小：量化误差完全压在 reg 头上，中心定位会抖。
  # strike 4 & 96和640分辨率 -> radius 2
  HM_RADIUS: int = 2
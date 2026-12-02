from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if TYPE_CHECKING:            # 仅供类型检查：运行时不导入（worker 里也不要加载 torch）
  import torch
  from src.training.train import Trainer

# 本模块会被 DataLoader 的 spawn worker 以 __main__ / __mp_main__ 方式 import。
# 顶层只保留标准库：torch / torchvision / configs / model 全部延迟到函数内部。
# 否则每个 worker 都会加载一整套 torchvision + ResNet，常驻内存接近 1GB/进程，
# NUM_WORKERS=10 时光 worker 就要 9~10GB，直接把 16G 内存吃爆（GPU 反而空转）。


def get_device() -> str:
  """只在主进程里调用。worker 里不要碰 CUDA（每个进程各建 context 会吃显存）。"""
  import torch
  return "cuda" if torch.cuda.is_available() else "cpu"


def _worker_init(_worker_id: int) -> None:
  """限制 worker 内部线程数，避免和主进程 / 其他 worker 抢 CPU 核"""
  import torch
  from configs.training_cfg import TrainingConfig

  torch.set_num_threads(max(1, int(TrainingConfig.WORKER_TORCH_THREADS)))
  try:                       # OpenCV 也会自己开线程池
    import cv2
    cv2.setNumThreads(0)
  except Exception:
    pass


def build_loaders(batch_size: int | None = None,
                  num_workers: int | None = None) -> tuple:
  """构造训练 / 验证 DataLoader

  关键在 `num_workers` / `pin_memory` / `prefetch_factor`：
  不配子进程时读图、Resize、Normalize 全在主进程里串行做，GPU 每个 batch
  都要等 CPU 喂数据（表现为 CPU 90%、GPU 20%、显存用不满）。
  """
  import torch
  from torch.utils.data import DataLoader

  from configs.path import PathConfig
  from configs.training_cfg import TrainingConfig as tc
  from src.training.dataset import DigitDataset, collate_fn

  batch_size = tc.BATCH_SIZE if batch_size is None else int(batch_size)
  num_workers = tc.NUM_WORKERS if num_workers is None else int(num_workers)
  num_workers = max(0, num_workers)

  pin = bool(tc.PIN_MEMORY and torch.cuda.is_available())
  prefetch = int(tc.PREFETCH_FACTOR)
  if num_workers > 0:
    # 排队上限保护：float32 张量 = batch*3*H*W*4 字节（H/W 取 TrainingConfig.IMG_SIZE）。
    # workers * prefetch 个队列 + pinned 拷贝会吃掉 1~3GB，这里给到 ~3GB 预算，
    # 保证 NUM_WORKERS=10 时 PREFETCH_FACTOR=2 不会被默默压成 1。
    # 注意这里必须读 IMG_SIZE 而不是写死 384，否则切 640 会低估 2.8 倍内存。
    img_h, img_w = (int(v) for v in tc.IMG_SIZE)
    per_batch = batch_size * 3 * img_h * img_w * 4
    budget = max(1, int(3.0e9 // max(per_batch, 1)))
    prefetch = max(1, min(prefetch, budget // num_workers))
  common = dict(
      num_workers=num_workers,
      pin_memory=pin,
      prefetch_factor=prefetch if num_workers > 0 else None,
      persistent_workers=num_workers > 0,   # 不每个 epoch 重新拉起子进程
      worker_init_fn=_worker_init if num_workers > 0 else None,
  )

  # 优先用 `src/training/split.py` 产出的分层文件：train / val 的面积分布严格一致；
  # 没有 split 文件时退回旧行为（按 TRAININGSET_RATIO 取前 80% / 后 20%）。
  img_dir = PathConfig.SELECT_IMGSET
  train_json = Path(img_dir) / "train.json"
  val_json = Path(img_dir) / "val.json"
  if train_json.exists() and val_json.exists():
    ds = DigitDataset(train_json, img_dir, 1.0)
    ds_test = DigitDataset(val_json, img_dir, 1.0)
    split_source = f"{train_json.name} + {val_json.name}"
  else:
    ds = DigitDataset(PathConfig.DATASET_LABEL_JSON, img_dir,
                      tc.TRAININGSET_RATIO)
    ds_test = DigitDataset(PathConfig.DATASET_LABEL_JSON, img_dir,
                           tc.TRAININGSET_RATIO, mode="testing")
    split_source = f"ratio={tc.TRAININGSET_RATIO:g}"
  # 供 CLI 打印，不影响 DataLoader
  ds.split_source = split_source

  dl = DataLoader(ds, batch_size=batch_size, shuffle=True,
                  collate_fn=collate_fn, **common)
  dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                       collate_fn=collate_fn, **common)
  return ds, dl, ds_test, dl_test

def build_opt(model: "torch.nn.Module", lr: float | None = None
              ) -> "torch.optim.Optimizer":
  """按当前 requires_grad 重建优化器

  必须重建：Adam 只为「有梯度」的参数建 state，
  冻结/解冻后旧 optimizer 的 param_group 已经不合适了。
  """
  import torch
  from configs.training_cfg import TrainingConfig as tc

  lr = tc.LR_HEAD if lr is None else float(lr)
  params = [p for p in model.parameters() if p.requires_grad]
  return torch.optim.Adam(params, lr=lr)


def make_trainer(epochs: int, ckpt_path: str | Path, dev: str,
                 records_path: str | Path | None = None,
                 val_interval: int = 1,
                 extra_meta: dict | None = None) -> "Trainer":
  """每阶段一个 Trainer（每 val_interval 轮验证一次，结果逐轮写 JSON）

  Args:
      extra_meta: 额外写进权重旁边 `ckpt_<uuid>.json` 的信息
          （训练 / 预处理配置快照、阶段名等）；None 表示只写 Trainer 自身字段。
  """
  from configs.training_cfg import TrainingConfig as tc
  from src.training.train import Trainer

  return Trainer(epochs=epochs, device=dev,
                 early_stopping_patience=tc.EARLY_STOPPING_PATIENCE,
                 ckpt_path=ckpt_path, use_amp=tc.USE_AMP,
                 cudnn_benchmark=tc.CUDNN_BENCHMARK,
                 val_interval=val_interval, records_path=records_path,
                 extra_meta=extra_meta)


def make_scheduler(opt: "torch.optim.Optimizer"
                   ) -> "torch.optim.lr_scheduler.ReduceLROnPlateau":
  """ReduceLROnPlateau：val loss 停滞时按 factor 降 lr

    与 CosineAnnealingLR 的区别：不再按固定轮数把 lr 退到 0，
    而是“不见好才降”，所以训练中后期的 loss 平台不再被学习率结构性地造成。
  """
  import torch
  from configs.training_cfg import TrainingConfig as tc

  return torch.optim.lr_scheduler.ReduceLROnPlateau(
      opt, mode="min", factor=float(tc.LR_PLATEAU_FACTOR),
      patience=int(tc.LR_PLATEAU_PATIENCE), min_lr=float(tc.LR_MIN))


def build_run_meta(stage: str, n_train: int, n_val: int) -> dict:
  """拼出「这份权重是怎么训出来的」快照，供 Trainer 写到 `ckpt_<uuid>.json`。

  Args:
      stage: 阶段名（`head` / `finetune`），同一份 ckpt 会被两个阶段依次覆写。
      n_train: 训练集样本数。
      n_val: 验证集样本数。

  Returns:
      可直接 JSON 序列化的字典。
  """
  from configs.path import PathConfig
  from configs.preprocess_cfg import PreprocessConfig
  from configs.training_cfg import TrainingConfig
  from src.utils.config_tools import configs_snapshot

  meta = configs_snapshot(training_config=TrainingConfig,
                          preprocess_config=PreprocessConfig)
  meta["stage"] = stage
  meta["dataset"] = {
      "dir": str(PathConfig.SELECT_IMGSET),
      "name": PathConfig.SELECT_IMGSET.name,
      "labels": str(PathConfig.DATASET_LABEL_JSON),
      "n_train": int(n_train),
      "n_val": int(n_val),
  }
  # 预处理参数是「当前 configs/preprocess_cfg.py 的值」，不一定等于该数据集
  # 生成时的值；实际生成参数以 labels.json 里的记录为准，这里只作为参考
  meta["note"] = ("training_config / preprocess_config 取自当前 configs/*.py；"
                  "preprocess_config 不一定等于该数据集生成时的参数。")
  return meta


def main() -> None:
  import torch

  from configs.log import LogConfig
  from configs.path import PathConfig
  from configs.training_cfg import TrainingConfig as tc
  from src.training.model import CenterNetDigit
  from src.utils.logging_tools import setup_logging

  # 控制台输出的格式 / 级别统一在这里配置（src 模块内部只发 logger）
  setup_logging()

  from rich.console import Console
  console = Console(highlight=False)

  # torch 默认按逻辑核数开线程（这台机器是 14），会和 DataLoader 抢 CPU
  if tc.TORCH_NUM_THREADS:
    torch.set_num_threads(int(tc.TORCH_NUM_THREADS))
  dev = get_device()
  # DataLoader 必须在 main 里构造（Windows spawn 会 import 本模块）
  ds, dl, ds_test, dl_test = build_loaders()
  model = CenterNetDigit(num_classes=10, dropout=tc.DROPOUT)
  ckpt_path = PathConfig.MODELS_DIR / f"ckpt_{LogConfig.UUID}.pt"

  console.print(f"[bold]设备[/] {dev} | workers=[cyan]{tc.NUM_WORKERS}[/] | "
                f"batch=[cyan]{tc.BATCH_SIZE}[/] | amp={tc.USE_AMP} | "
                f"threads={torch.get_num_threads()}")
  console.print(f"[bold]数据集[/] {PathConfig.SELECT_IMGSET}"
                f"（{getattr(ds, 'split_source', f'ratio={tc.TRAININGSET_RATIO:g}')}）"
                f" | [cyan]{len(ds)}[/] + [cyan]{len(ds_test)}[/] = "
                f"[cyan]{len(ds) + len(ds_test)}[/] 张")

  # 验证集：每 VAL_INTERVAL 轮跑一次（best / 早停 / 降 lr **只**看它）
  val_dl = dl_test if tc.VALIDATE_EVERY_EPOCH else None
  if val_dl is None:
    console.print("[yellow]警告：VALIDATE_EVERY_EPOCH=False，"
                  "本次训练不会选 best / 不会早停 / 不降 lr[/]")
  # 训练记录 JSON：两阶段各一份，逐轮追加写盘（dataset/log/train/）
  train_log_dir = PathConfig.LOG_DIR / "train"
  head_record = (train_log_dir / f"train_{LogConfig.UUID}_head.json"
                 if tc.SAVE_TRAIN_LOG else None)
  finetune_record = (train_log_dir / f"train_{LogConfig.UUID}_finetune.json"
                     if tc.SAVE_TRAIN_LOG else None)
  if head_record is not None:
    console.print(f"[bold]训练记录[/] {train_log_dir}\\train_{LogConfig.UUID}_*.json")
  console.print(f"[bold]权重快照[/] {ckpt_path.with_suffix('.json')}")
  console.print(f"[bold]rich 表格[/] {'on' if tc.RICH_DISPLAY else 'off'}"
                "（重定向输出时自动退回日志）")

  # 阶段一：冻结 backbone，只训三个 head（学习率可以大一点，轮数少一些）
  opt = build_opt(model, tc.LR_HEAD)
  sched = make_scheduler(opt)
  make_trainer(tc.EPOCHS_HEAD, ckpt_path, dev,
               records_path=head_record,
               val_interval=tc.VAL_INTERVAL,
               extra_meta=build_run_meta("head", len(ds), len(ds_test))).train(
      model, dl, opt, sched, freeze_backbone=True, val_dataloader=val_dl)

  # 阶段二：解冻 backbone 整体微调（学习率降一个量级，轮数多一些）
  trainer = make_trainer(tc.EPOCHS_FINETUNE, ckpt_path, dev,
                         records_path=finetune_record,
                         val_interval=tc.VAL_INTERVAL,
                         extra_meta=build_run_meta("finetune", len(ds),
                                                   len(ds_test)))
  trainer.unfreeze_backbone(model)
  opt = build_opt(model, tc.LR_FINETUNE)
  sched = make_scheduler(opt)
  trainer.train(model, dl, opt, sched, freeze_backbone=False,
                val_dataloader=val_dl)

  # 两阶段都训完后，ckpt_path 里是「阶段二中 val loss 最好的一轮」
  trainer.evaluate(model, dl_test)


if __name__ == "__main__":
  from configs.path import PathConfig
  from configs.training_cfg import TrainingConfig as tc
  from src.training.model import CenterNetDigit

  # model = CenterNetDigit(num_classes=10, dropout=tc.DROPOUT)
  # ds, dl, ds_test, dl_test = build_loaders()
  # trainer = make_trainer(tc.EPOCHS_FINETUNE, SELECT_MODEL, get_device())
  # trainer.evaluate(model, dl_test)
  main()

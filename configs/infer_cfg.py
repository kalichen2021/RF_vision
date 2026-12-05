

"""推理 / 权重选择配置。"""

from __future__ import annotations


class InferConfig:
  """推理侧参数。

  `SELECT_MODEL_ID` 的取值：

  - `"0"`：自动取 `models/` 下最新的 `ckpt_*.pt`；
  - 具体文件名：直接使用该权重。
  """

  # "0" = 自动取 models/ 下最新的 ckpt_*.pt；也可以写死具体文件名。
  # 注意：写死旧权重会出现「权重按 feat_stride=8 训练、当前模型是 4」的结构不匹配；
  # 换结构后第一时间把它改回 "0"（或指向新结构的权重）。
  # SELECT_MODEL_ID: str = "ckpt_20261129_140020_970.pt"
  # SELECT_MODEL_ID: str = "ckpt_20261129_103206_520.pt"
  SELECT_MODEL_ID: str = "0"
  
  # 推理时是否先居中裁成正方形再缩放（False = 直接拉伸，会把画面压扁）
  CROP_SQUARE: bool = True
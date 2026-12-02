"""按「数字四边形面积」分层划分训练集 / 验证集。

直接按前 80% / 后 20% 切分会出问题：`labels.json` 的样本是按生成顺序排列的
（环境图轮转 + 随机切分），面积大小并不均匀，前后两段很容易一个偏大一个偏小。
这里先按每个样本的数字四边形平均面积做**分位数分层**，再在每层内部随机分配，
保证训练 / 验证两边的面积分布（p10 / p50 / p90、最大最小值）基本一致。

用法::

    conda activate NNVN
    python -m src.training.split                       # 默认 SELECT_IMGSET 的 labels.json
    python -m src.training.split path/to/labels.json --ratio 0.8 --bins 10 --seed 42
    python -m src.training.split --no-save             # 只打印分布，不写文件

产物（与 labels.json 同目录）::

    train.json   {"count": n, "samples": [...]}
    val.json     {"count": m, "samples": [...]}
    test.json    {"count": k, "samples": [...]}   # 传 --test-ratio 时才会写

三份数据的「数字四边形面积」同分布：先按面积分位数分层，再在每层内部按比例
随机拆分，所以 train / val / test 的面积分位数（p10 / p50 / p90）基本一致。

`DigitDataset` 可以直接把 `json_path` 指到这些文件上。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------- 基础统计

def _quad_area(quad: Sequence[Sequence[float]]) -> float:
  """四边形面积（鞋带公式，取绝对值）"""
  p = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
  x, y = p[:, 0], p[:, 1]
  return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def sample_area(sample: dict[str, Any]) -> float:
  """样本的数字四边形平均面积（没有数字时返回 0）。

  用「平均」而不是「总和」：样本内数字个数差别很大，总和会被个数带偏，
  分层时会把「数字多的小样本」和「数字少的大样本」混在一起。

  Args:
      sample: ``labels.json`` 里的一条样本记录。

  Returns:
      平均面积（像素²）；没有数字时为 0.0。
  """
  objects = sample.get("objects") or []
  areas = [_quad_area(o["quad"]) for o in objects if o.get("quad")]
  return float(np.mean(areas)) if areas else 0.0


def area_percentiles(samples: Iterable[dict[str, Any]],
                     qs: Sequence[float] = (0, 10, 50, 90, 100)
                     ) -> dict[str, float]:
  """一批样本的面积分位数（只统计有数字的样本）。

  Args:
      samples: 样本记录序列。
      qs: 需要计算的分位点（百分位）。

  Returns:
      ``{"p0": ..., "p50": ...}``；没有可用样本时返回空 dict。
  """
  areas = np.asarray([sample_area(s) for s in samples if s.get("objects")],
                     dtype=np.float64)
  if areas.size == 0:
    return {}
  return {f"p{q}": float(np.percentile(areas, q)) for q in qs}


# ---------------------------------------------------------------- 分层划分

def _allocate_counts(n: int, ratios: np.ndarray) -> list[int]:
  """把 `n` 条样本按 `ratios` 分配给各份（最大余数法，保证总和 = n）。

  Args:
      n: 待分配的样本数。
      ratios: 已归一化的比例数组（和为 1）。

  Returns:
      与 `ratios` 等长的整数配额列表，总和等于 `n`。
  """
  raw = np.asarray(ratios, dtype=np.float64) * n
  base = np.floor(raw).astype(int)
  short = int(n - int(base.sum()))
  if short > 0:
    # 余数大的先补 1，保证「份数多、样本少」时也不会挤在同一份里
    order = np.argsort(-(raw - base), kind="stable")
    for i in order[:short]:
      base[i] += 1
  return [int(v) for v in base]


def _move_to_fill(parts: list[list[int]], rng: random.Random) -> None:
  """保证每一份都非空：从当前最大的份里挪一条给空份（就地修改）。"""
  total = sum(len(p) for p in parts)
  if total < len(parts):
    return
  for i, part in enumerate(parts):
    if part:
      continue
    donor = max(range(len(parts)), key=lambda k: len(parts[k]))
    if len(parts[donor]) <= 1:
      continue
    parts[i].append(parts[donor].pop(rng.randrange(len(parts[donor]))))


def stratified_split_multi(samples: Sequence[dict],
                           ratios: Sequence[float],
                           bins: int = 8, seed: int | None = None
                           ) -> list[list[int]]:
  """按数字四边形面积分层，把样本拆成任意多份（返回各份下标列表）。

  做法与 :func:`stratified_split` 相同：面积取 `log1p` 后按分位数切成 `bins` 层，
  每层内部洗牌并按 `ratios` 分配。因为每层都按同一组比例拆分，各份的面积分布
  天然对齐——这正是「验证集 / 测试集同分布」的关键。

  Args:
      samples: 样本记录列表（`labels.json` 的 `samples`）。
      ratios: 各份的目标比例（正值，内部会归一化，如 `(0.8, 0.1, 0.1)`）。
      bins: 分位层层数（样本很少时自动减少）。
      seed: 随机种子；相同种子结果可复现。

  Returns:
      list[list[int]]: 与 `ratios` 等长的下标列表。

  Raises:
      ValueError: 比例非法，或样本数少于份数。
  """
  n = len(samples)
  parts_ratio = np.asarray([float(r) for r in ratios], dtype=np.float64)
  if parts_ratio.ndim != 1 or parts_ratio.size < 2:
    raise ValueError(f"ratios 至少要有两份，收到 {ratios!r}")
  if not np.all(np.isfinite(parts_ratio)) or np.any(parts_ratio <= 0.0):
    raise ValueError(f"ratios 必须全为正数，收到 {ratios!r}")
  if n < parts_ratio.size:
    raise ValueError(
        f"样本太少（{n} 条），不足以拆成 {parts_ratio.size} 份")
  parts_ratio = parts_ratio / parts_ratio.sum()

  rng = random.Random(seed)
  areas = np.asarray([sample_area(s) for s in samples], dtype=np.float64)

  # 分层依据：log1p 面积（0 面积样本落进第一层）
  values = np.log1p(areas)
  n_bins = max(1, min(int(bins), n))
  edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
  if edges.size <= 1:                       # 所有面积相同：退化成一次随机切分
    strata = [list(range(n))]
  else:
    labels = np.clip(np.digitize(values, edges[1:-1]), 0, edges.size - 2)
    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels.tolist()):
      groups.setdefault(int(lab), []).append(idx)
    strata = [groups[k] for k in sorted(groups)]

  parts: list[list[int]] = [[] for _ in parts_ratio]
  for group in strata:
    rng.shuffle(group)
    counts = _allocate_counts(len(group), parts_ratio)
    start = 0
    for part, count in zip(parts, counts):
      part.extend(group[start:start + count])
      start += count

  # 某层只有 1 条时可能全进同一份：从最大的份里挪样本补空，再各自洗牌
  _move_to_fill(parts, rng)
  for part in parts:
    rng.shuffle(part)
  return parts


def stratified_split(samples: Sequence[dict], ratio: float = 0.8,
                     bins: int = 8, seed: int | None = None
                     ) -> tuple[list[int], list[int]]:
  """按数字四边形面积分层划分，返回 (训练集下标, 验证集下标)

  实现：把面积取 `log1p` 后按分位数切成 `bins` 层（面积跨几个数量级，
  直接等宽分箱会让绝大多数样本挤在一层）；每层内部洗牌后按 `ratio` 切分。

  Args:
      samples: 样本记录列表（`labels.json` 的 `samples`）
      ratio: 训练集比例，0 < ratio < 1
      bins: 分位层层数（样本很少时自动减少）
      seed: 随机种子；相同种子结果可复现

  Returns:
      tuple[list[int], list[int]]: (train 下标, val 下标)，两边的面积分布接近
  """
  ratio = float(ratio)
  if not 0.0 < ratio < 1.0:
    raise ValueError(f"ratio 应在 (0, 1) 内，收到 {ratio}")
  if len(samples) < 2:
    raise ValueError(f"样本太少（{len(samples)} 条），无法划分训练 / 验证集")

  parts = stratified_split_multi(samples, (ratio, 1.0 - ratio),
                                 bins=bins, seed=seed)
  return parts[0], parts[1]


def train_val_test_split(samples: Sequence[dict], val_ratio: float = 0.1,
                         test_ratio: float = 0.1, bins: int = 8,
                         seed: int | None = None
                         ) -> tuple[list[int], list[int], list[int]]:
  """按数字四边形面积分层，切成 (train, val, test) 三份下标。

  每一层都按 `(1 - val_ratio - test_ratio, val_ratio, test_ratio)` 拆分，
  所以验证集与测试集的面积分布一致，也同训练集一致。

  Args:
      samples: 样本记录列表。
      val_ratio: 验证集比例（0 < val_ratio < 1）。
      test_ratio: 测试集比例（0 < test_ratio < 1）。
      bins: 分位层层数。
      seed: 随机种子。

  Returns:
      tuple[list[int], list[int], list[int]]: (train, val, test) 下标。

  Raises:
      ValueError: 比例非法（非正 / 和 >= 1）。
  """
  val_ratio, test_ratio = float(val_ratio), float(test_ratio)
  if not 0.0 < val_ratio < 1.0:
    raise ValueError(f"val_ratio 应在 (0, 1) 内，收到 {val_ratio}")
  if not 0.0 < test_ratio < 1.0:
    raise ValueError(f"test_ratio 应在 (0, 1) 内，收到 {test_ratio}")
  train_ratio = 1.0 - val_ratio - test_ratio
  if train_ratio <= 0.0:
    raise ValueError(
        f"val_ratio + test_ratio 必须 < 1，收到 {val_ratio} + {test_ratio}")

  parts = stratified_split_multi(
      samples, (train_ratio, val_ratio, test_ratio), bins=bins, seed=seed)
  return parts[0], parts[1], parts[2]


# ---------------------------------------------------------------- 落盘

def split_dataset(labels: str | Path | dict, ratio: float = 0.8, bins: int = 8,
                  seed: int | None = None,
                  test_ratio: float | None = None
                  ) -> dict[str, list[dict]]:
  """读标签并返回划分结果（样本字典列表）。

  Args:
      labels: `labels.json` 路径或已加载的 dict。
      ratio: 训练集比例。
      bins: 面积分位层层数。
      seed: 随机种子。
      test_ratio: 测试集比例；None 时只切 `train` / `val`（向后兼容），
          给出时返回 `train` / `val` / `test` 三份，`val = 1 - ratio - test_ratio`。

  Returns:
      `{"train": [...], "val": [...]}` 或 `{"train": [...], "val": [...], "test": [...]}`。
  """
  if isinstance(labels, dict):
    data = labels
  else:
    data = json.loads(Path(labels).read_text(encoding="utf-8"))
  samples = data.get("samples", []) if isinstance(data, dict) else list(data)

  if test_ratio is None:
    train_idx, val_idx = stratified_split(samples, ratio=ratio, bins=bins,
                                          seed=seed)
    return {"train": [samples[i] for i in train_idx],
            "val": [samples[i] for i in val_idx]}

  test_ratio = float(test_ratio)
  val_ratio = 1.0 - float(ratio) - test_ratio
  if val_ratio <= 0.0:
    raise ValueError(
        f"ratio + test_ratio 必须 < 1，收到 {ratio} + {test_ratio}")
  train_idx, val_idx, test_idx = train_val_test_split(
      samples, val_ratio=val_ratio, test_ratio=test_ratio, bins=bins, seed=seed)
  return {"train": [samples[i] for i in train_idx],
          "val": [samples[i] for i in val_idx],
          "test": [samples[i] for i in test_idx]}


def save_splits(splits: dict[str, list[dict]], out_dir: str | Path,
                names: Sequence[str] | None = None) -> dict[str, Path]:
  """把划分结果写成 `<name>.json`（缺省名取 splits 的键），返回路径。

  Args:
      splits: `{"train": [...], "val": [...], ("test": [...])}`。
      out_dir: 输出目录。
      names: 与 `splits` 各键对应的文件名（不含扩展名）；None 表示直接用键名。
          兼容旧写法 `("train", "val")`。

  Returns:
      `{键: 路径}`。
  """
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  keys = list(splits.keys())
  if names is None or len(names) < len(keys):
    names = tuple(keys)
  paths: dict[str, Path] = {}
  for key, name in zip(keys, names):
    path = out_dir / f"{name}.json"
    path.write_text(
        json.dumps({"count": len(splits[key]), "samples": splits[key]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    paths[key] = path
  return paths


def _print_report(splits: dict[str, list[dict]]) -> None:
  """打印各份的样本数 / 数字数 / 面积分位数，便于确认分布是否对齐。"""
  print(f"{'split':<6}{'samples':>9}{'digits':>9}"
        f"{'area p10':>11}{'p50':>10}{'p90':>10}{'max':>10}")
  for key, samples in splits.items():
    digits = sum(len(s.get("objects") or []) for s in samples)
    pct = area_percentiles(samples)
    if pct:
      print(f"{key:<6}{len(samples):>9}{digits:>9}"
            f"{pct['p10']:>11.0f}{pct['p50']:>10.0f}"
            f"{pct['p90']:>10.0f}{pct['p100']:>10.0f}")
    else:
      print(f"{key:<6}{len(samples):>9}{digits:>9}" + f"{'-':>41}")


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="按数字四边形面积分层划分训练/验证/测试集")
  parser.add_argument("labels", nargs="?", default=None,
                      help="labels.json 路径；缺省取 configs.path.DATASET_LABEL_JSON")
  parser.add_argument("--ratio", type=float, default=0.8, help="训练集比例（默认 0.8）")
  parser.add_argument("--test-ratio", type=float, default=0.1,
                      help="测试集比例（默认 0.1；0 表示只切训练/验证）")
  parser.add_argument("--bins", type=int, default=8, help="面积分位层层数（默认 8）")
  parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
  parser.add_argument("-o", "--out-dir", default=None,
                      help="输出目录（默认与 labels.json 同目录）")
  parser.add_argument("--no-save", action="store_true", help="只打印分布，不写文件")
  args = parser.parse_args(argv)

  labels = args.labels
  if labels is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from configs.path import PathConfig
    labels = PathConfig.DATASET_LABEL_JSON
  labels = Path(labels)
  if not labels.exists():
    raise FileNotFoundError(f"找不到标签文件：{labels}")

  test_ratio = float(args.test_ratio)
  splits = split_dataset(labels, ratio=args.ratio, bins=args.bins,
                         seed=args.seed,
                         test_ratio=test_ratio if test_ratio > 0 else None)
  print(f"标签文件: {labels}")
  print(f"分层: ratio={args.ratio} test={max(test_ratio, 0.0)} "
        f"bins={args.bins} seed={args.seed}")
  _print_report(splits)

  if not args.no_save:
    out_dir = Path(args.out_dir) if args.out_dir else labels.parent
    paths = save_splits(splits, out_dir)
    print()
    for key, path in paths.items():
      print(f"已保存: {path}  ({len(splits[key])} 条)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

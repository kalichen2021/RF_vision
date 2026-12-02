"""训练日志的读取、摘要与曲线绘制（数据来自 `dataset/log/train/*.json`）。

日志由 `src/training/train.py::Trainer` 逐轮写盘，结构为::

    {
      "meta":   {"ckpt": ..., "epochs": 15, "lr_init": 1e-3,
                 "optimizer": "Adam", "scheduler": "ReduceLROnPlateau",
                 "amp": true, "trainable_params": ..., "total_params": ...},
      "epochs": [{"epoch": 1, "train": {"loss", "heatmap", "offset", "cls"},
                  "val": {...} | None, "lr": 1e-3,
                  "epoch_time": 126.1, "data_wait": 31.6, "gpu_ratio": 0.749,
                  "is_best": true, "bad_epochs": 0}, ...]
    }

一次训练分两个阶段（`head` → `finetune`），所以绘图接口一律接收**列表**，
按阶段顺序拼成连续的 epoch 轴，并用竖线标出阶段分界。

本模块不打印任何东西：摘要以 dict 返回，控制台输出在 `src/cli/train_plot.py`。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from src.utils.plotting import setup_cjk_font

# 每个阶段的配色：训练实线 + 验证虚线都用这一套颜色
_STAGE_COLORS: tuple[str, ...] = ("#4C78A8", "#F58518", "#54A24B", "#E45756")
# 曲线里的四个 loss 分量：(字段名, 中文标题)
_PARTS: tuple[tuple[str, str], ...] = (
    ("loss", "总 Loss"),
    ("heatmap", "Heatmap"),
    ("offset", "Offset"),
    ("cls", "Classification"),
)


# ---------------------------------------------------------------- 读取

def load_history(path: str | Path) -> dict:
  """读取一份训练记录 JSON。

  Args:
      path: `dataset/log/train/train_<uuid>_<stage>.json`。

  Returns:
      解析后的字典（含 `meta` 与 `epochs` 两个键）。

  Raises:
      FileNotFoundError: 文件不存在。
      ValueError: 结构不对（缺少 `epochs` 列表）。
  """
  p = Path(path)
  if not p.exists():
    raise FileNotFoundError(f"训练记录不存在: {p}")
  with p.open("r", encoding="utf-8") as fp:
    hist = json.load(fp)
  if not isinstance(hist.get("epochs"), list):
    raise ValueError(f"{p} 缺少 epochs 列表，不是训练记录文件")
  return hist


def _num(rec: dict | None, *keys: str) -> float:
  """从嵌套字典里安全取一个 float（缺失 / None 记为 nan）。"""
  cur: Any = rec
  for key in keys:
    if not isinstance(cur, dict):
      return float("nan")
    cur = cur.get(key)
  return float("nan") if cur is None else float(cur)


def stage_series(hist: dict) -> dict[str, np.ndarray]:
  """把一份记录摊平成绘图用的等长数组（缺失值填 nan）。

  Args:
      hist: `load_history` 的返回值。

  Returns:
      键为 `epoch / train_* / val_* / lr / epoch_time / data_wait / gpu_ratio`，
      值均为 `np.ndarray`。
  """
  recs: list[dict] = list(hist.get("epochs") or [])
  names = ("loss", "heatmap", "offset", "cls")
  out: dict[str, np.ndarray] = {
      "epoch": np.array([_num(r, "epoch") for r in recs], dtype=float),
      "lr": np.array([_num(r, "lr") for r in recs], dtype=float),
      "epoch_time": np.array([_num(r, "epoch_time") for r in recs], dtype=float),
      "data_wait": np.array([_num(r, "data_wait") for r in recs], dtype=float),
      "gpu_ratio": np.array([_num(r, "gpu_ratio") for r in recs], dtype=float),
  }
  for n in names:
    out[f"train_{n}"] = np.array([_num(r, "train", n) for r in recs], dtype=float)
    out[f"val_{n}"] = np.array([_num(r, "val", n) for r in recs], dtype=float)
  return out


def history_summary(histories: Sequence[dict],
                    labels: Sequence[str] | None = None) -> list[dict]:
  """汇总每个阶段的训练情况（供 CLI 打印）。

  Args:
      histories: 按训练顺序排列的记录列表。
      labels: 阶段名；None 时用 `阶段1 / 阶段2 …`。

  Returns:
      每个阶段一个 dict，字段见实现（`best_epoch` 为 nan 表示没跑过验证）。
  """
  names = list(labels or [f"阶段{i + 1}" for i in range(len(histories))])
  rows: list[dict] = []
  for name, hist in zip(names, histories):
    s = stage_series(hist)
    meta = hist.get("meta") or {}
    val = s["val_loss"]
    best_idx = int(np.nanargmin(val)) if np.isfinite(val).any() else -1
    total_time = float(np.nansum(s["epoch_time"]))
    data_wait = float(np.nansum(s["data_wait"]))
    patience = int(meta.get("early_stopping_patience") or 0)
    last_bad = int((hist["epochs"][-1].get("bad_epochs") or 0)) if hist["epochs"] else 0
    rows.append({
        "stage": name,
        "ckpt": Path(str(meta.get("ckpt", ""))).name,
        "epochs_planned": int(meta.get("epochs") or 0),
        "epochs_run": len(hist["epochs"]),
        "params": int(meta.get("total_params") or 0),
        "best_epoch": int(s["epoch"][best_idx]) if best_idx >= 0 else float("nan"),
        "best_val": float(val[best_idx]) if best_idx >= 0 else float("nan"),
        "final_train": float(s["train_loss"][-1]) if len(s["train_loss"]) else float("nan"),
        "final_val": float(val[-1]) if len(val) else float("nan"),
        "final_lr": float(s["lr"][-1]) if len(s["lr"]) else float("nan"),
        "total_seconds": total_time,
        "data_wait_ratio": data_wait / total_time if total_time else 0.0,
        "early_stopped": bool(patience) and last_bad >= patience,
    })
  return rows


# ---------------------------------------------------------------- 绘图

def _maybe_log(ax: plt.Axes, values: Sequence[np.ndarray]) -> None:
  """跨度超过两个数量级时用对数纵轴（focal loss 首轮会高出几十倍）。"""
  finite = np.concatenate([v[np.isfinite(v)] for v in values]) if values else None
  if finite is None or finite.size == 0:
    return
  lo, hi = float(np.min(finite)), float(np.max(finite))
  if lo > 0 and hi / lo > 20:
    ax.set_yscale("log")


def plot_history(histories: Sequence[dict],
                 labels: Sequence[str] | None = None,
                 figsize: tuple[float, float] = (18.0, 9.0)) -> Figure:
  """画训练曲线总览（2×4 面板），返回 Figure（不保存、不显示）。

  面板：总 Loss / Heatmap / Offset / Classification / 学习率 /
  单轮耗时与等数据 / GPU 利用率 / 文字摘要。每个阶段用不同颜色，
  训练为实线、验证为虚线，最优验证轮用星标标出。

  Args:
      histories: 按训练顺序排列的记录列表（`load_history` 的返回值）。
      labels: 阶段名（图例用）；None 时用 `阶段1 / 阶段2 …`。
      figsize: 画布尺寸（英寸）。

  Returns:
      matplotlib Figure。
  """
  if not histories:
    raise ValueError("plot_history 至少需要一份训练记录")
  setup_cjk_font()
  names = list(labels or [f"阶段{i + 1}" for i in range(len(histories))])

  fig, axes = plt.subplots(2, 4, figsize=figsize)
  ax_loss, ax_hm, ax_reg, ax_cls = axes[0]
  ax_lr, ax_time, ax_gpu, ax_text = axes[1]

  offset = 0.0
  bounds: list[float] = []
  series: list[dict[str, np.ndarray]] = []
  xs: list[np.ndarray] = []
  for hist in histories:
    s = stage_series(hist)
    x = s["epoch"] + offset
    series.append(s)
    xs.append(x)
    offset = float(x[-1]) if x.size else offset

  for idx, (name, s, x) in enumerate(zip(names, series, xs)):
    color = _STAGE_COLORS[idx % len(_STAGE_COLORS)]
    for ax, key in ((ax_loss, "loss"), (ax_hm, "heatmap"),
                    (ax_reg, "offset"), (ax_cls, "cls")):
      ax.plot(x, s[f"train_{key}"], color=color, lw=1.6,
              label=f"{name} 训练")
      if np.isfinite(s[f"val_{key}"]).any():
        ax.plot(x, s[f"val_{key}"], color=color, lw=1.6, ls="--",
                label=f"{name} 验证")
    # 最优轮星标（只看验证总 loss）
    val = s["val_loss"]
    if np.isfinite(val).any():
      j = int(np.nanargmin(val))
      ax_loss.scatter([x[j]], [val[j]], marker="*", s=140, color=color,
                      edgecolor="black", zorder=5)
    ax_lr.plot(x, s["lr"], color=color, lw=1.6, marker="o", ms=3, label=name)

    # 单轮耗时：计算时间 + 等数据时间堆叠（等数据 = DataLoader 瓶颈）
    wait = np.nan_to_num(s["data_wait"])
    busy = np.maximum(np.nan_to_num(s["epoch_time"]) - wait, 0.0)
    ax_time.bar(x, busy, color=color, alpha=0.55, label=f"{name} 计算")
    ax_time.bar(x, wait, bottom=busy, color="#C44E52", alpha=0.75,
                label=f"{name} 等数据")
    ax_gpu.plot(x, s["gpu_ratio"] * 100.0, color=color, lw=1.6,
                marker="o", ms=3, label=name)

    if x.size:
      bounds.append(float(x[-1]))

  # 阶段分界竖线（画在「两个阶段之间」）
  for b in bounds[:-1]:
    for ax in (ax_loss, ax_hm, ax_reg, ax_cls, ax_lr, ax_time, ax_gpu):
      ax.axvline(b + 0.5, color="#888888", ls=":", lw=1.2)

  for ax, key in ((ax_loss, "loss"), (ax_hm, "heatmap"),
                  (ax_reg, "offset"), (ax_cls, "cls")):
    ax.set_title(dict(_PARTS)[key])
    ax.set_xlabel("epoch（两阶段连续编号）")
    ax.grid(alpha=0.3)
  _maybe_log(ax_loss, [v for s in series for v in (s["train_loss"], s["val_loss"])])
  ax_loss.legend(fontsize=8, frameon=False)

  ax_lr.set_title("学习率（ReduceLROnPlateau）")
  ax_lr.set_xlabel("epoch")
  ax_lr.grid(alpha=0.3)
  lr_all = np.concatenate([s["lr"] for s in series]) if series else np.array([])
  lr_all = lr_all[np.isfinite(lr_all)]
  if lr_all.size and lr_all.max() > 0:
    ax_lr.set_yscale("log")

  ax_time.set_title("单轮耗时（计算 / 等数据）")
  ax_time.set_xlabel("epoch")
  ax_time.set_ylabel("秒")
  ax_time.grid(alpha=0.3, axis="y")

  ax_gpu.set_title("GPU 忙的比例（≈ 1 - 等数据占比）")
  ax_gpu.set_xlabel("epoch")
  ax_gpu.set_ylim(0, 105)
  ax_gpu.axhline(90, color="#C44E52", ls="--", lw=1)
  ax_gpu.grid(alpha=0.3)

  # 文字摘要面板
  rows = history_summary(histories, names)
  lines: list[str] = []
  for r in rows:
    lines.append(f"[{r['stage']}] {r['ckpt'] or '—'}")
    lines.append(f"  轮数        : {r['epochs_run']}/{r['epochs_planned']}"
                 + ("  (早停)" if r["early_stopped"] else ""))
    lines.append(f"  参数量      : {r['params']:,}")
    if np.isfinite(r["best_val"]):
      lines.append(f"  最优轮      : {r['best_epoch']:.0f} "
                   f"(val loss {r['best_val']:.4f})")
    lines.append(f"  末轮        : train {r['final_train']:.4f} / "
                 f"val {r['final_val']:.4f}")
    lines.append(f"  末轮 lr     : {r['final_lr']:.2e}")
    lines.append(f"  总耗时      : {r['total_seconds'] / 60:.1f} min"
                 f"（等数据占 {r['data_wait_ratio'] * 100:.1f}%）")
    lines.append("")
  ax_text.axis("off")
  ax_text.set_title("摘要")
  # 不用 family="monospace"：DejaVu Sans Mono 没有汉字，会出现方块
  ax_text.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
               fontsize=9, transform=ax_text.transAxes)

  ckpts = {Path(str((h.get("meta") or {}).get("ckpt", ""))).name
           for h in histories}
  ckpts.discard("")
  fig.suptitle("训练过程： " + (" → ".join(names))
               + (f"    ckpt: {', '.join(sorted(ckpts))}" if ckpts else ""),
               fontsize=13)
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  return fig


# ---------------------------------------------------------------- 多次训练对比

# 不同 run 的配色（比阶段配色多，便于同时对比多次训练）
_RUN_COLORS: tuple[str, ...] = (
    "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2",
    "#B279A2", "#EECA3B", "#9D755D", "#BAB0AC", "#8C564B",
)
# 超过颜色数后再叠加线型 / 标记，保证 >10 次训练时仍两两可区分
_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")
_RUN_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")


def _run_style(idx: int) -> tuple[str, str, str]:
  """第 idx 次训练对应的 (颜色, 线型, 标记)。"""
  color = _RUN_COLORS[idx % len(_RUN_COLORS)]
  ls = _LINESTYLES[(idx // len(_RUN_COLORS)) % len(_LINESTYLES)]
  mk = _RUN_MARKERS[idx % len(_RUN_MARKERS)]
  return color, ls, mk


def _fmt(v: float) -> str:
  """按量级自适应的小数位（loss 从 7.7 到 0.04 都能看清）。"""
  if not np.isfinite(v):
    return "—"
  a = abs(float(v))
  if a >= 100:
    return f"{v:.0f}"
  if a >= 1:
    return f"{v:.2f}"
  if a >= 0.01:
    return f"{v:.3f}"
  return f"{v:.4f}"


def _last_finite(arr: np.ndarray) -> tuple[int, float]:
  """最后一个有限值的位置与值；没有时返回 `(-1, nan)`。"""
  finite = np.isfinite(arr)
  if not finite.any():
    return -1, float("nan")
  j = int(np.where(finite)[0][-1])
  return j, float(arr[j])


def _add_tail_zoom(ax: plt.Axes,
                   curves: Sequence[tuple[np.ndarray, np.ndarray]],
                   colors: Sequence[str],
                   lss: Sequence[str],
                   best_epochs: Sequence[float] | None = None,
                   frac: float = 0.3,
                   rect: tuple[float, float, float, float] = (0.55, 0.52, 0.42, 0.42),
                   ) -> plt.Axes | None:
  """在 `ax` 右上角嵌一个「末段放大」小图。

  总 loss 前几轮会高出十几倍，直接看全区间时末尾基本叠成一条线；
  嵌图只画后 `frac` 比例的轮次，纵轴按该区间重新缩放，一眼就能分出高下。
  下降型曲线的右上角通常是空的，嵌图不会盖住数据。

  Args:
      ax: 宿主坐标轴。
      curves: 每条曲线的 `(x, y)`（y 中的 nan 会被自动断开）。
      colors: 每条曲线的颜色；`lss`: 线型。
      best_epochs: 需要在小图里画点划线标出的轮次（nan 跳过）。
      frac: 放大的区间占总轮数的比例。
      rect: 小图在宿主坐标系里的 `(x, y, w, h)`。

  Returns:
      小图坐标轴；数据不足 4 轮（没有「尾巴」可放）时返回 None。
  """
  usable = [(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
            for x, y in curves]
  if not usable or max(len(x) for x, _ in usable) < 4:
    return None
  n_tail = max(3, int(round(max(len(x) for x, _ in usable) * frac)))
  x_lo = min(float(x[max(0, len(x) - n_tail)]) for x, _ in usable)
  inset = ax.inset_axes(rect)
  for k, (x, y) in enumerate(usable):
    inset.plot(x, y, color=colors[k], ls=lss[k], lw=1.2)
  tail = np.concatenate([y[x >= x_lo] for x, y in usable])
  tail = tail[np.isfinite(tail)]
  inset.set_xlim(x_lo - 0.4,
                 max(float(x[-1]) for x, _ in usable) + 0.4)
  if tail.size > 1:
    lo, hi = float(np.min(tail)), float(np.max(tail))
    pad = (hi - lo) * 0.15 or max(abs(hi) * 0.05, 1e-6)
    inset.set_ylim(lo - pad, hi + pad)
  for k, e in enumerate(best_epochs or []):
    if np.isfinite(e) and e >= x_lo and k < len(colors):
      inset.axvline(e, color=colors[k], ls="-.", lw=0.7, alpha=0.5)
  inset.set_title(f"末 {n_tail} 轮放大", fontsize=6, pad=2)
  inset.tick_params(labelsize=5, length=2, pad=1)
  inset.grid(alpha=0.25, lw=0.5)
  for sp in inset.spines.values():
    sp.set_linewidth(0.6)
  return inset


def concat_run_series(stages: Sequence[dict]) -> dict[str, np.ndarray]:
  """把一次训练的各阶段（head → finetune）拼成一条连续曲线。

  Args:
      stages: 按训练顺序排列的阶段记录（`load_history` 的返回值）。

  Returns:
      与 :func:`stage_series` 同键的数组，但 epoch 从 1 重新连续编号；
      没有记录时返回空 dict。
  """
  if not stages:
    return {}
  series = [stage_series(h) for h in stages]
  out = {k: np.concatenate([s[k] for s in series]) for k in series[0]}
  # 各阶段的 epoch 都从 1 开始，直接拼会重复；按总轮数重新编号
  out["epoch"] = np.arange(1, out["train_loss"].size + 1, dtype=float)
  return out


def run_summary(stages: Sequence[dict]) -> dict:
  """一次训练（可能含多个阶段）的整体摘要。

  `best_epoch` 用的是**跨阶段连续编号**（head 阶段 2 轮 + finetune 第 1 轮 →
  全局第 3 轮），因为早停选中的就是这一轮，和 `plot_comparison` 的 epoch 轴一致。
  """
  rows = history_summary(stages)
  s = concat_run_series(stages)
  best_val, best_epoch = float("nan"), float("nan")
  if s:
    val = s["val_loss"]
    if np.isfinite(val).any():
      j = int(np.nanargmin(val))
      best_val, best_epoch = float(val[j]), float(s["epoch"][j])
  return {
      "epochs": sum(r["epochs_run"] for r in rows),
      "epochs_planned": sum(r["epochs_planned"] for r in rows),
      "best_val": best_val,
      "best_epoch": best_epoch,
      "final_val": rows[-1]["final_val"] if rows else float("nan"),
      "final_train": rows[-1]["final_train"] if rows else float("nan"),
      "seconds": sum(r["total_seconds"] for r in rows),
      "data_wait_ratio": (
          sum(r["data_wait_ratio"] * r["total_seconds"] for r in rows)
          / max(sum(r["total_seconds"] for r in rows), 1e-9)),
      "ckpt": rows[-1]["ckpt"] if rows else "",
  }


def plot_comparison(runs: Sequence[Sequence[dict]],
                    labels: Sequence[str] | None = None,
                    figsize: tuple[float, float] | None = None) -> Figure:
  """把多次训练叠在同一坐标轴上对比（每次训练 = 若干阶段的连续曲线）。

  布局随训练次数自动放大：曲线用 2×3 面板；图例统一放顶部（不在每个子图
  里重复）；底部「最优 val loss 条形图 + 摘要」按多次训练分多列排。颜色用
  ``_RUN_COLORS`` 循环，超过 12 次时再叠加线型（实线 / 虚线 / 点划线），
  保证同一张图里每条线仍可区分。

  **看图要点**（早停时末轮 ≠ 最好的模型，所以不能只看曲线右端）：

  - 名次 ``#1`` 按「最优验证 loss」排，等价于「实际保存下来的那份 ckpt」。
  - 每次训练在自己的选中轮次上画点划线 + 星标，并在星标旁写出具体数值。
  - 每条曲线右端标「名次 + 末轮数值」。
  - 4 张指标图右上角各嵌一张「末段放大」小图：全区间里末尾常常叠成一条线，
    嵌图只画最后 30% 的轮次并重设纵轴，差异一眼可见。

  Args:
      runs: 每个元素是一次训练的阶段列表，如
          ``[[head_hist, finetune_hist], [head_hist], ...]``。
      labels: 每次训练的名字（图例用）；None 时用 ``run1 / run2 …``。
      figsize: 画布尺寸（英寸）；None 时按次数自动计算。

  Returns:
      matplotlib Figure（不保存、不显示）。
  """
  if not runs:
    raise ValueError("plot_comparison 至少需要一次训练记录")
  setup_cjk_font()
  n = len(runs)
  names = list(labels or [f"run{i + 1}" for i in range(n)])
  data = [concat_run_series(r) for r in runs]

  # ---- 布局：底部按「每列 4 次训练」增高 / 加列，避免挤成一团
  per_col = max(1, math.ceil(n / 4))
  sum_cols = max(1, math.ceil(n / per_col))
  width = figsize[0] if figsize else max(18.0, 9.0 + sum_cols * 2.2)
  height = figsize[1] if figsize else 8.6 + max(0, per_col - 1) * 1.5

  fig = plt.figure(figsize=(width, height))
  outer = fig.add_gridspec(
      3, 12, height_ratios=(1.0, 1.0, max(0.9, 0.6 * per_col)),
      hspace=0.55, wspace=0.32)
  top = outer[0:2, :].subgridspec(2, 4)
  ax_tr = fig.add_subplot(top[0, 0])
  ax_val = fig.add_subplot(top[0, 1])
  ax_hm = fig.add_subplot(top[0, 2])
  ax_reg = fig.add_subplot(top[0, 3])
  ax_cls = fig.add_subplot(top[1, 0])
  ax_env = fig.add_subplot(top[1, 1])
  ax_lr = fig.add_subplot(top[1, 2])
  ax_gpu = fig.add_subplot(top[1, 3])
  ax_best = fig.add_subplot(outer[2, 0:4])
  ax_text = fig.add_subplot(outer[2, 4:12])

  styles: list[tuple[str, str, str]] = []
  # 每次训练「真正被保存下来」的那一轮：验证 loss 最低点（早停选的就是它）
  bests: list[dict] = []
  for s in data:
    val = s["val_loss"]
    if np.isfinite(val).any():
      j = int(np.nanargmin(val))
      bests.append({"idx": j, "epoch": float(s["epoch"][j]),
                    "val": float(val[j])})
    else:
      bests.append({"idx": -1, "epoch": float("nan"),
                    "val": float("nan")})

  # 「最优包络」：截至目前验证 loss 的最小值（只降不升）。
  # 等价于「若在这一轮早停，保存下来的模型是什么水平」，
  # 能直接看出某次训练多早就把上限抹定了。
  envelope: list[np.ndarray] = []
  for s in data:
    val = np.asarray(s["val_loss"], dtype=float)
    env = np.minimum.accumulate(np.where(np.isfinite(val), val, np.inf))
    env[~np.isfinite(env)] = np.nan
    envelope.append(env)

  # 末尾值（用于在每个子图右端标名次 + 数值）；没验证曲线的用 nan
  ends: dict[str, list[tuple[float, float]]] = {
      "tr": [], "val": [], "hm": [], "reg": [], "cls": [],
      "env": [], "lr": [], "gpu": []}
  for idx, (name, s) in enumerate(zip(names, data)):
    color, ls, mk = _run_style(idx)
    styles.append((color, ls, mk))
    x = s["epoch"]
    me = max(1, len(x) // 8)          # 稀疏打点：同色多条时靠标记形状区分
    ax_tr.plot(x, s["train_loss"], color=color, ls=ls, lw=1.6,
               marker=mk, markevery=me, ms=3)
    ax_val.plot(x, s["val_loss"], color=color, ls=ls, lw=1.6,
                marker=mk, markevery=me, ms=3)
    ax_hm.plot(x, s["val_heatmap"], color=color, ls=ls, lw=1.3)
    ax_reg.plot(x, s["val_offset"], color=color, ls=ls, lw=1.3)
    ax_cls.plot(x, s["val_cls"], color=color, ls=ls, lw=1.3)
    ax_env.plot(x, envelope[idx], color=color, ls=ls, lw=1.6)
    ax_lr.plot(x, s["lr"], color=color, ls=ls, lw=1.3, marker=mk,
               markevery=me, ms=3)
    ax_gpu.plot(x, s["gpu_ratio"] * 100.0, color=color, ls=ls, lw=1.3,
                marker=mk, markevery=me, ms=3)

    for key, arr in (("tr", s["train_loss"]), ("val", s["val_loss"]),
                     ("hm", s["val_heatmap"]), ("reg", s["val_offset"]),
                     ("cls", s["val_cls"]), ("env", envelope[idx]),
                     ("lr", s["lr"]),
                     ("gpu", s["gpu_ratio"] * 100.0)):
      j, v = _last_finite(arr)
      ends[key].append((float(x[j]) if j >= 0 else float("nan"), v))

    # 选中轮次：指标图上画点划线 + 星标，并在星标旁写具体数值
    # （超过 5 次训练时数值标签会糊成一片，仅保留星标，看右侧名次与底部条形图）
    j = bests[idx]["idx"]
    if j >= 0:
      for key, ax, arr in (("tr", ax_tr, s["train_loss"]),
                           ("val", ax_val, s["val_loss"]),
                           ("hm", ax_hm, s["val_heatmap"]),
                           ("reg", ax_reg, s["val_offset"]),
                           ("cls", ax_cls, s["val_cls"])):
        ax.axvline(float(x[j]), color=color, ls="-.", lw=0.9, alpha=0.45)
        yv = float(arr[j])
        ax.scatter([x[j]], [yv], marker="*", s=130, color=color,
                   edgecolor="black", zorder=6)
        if n > 5:
          continue
        # 数值写在星标左侧（右侧留给「#名次 末轮值」），上下交替减少重叠
        dy = 10.0 if idx % 2 == 0 else -12.0
        ax.annotate(_fmt(yv), xy=(x[j], yv), xytext=(-6, dy),
                    textcoords="offset points", fontsize=6.5, color=color,
                    ha="right", va="bottom" if dy > 0 else "top",
                    fontweight="bold", zorder=7)

  # 名次：按「最优验证 loss」排 —— 早停时末轮不代表模型好坏，选中的 ckpt 才是
  scores: list[float] = []
  for b, s in zip(bests, data):
    if np.isfinite(b["val"]):
      scores.append(b["val"])
    else:
      scores.append(_last_finite(s["train_loss"])[1])
  order_best = sorted(range(n), key=lambda i: (
      np.inf if not np.isfinite(scores[i]) else scores[i]))
  rank = [0] * n
  for pos, i in enumerate(order_best):
    rank[i] = pos + 1

  def _mark_ranks(ax, pts: list[tuple[float, float]],
                  direction: int = 0, fmt=_fmt) -> None:
    """在曲线末端标「#名次 + 数值」

    ``direction``：0 = 居中铺开；+1 = 整体向上（端点靠底时用）；
    -1 = 整体向下（端点靠顶时用），避免标签跑出坐标区盖住轴标题。
    """
    valid = [(i, p) for i, p in enumerate(pts) if np.isfinite(p[1])]
    valid.sort(key=lambda t: t[1][1])
    for k, (i, p) in enumerate(valid):
      if direction > 0:
        dy = 3.0 + k * 9.0
      elif direction < 0:
        dy = -3.0 - k * 9.0
      else:
        dy = (k - (len(valid) - 1) / 2.0) * 9.0
      ax.annotate(f"#{rank[i]} {fmt(p[1])}", xy=p, xytext=(4, dy),
                  textcoords="offset points", fontsize=7,
                  color=styles[i][0], fontweight="bold", va="center",
                  clip_on=False)

  for ax, title in ((ax_tr, "总 Loss（训练；点划线＝选中轮次）"),
                    (ax_val, "总 Loss（验证；星＝实际保存的 ckpt）"),
                    (ax_hm, "Heatmap（验证；星＝选中轮次）"),
                    (ax_reg, "Offset（验证；星＝选中轮次）"),
                    (ax_cls, "Classification（验证；星＝选中轮次）"),
                    (ax_env, "最优包络（验证 loss 累计最小）"),
                    (ax_lr, "学习率"), (ax_gpu, "GPU 忙的比例")):
    ax.set_title(title)
    ax.grid(alpha=0.3)
  # 只给第二行标 x 轴：第一行的 xlabel / 刻度会和下一行标题撞在一起
  for ax in (ax_tr, ax_val, ax_hm, ax_reg):
    ax.tick_params(labelbottom=False)
  for ax in (ax_cls, ax_env, ax_lr, ax_gpu):
    ax.set_xlabel("epoch（一次训练的连续轮次）")
  ax_gpu.set_ylim(0, 105)
  ax_gpu.axhline(90, color="#C44E52", ls="--", lw=1)
  for ax, arrs in ((ax_tr, [s["train_loss"] for s in data]),
                   (ax_val, [s["val_loss"] for s in data]),
                   (ax_env, envelope)):
    _maybe_log(ax, arrs)

  # 末段放大：全区间里末尾几乎重叠，嵌图把最后几轮拉开看
  colors_all = [c for c, _, _ in styles]
  lss_all = [l for _, l, _ in styles]
  best_epochs = [b["epoch"] for b in bests]
  for ax, key in ((ax_tr, "train_loss"), (ax_val, "val_loss"),
                  (ax_hm, "val_heatmap"), (ax_reg, "val_offset"),
                  (ax_cls, "val_cls")):
    _add_tail_zoom(ax, [(s["epoch"], s[key]) for s in data],
                   colors_all, lss_all, best_epochs)

  # 每个子图右端标「名次 + 末轮数值」（#1 = 最优 val loss 最小）
  for ax, key, direction in ((ax_tr, "tr", 0), (ax_val, "val", 0),
                             (ax_hm, "hm", 0), (ax_reg, "reg", 0),
                             (ax_cls, "cls", 1), (ax_env, "env", 1),
                             (ax_gpu, "gpu", -1)):
    _mark_ranks(ax, ends[key], direction)
  # 学习率量级太小，用科学计数法；端点贴底，标签整体向上排
  _mark_ranks(ax_lr, ends["lr"], 1, fmt=lambda v: f"{v:.1e}")

  # 统一图例（顶部，带名次 + 选中轮次）；超过 6 条自动换行
  handles = [Line2D([0], [0], color=color, ls=ls, marker=mk, ms=3, lw=1.8,
                    label=f"#{rank[i]} {names[i]}" + (
                        f" 最优@{bests[i]['epoch']:.0f}"
                        if np.isfinite(bests[i]["epoch"]) else ""))
             for i, (color, ls, mk) in enumerate(styles)]
  fig.legend(handles=handles, loc="upper center",
             ncol=min(n, 6), fontsize=8, frameon=False,
             bbox_to_anchor=(0.5, 0.955))

  # 最优验证 loss 横向条形图：和名次依据一致，直接看出差距（附选中轮次）
  if n <= 12:
    def _bar_label(i: int) -> str:
      ep = bests[i]["epoch"]
      tail = f"  @ep{ep:.0f}" if np.isfinite(ep) else "  @—"
      return f"#{rank[i]} {names[i]}{tail}"
    bar_names = [_bar_label(i) for i in order_best][::-1]
    bar_vals = [0.0 if not np.isfinite(scores[i]) else scores[i]
                for i in order_best][::-1]
    ax_best.barh(range(len(bar_names)), bar_vals,
                 color=[styles[i][0] for i in order_best][::-1])
    fs = max(6, 9 - n * 0.2)
    for y, v in enumerate(bar_vals):
      ax_best.text(v, y, f" {v:.4f}", va="center", fontsize=fs)
    ax_best.set_yticks(range(len(bar_names)))
    ax_best.set_yticklabels(bar_names, fontsize=fs)
    ax_best.set_title("最优验证 Loss（名次依据＝保存的 ckpt，越小越好）")
    ax_best.grid(alpha=0.3, axis="x")
    # 右侧留出写「0.0725」的空间，否则会和右边的摘要文字叠在一起
    ax_best.set_xlim(0, max(bar_vals) * 1.28 if max(bar_vals) > 0 else 1.0)
  else:
    ax_best.axis("off")
    ax_best.text(0.5, 0.5, f"{n} 次训练：最优 val loss 见右侧摘要",
                 ha="center", va="center", transform=ax_best.transAxes,
                 fontsize=9)

  # 摘要：按 sum_cols 列 × per_col 行铺开，避免单列文字溢出画布
  fs = max(6, 9 - 0.35 * per_col)
  for i, (name, stages) in enumerate(zip(names, runs)):
    r = run_summary(stages)
    early = r["epochs_planned"] and r["epochs"] < r["epochs_planned"]
    block = [f"#{rank[i]} {name}",
             f"轮数: {r['epochs']}"
             + (f"/{r['epochs_planned']} (早停)" if early else ""),
             f"最优: {_fmt(bests[i]['val'])}"
             + (f" @ ep{bests[i]['epoch']:.0f}"
                if np.isfinite(bests[i]["epoch"]) else ""),
             f"末轮: {r['final_train']:.4f} / {r['final_val']:.4f}",
             f"耗时: {r['seconds'] / 60:.1f} min"
             f" (等数据 {r['data_wait_ratio'] * 100:.0f}%)"]
    col, row = divmod(i, per_col)
    x = col / sum_cols
    y = 1.0 - row / per_col
    ax_text.text(x, y, "\n".join(block), va="top", ha="left",
                 fontsize=fs, transform=ax_text.transAxes)
  ax_text.axis("off")
  ax_text.set_title("摘要")

  fig.suptitle(f"多次训练对比（{n} 次；#名次按最优验证 loss 排序＝实际保存的 "
               f"ckpt；点划线 / 星标 = 各自的选中轮次）",
               fontsize=13, y=0.995)
  # 用了 GridSpec + figure 级图例，tight_layout 会告警；手动留出顶部图例空间
  fig.subplots_adjust(top=0.86, bottom=0.06, left=0.05, right=0.98)
  return fig

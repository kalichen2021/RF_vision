"""训练日志可视化入口：读 `dataset/log/train/*.json`，画曲线 + 打印摘要。

``src/training/plot.py`` 只负责读数据、算摘要、画图，**所有输出都在这里**。

用法::

    conda activate NNVN
    python src/cli/train_plot.py                 # 最新一次训练（head + finetune 自动配对）
    python src/cli/train_plot.py --list          # 列出所有训练记录
    python src/cli/train_plot.py --uuid 20261124_202633_404
    python src/cli/train_plot.py --uuid A --uuid B   # 对比两次训练
    python src/cli/train_plot.py --last 3        # 对比最近 3 次
    python src/cli/train_plot.py --pick 1,2,3    # 按「--list 顺序」挑第 1/2/3 次
    python src/cli/train_plot.py --pick -1,-2,-3 # 倒数第 1/2/3 次（-1 = 最新）
    python src/cli/train_plot.py --pick 2:-1     # 第 2 次到最后一次
    python src/cli/train_plot.py --all           # 对比全部 + 每次各存一张
    python src/cli/train_plot.py --all --each    # 显式要求每次训练都单独出图
    python src/cli/train_plot.py -f a_head.json -f a_finetune.json
    python src/cli/train_plot.py --no-show       # 只存图（默认存 dataset/log/train/plots/）
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
from rich.console import Console

from configs.path import PathConfig
from src.training.plot import (history_summary, load_history, plot_comparison,
                               plot_history)
from src.utils.logging_tools import setup_logging
from src.utils.plotting import save_figure

# 文件名格式：train_<uuid>_<stage>.json
_NAME_RE = re.compile(r"^train_(?P<uuid>.+)_(?P<stage>head|finetune)\.json$")
# 阶段绘制顺序（head 在前，finetune 在后）
_STAGE_ORDER: tuple[str, ...] = ("head", "finetune")
# `--pick -1,-2` 里的值以 - 开头，argparse 会当成选项名，先自己拼成等号形式
_NEG_SPEC_RE = re.compile(r"^-[0-9][0-9:,\-]*$")


def _normalize_argv(argv: list[str]) -> list[str]:
  """把 `--pick -1,-2,-3` 改写成 `--pick=-1,-2,-3`。

  Args:
      argv: 原始参数列表（不含程序名）。

  Returns:
      改写后的参数列表（其他 token 原样保留）。
  """
  out: list[str] = []
  i = 0
  while i < len(argv):
    tok = argv[i]
    nxt = argv[i + 1] if i + 1 < len(argv) else None
    if tok == "--pick" and nxt is not None and _NEG_SPEC_RE.match(nxt):
      out.append(f"{tok}={nxt}")
      i += 2
      continue
    out.append(tok)
    i += 1
  return out


def train_log_dir() -> Path:
  """训练记录目录（`dataset/log/train`）。"""
  return PathConfig.LOG_DIR / "train"


def list_runs(log_dir: Path | None = None) -> dict[str, dict[str, Path]]:
  """按 UUID 归组训练记录。

  Args:
      log_dir: 记录目录，None 表示 ``dataset/log/train``。

  Returns:
      `{uuid: {"head": 路径, "finetune": 路径}}`；同一 UUID 缺哪个阶段就没有
      对应键，按最新修改时间**倒序**排列。
  """
  log_dir = train_log_dir() if log_dir is None else Path(log_dir)
  runs: dict[str, dict[str, Path]] = {}
  for p in log_dir.glob("train_*.json"):
    m = _NAME_RE.match(p.name)
    if not m:
      continue
    runs.setdefault(m.group("uuid"), {})[m.group("stage")] = p
  return dict(sorted(runs.items(),
                     key=lambda kv: max(f.stat().st_mtime for f in kv[1].values()),
                     reverse=True))


def parse_pick(spec: str, total: int) -> list[int]:
  """解析 `--pick` 的序号表达式，返回 0 起始的索引列表。

  编号规则：**按时间从旧到新**，第 1 张 = 最早的一次训练，第 `-1` 张 = 最新。
  序号从 1 开始，切片两端都包含（不像 Python 那样右端开区间），
  因为「3:-1」用户期待的是「第 3 张到最后一张」。

  支持的写法（可用逗号任意混搭）::

      1,2,3     第 1/2/3 次
      -1,-2,-3  倒数第 1/2/3 次（-1 = 最新）
      2:-1      第 2 次到最后一次
      3:        第 3 次到最后
      :3        前 3 次
      1,5:-1,-1 混合写，重复的只算一次

  Args:
      spec: 表达式字符串。
      total: 可用记录总数。

  Returns:
      0 起始、去重且按出现顺序排列的索引列表。

  Raises:
      ValueError: 语法不合法、序号为 0 或越界。
  """

  def _abs(n: int) -> int:
    """把 1 起始（含负数倒数）的序号转成 1 起始正数。"""
    v = n + total + 1 if n < 0 else n
    if v < 1 or v > total:
      raise ValueError(f"序号 {n} 越界（共 {total} 次，可用 1~{total} "
                       f"或 -1~{-total}）")
    return v

  out: list[int] = []
  for token in spec.replace(" ", "").split(","):
    if not token:
      continue
    if ":" in token:
      lo_s, _, hi_s = token.partition(":")
      lo = _abs(int(lo_s)) if lo_s else 1
      hi = _abs(int(hi_s)) if hi_s else total
      if lo > hi:
        raise ValueError(f"区间 {token} 起点大于终点")
      idxs = list(range(lo, hi + 1))
    else:
      idxs = [_abs(int(token))]
    for v in idxs:                        # 1 起始 -> 0 起始，去重保序
      if v - 1 not in out:
        out.append(v - 1)
  if not out:
    raise ValueError("没有解析出任何序号")
  return out


def resolve_runs(args: argparse.Namespace,
                 console: Console) -> tuple[list[tuple[str, list[Path]]], str]:
  """决定要画哪些训练（每次训练 = 一个 UUID + 它的阶段文件）。

  优先级：``--files`` > ``--pick`` > ``--all`` > ``--uuid`` > ``--last`` > 默认最新一组。

  Returns:
      `([(uuid, [阶段文件...]), ...], tag)`；tag 用于默认输出文件名。
  """
  if args.files:
    files = [Path(f) for f in args.files]
    m = _NAME_RE.match(files[0].name)
    tag = m.group("uuid") if m else files[0].stem
    return [(tag, files)], tag

  runs = list_runs()
  if not runs:
    console.print(f"[red]没找到训练记录[/] {train_log_dir()}\\train_*.json")
    raise SystemExit(1)

  if args.pick:
    # 用户视角的顺序是「从旧到新」：第 1 张最早，-1 最新
    chrono = list(reversed(list(runs.items())))
    spec = ",".join(args.pick)
    try:
      idxs = parse_pick(spec, len(chrono))
    except ValueError as exc:
      console.print(f"[red]--pick 解析失败：[/]{exc}")
      console.print("  可用写法：1,2,3 / -1,-2 / 2:-1 / :3（--list 看全部）")
      raise SystemExit(1)
    selected = [chrono[j] for j in idxs]
  elif args.all:
    selected = list(runs.items())
  elif args.uuid:
    missing = [u for u in args.uuid if u not in runs]
    if missing:
      console.print(f"[red]没有这些 UUID 的记录：[/]{', '.join(missing)}"
                    f"，可用 --list 查看")
      raise SystemExit(1)
    selected = [(u, runs[u]) for u in args.uuid]
  elif args.last:
    selected = list(runs.items())[:max(1, int(args.last))]
  else:
    selected = list(runs.items())[:1]      # list_runs 已按时间倒序

  picked: list[tuple[str, list[Path]]] = []
  for uuid, stages in selected:
    files = [stages[s] for s in _STAGE_ORDER if s in stages]
    if files:
      picked.append((uuid, files))

  tag = picked[0][0] if len(picked) == 1 else f"compare_{len(picked)}runs"
  return picked, tag


def print_rows(rows: list[dict], console: Console) -> None:
  """把 :func:`history_summary` 的结果逐行打印（比宽表格更适合窄终端）。

  Args:
      rows: 每个阶段一条摘要 dict。
      console: rich 控制台。
  """
  for r in rows:
    head = f"[bold]{r['stage']}[/]"
    if r["ckpt"]:
      head += f"  {r['ckpt']}"
    console.print(head)
    console.print(f"  轮数        : {r['epochs_run']}/{r['epochs_planned']}"
                  + ("  (早停)" if r["early_stopped"] else ""))
    console.print(f"  参数量      : {r['params']:,}")
    if r["best_epoch"] == r["best_epoch"]:        # nan != nan
      console.print(f"  最优轮      : {r['best_epoch']:.0f}"
                    f"  (val loss {r['best_val']:.4f})")
    console.print(f"  末轮 loss   : train {r['final_train']:.4f} / "
                  f"val {r['final_val']:.4f}")
    console.print(f"  末轮 lr     : {r['final_lr']:.2e}")
    console.print(f"  总耗时      : {r['total_seconds'] / 60:.1f} min "
                  f"(等数据占 {r['data_wait_ratio'] * 100:.1f}%)")
    console.print("")


def main(argv: list[str] | None = None) -> int:
  """命令行入口，返回进程退出码。

  Args:
      argv: 参数列表，None 表示取 ``sys.argv[1:]``。

  Returns:
      0 成功，1 记录缺失 / 结构不对。
  """
  parser = argparse.ArgumentParser(description="训练日志可视化（曲线 + 摘要）")
  parser.add_argument("-f", "--files", action="append", default=None,
                      help="训练记录 JSON，可重复给多次（head → finetune 顺序）")
  parser.add_argument("--uuid", action="append", default=None,
                      help="按 UUID 选一组，可重复给多次以对比多次训练")
  parser.add_argument("--all", action="store_true",
                      help="对比全部训练记录，并为每次训练各存一张图")
  parser.add_argument("--last", type=int, default=None,
                      help="只取最近 N 次训练做对比")
  parser.add_argument("--pick", action="append", default=None, metavar="SPEC",
                      help="按序号选：1,2,3 前三次 / -1,-2,-3 倒数三次 / "
                           "2:-1 第二次到最后（旧→新编号，可重复给多次）")
  parser.add_argument("--each", action="store_true",
                      help="对比模式下额外为每次训练单独存一张 plot_history 图")
  parser.add_argument("--list", action="store_true", help="只列出已有记录，不画图")
  parser.add_argument("-o", "--out", default=None,
                      help="图片保存路径（单次=曲线图，多次=对比图；"
                           "默认 dataset/log/train/plots/）")
  parser.add_argument("--no-show", action="store_true", help="不弹窗，只保存")
  parser.add_argument("--no-save", action="store_true", help="不保存，只弹窗")
  args = parser.parse_args(_normalize_argv(
      sys.argv[1:] if argv is None else list(argv)))

  setup_logging()      # src 模块只发 logger，格式 / 级别在这里定
  console = Console()
  if args.no_show:
    matplotlib.use("Agg")     # 无显示器 / 只保存时用非交互后端

  if args.list:
    runs = list_runs()
    if not runs:
      console.print(f"[yellow]暂无训练记录[/] {train_log_dir()}")
      return 0
    for uuid, stages in runs.items():
      names = " + ".join(s for s in _STAGE_ORDER if s in stages)
      console.print(f"{uuid}  [{names}]  "
                    f"{max(p.stat().st_mtime for p in stages.values()):.0f}")
    return 0

  runs, tag = resolve_runs(args, console)
  loaded: list[tuple[str, list[Path], list[dict]]] = []
  for uuid, files in runs:
    try:
      loaded.append((uuid, files, [load_history(f) for f in files]))
    except (FileNotFoundError, ValueError) as exc:
      console.print(f"[red]{exc}[/]")
      return 1

  def stage_labels(files: list[Path]) -> list[str]:
    return [f.stem.split("_")[-1] for f in files]   # head / finetune

  # 摘要：多次训练时每组前面加 UUID 标题
  multi = len(loaded) > 1
  for uuid, files, hists in loaded:
    if multi:
      console.print(f"[bold cyan]{uuid}[/]")
    print_rows(history_summary(hists, stage_labels(files)), console)

  out_dir = train_log_dir() / "plots"
  save_each = bool(args.each or args.all)

  # 单次训练：沿用原来的「阶段连续曲线」图
  if not multi:
    uuid, files, hists = loaded[0]
    fig = plot_history(hists, stage_labels(files))
    out_path = args.out
    if out_path is None and not args.no_save:
      out_path = out_dir / f"train_{tag}.png"
    saved = save_figure(fig, out_path, show=not args.no_show)
    if saved is not None:
      console.print(f"曲线已保存: [bold]{saved}[/]")
    return 0

  # 多次训练：可选为每次训练单独存图
  if save_each:
    for uuid, files, hists in loaded:
      out_path = None if args.no_save else out_dir / f"train_{uuid}.png"
      saved = save_figure(plot_history(hists, stage_labels(files)), out_path,
                          show=False)
      if saved is not None:
        console.print(f"单次曲线已保存: [bold]{saved}[/]")

  # 对比图
  fig = plot_comparison([hists for _, _, hists in loaded],
                        [uuid for uuid, _, _ in loaded])
  out_path = args.out
  if out_path is None and not args.no_save:
    # tag 在多组时已经是 compare_<N>runs，不要再加 compare_ 前缀
    out_path = out_dir / (f"train_{tag}.png" if not multi else f"{tag}.png")
  saved = save_figure(fig, out_path, show=not args.no_show)
  if saved is not None:
    console.print(f"对比曲线已保存: [bold]{saved}[/]")
  return 0


if __name__ == "__main__":
  sys.exit(main())

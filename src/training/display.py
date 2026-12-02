"""训练过程的 rich 实时展示（表格 + 进度条 + 汇总）。

设计目标：**把每一轮的关键数字对齐成一张表**，方便横向比较 train / val 的
loss、三个分量、GT 峰值、学习率与耗时，而不是在滚动的日志里翻找。

- 只在交互终端（`sys.stdout.isatty()`）启用；重定向 / pytest 捕获时自动退回
  原来的 logger 输出，不会产生控制字符或动画。
- 颜色约定：**绿 = 比上一轮好，红 = 比上一轮差**；
  `dBest` 是当前 val loss 相对「历史最好 val loss」的差值（负数=刷新最好）。
- 窄终端自动隐藏部分列（只保留最关键的数字），避免换行把表格打散。
- 不使用 `✓` / `✗` 等非 GBK 字符，避免 Windows 控制台编码报错。
"""

from __future__ import annotations

from typing import Any, Sequence

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (BarColumn, MofNCompleteColumn, Progress,
                           SpinnerColumn, TextColumn, TimeElapsedColumn)
from rich.table import Table
from rich.text import Text

# 低于该宽度就用紧凑列（去掉 train 的三个分量与 wait 列）
_COMPACT_WIDTH = 135


def _fmt(value: float | None, nd: int = 4) -> str:
  return "-" if value is None else f"{value:.{nd}f}"


def _vs(cur: float | None, prev: float | None,
        lower_better: bool = True, eps: float = 1e-6) -> str:
  """按「相对上一轮」给出颜色样式；无上一轮时不着色。"""
  if cur is None or prev is None:
    return ""
  diff = cur - prev
  if abs(diff) < eps:
    return "dim"
  good = diff < 0 if lower_better else diff > 0
  return "green" if good else "red"


def _note(record: dict[str, Any], has_val: bool) -> Text:
  """右侧备注：best / 未改善计数 / 没有验证。"""
  if not has_val:
    return Text("no val", style="dim")
  if record.get("is_best"):
    return Text("best", style="bold green")
  bad = int(record.get("bad_epochs") or 0)
  if bad > 0:
    return Text(f"no improve {bad}", style="yellow")
  return Text("")


def make_table(records: Sequence[dict[str, Any]], compact: bool = False,
               best_epoch: int | None = None) -> Table:
  """把逐轮记录渲染成对齐的表格（纯函数，便于测试）。

  Args:
      records: 与 `Trainer._records` 相同结构的逐轮记录。
      compact: True 时隐藏 train 三分量 / wait 列（窄终端）。
      best_epoch: 目前为止最好的轮次（该行标绿）。

  Returns:
      rich.table.Table
  """
  table = Table(box=None, show_edge=False, pad_edge=False, expand=False,
                header_style="bold cyan", padding=(0, 1))
  right = dict(justify="right", no_wrap=True)

  table.add_column("Ep", **right)
  table.add_column("T-Loss", **right)
  if not compact:
    table.add_column("T-HM", **right)
    table.add_column("T-Off", **right)
    table.add_column("T-Cls", **right)
  table.add_column("V-Loss", **right)
  table.add_column("V-HM", **right)
  table.add_column("V-Off", **right)
  table.add_column("V-Cls", **right)
  table.add_column("Peak", **right)
  table.add_column("dBest", **right)
  table.add_column("lr", **right)
  table.add_column("t(s)", **right)
  if not compact:
    table.add_column("wait", **right)
  table.add_column("GPU", **right)
  table.add_column("note", no_wrap=True)

  prev_tr: dict[str, Any] = {}
  prev_va: dict[str, Any] = {}
  best_before: float | None = None

  for rec in records:
    tr = rec.get("train") or {}
    va = rec.get("val") or {}
    epoch = int(rec.get("epoch", 0))
    is_best_row = best_epoch is not None and epoch == best_epoch

    cells: list[Any] = [Text(str(epoch),
                             style="bold green" if is_best_row else "")]
    cells.append(Text(_fmt(tr.get("loss")),
                      style=_vs(tr.get("loss"), prev_tr.get("loss"))))
    if not compact:
      cells.append(Text(_fmt(tr.get("heatmap")),
                        style=_vs(tr.get("heatmap"), prev_tr.get("heatmap"))))
      cells.append(Text(_fmt(tr.get("offset")),
                        style=_vs(tr.get("offset"), prev_tr.get("offset"))))
      cells.append(Text(_fmt(tr.get("cls")),
                        style=_vs(tr.get("cls"), prev_tr.get("cls"))))

    has_val = bool(va)
    cells.append(Text(_fmt(va.get("loss")),
                      style=("bold green" if is_best_row else
                             _vs(va.get("loss"), prev_va.get("loss")))))
    cells.append(Text(_fmt(va.get("heatmap")),
                      style=_vs(va.get("heatmap"), prev_va.get("heatmap"))))
    cells.append(Text(_fmt(va.get("offset")),
                      style=_vs(va.get("offset"), prev_va.get("offset"))))
    cells.append(Text(_fmt(va.get("cls")),
                      style=_vs(va.get("cls"), prev_va.get("cls"))))

    peak = rec.get("hm_peak")
    cells.append(Text(_fmt(peak, 3),
                      style=_vs(peak, prev_va.get("hm_peak"),
                                lower_better=False)))

    vloss = rec.get("val_metric", va.get("loss"))
    if vloss is None or best_before is None:
      cells.append(Text("-", style="dim"))
    else:
      diff = vloss - best_before
      style = "green" if diff < -1e-6 else ("red" if diff > 1e-6 else "dim")
      cells.append(Text(f"{diff:+.4f}", style=style))
    if vloss is not None:
      best_before = vloss if best_before is None else min(best_before, vloss)

    cells.append(Text(f"{rec.get('lr', 0.0):.2e}"))
    cells.append(Text(_fmt(rec.get("epoch_time"), 0)))
    if not compact:
      cells.append(Text(_fmt(rec.get("data_wait"), 1)))
    cells.append(Text(f"{float(rec.get('gpu_ratio') or 0.0) * 100:.0f}%"))
    cells.append(_note(rec, has_val))

    table.add_row(*cells)
    prev_tr, prev_va = tr, va

  return table


class TrainDisplay:
  """训练过程的实时视图；`enabled=False` 时所有方法都是空操作。"""

  def __init__(self, header: str = "", total_epochs: int = 0,
               enabled: bool = True, console: Console | None = None,
               refresh_per_second: int = 6) -> None:
    self.enabled = bool(enabled)
    self.console = console or Console(highlight=False)
    self.header = header
    self.total_epochs = int(total_epochs)
    self._records: list[dict[str, Any]] = []
    self._best_epoch: int | None = None
    self._footer = ""
    self._live: Live | None = None
    self._task = None
    self._progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("{task.fields[msg]}"),
        console=self.console,
    )
    self._refresh_per_second = refresh_per_second

  # -------------------------------------------------------------- 生命周期
  def open(self) -> "TrainDisplay":
    if self.enabled and self._live is None:
      self._live = Live(self._render(), console=self.console,
                        refresh_per_second=self._refresh_per_second,
                        transient=False)
      self._live.start(refresh=True)
    return self

  def close(self) -> None:
    if self._live is not None:
      self._live.stop()
      self._live = None

  # -------------------------------------------------------------- epoch 钩子
  def start_epoch(self, epoch: int, total_batches: int) -> None:
    if not self.enabled:
      return
    self._task = self._progress.add_task(
        f"Epoch {epoch}/{self.total_epochs}",
        total=max(int(total_batches), 1), msg="")
    self._refresh()

  def update(self, done: int, msg: str = "") -> None:
    if not self.enabled or self._task is None:
      return
    self._progress.update(self._task, completed=int(done), msg=msg)
    self._refresh()

  def end_epoch(self, record: dict[str, Any]) -> None:
    if not self.enabled:
      return
    self._records.append(record)
    if record.get("is_best"):
      self._best_epoch = int(record.get("epoch", 0))
    if self._task is not None:
      self._progress.remove_task(self._task)
      self._task = None
    self._footer = self._footer_text(record)
    self._refresh()

  # -------------------------------------------------------------- 渲染
  def _render(self) -> Group:
    parts: list[Any] = []
    if self.header:
      parts.append(Text(self.header, style="bold"))
    parts.append(self._progress)
    parts.append(make_table(self._records,
                            compact=self.console.width < _COMPACT_WIDTH,
                            best_epoch=self._best_epoch))
    if self._footer:
      parts.append(Text(self._footer, style="dim"))
    parts.append(Text("绿=比上轮好  红=比上轮差  "
                      "dBest=相对历史最好 val loss 的差值",
                      style="dim italic"))
    return Group(*parts)

  def _refresh(self) -> None:
    if self._live is not None:
      self._live.update(self._render(), refresh=True)

  @staticmethod
  def _footer_text(record: dict[str, Any]) -> str:
    """页脚：当前三路有效权重 + 各分量 EMA（只显示本轮相关数字）。"""
    parts = []
    weights = record.get("loss_weights") or []
    if len(weights) >= 3:
      parts.append("权重 hm/off/cls="
                   f"{weights[0]:.2f}/{weights[1]:.2f}/{weights[2]:.2f}")
    ema = record.get("loss_ema") or {}
    if ema:
      parts.append("EMA hm/off/cls="
                   f"{ema.get('hm', float('nan')):.4f}/"
                   f"{ema.get('reg', float('nan')):.4f}/"
                   f"{ema.get('cls', float('nan')):.4f}")
    return "  |  ".join(parts)

  def print_summary(self, extra: str = "") -> None:
    """关闭实时视图后打印一页最终汇总（最好轮次 / 验证指标 / 耗时）。"""
    if not self.enabled:
      return
    self.close()
    best = None
    for rec in self._records:
      if rec.get("is_best"):
        best = rec
    if best is None:
      body = "没有验证结果，无法选出 best。"
    else:
      va = best.get("val") or {}
      mon = best.get("val_metric")
      mon_txt = "" if mon is None else f"  [bold]监控[/] {mon:.4f}"
      body = (f"[bold green]best epoch[/] {best.get('epoch')}  "
              f"[bold]val loss[/] {va.get('loss', float('nan')):.4f}"
              f"{mon_txt}  "
              f"hm {va.get('heatmap', float('nan')):.4f}  "
              f"off {va.get('offset', float('nan')):.4f}  "
              f"cls {va.get('cls', float('nan')):.4f}  "
              f"peak3x3 {best.get('hm_peak', float('nan')):.3f}  "
              f"peak格 {best.get('hm_peak_gt', float('nan')):.3f}")
    total = sum(float(r.get("epoch_time") or 0.0) for r in self._records)
    body += f"\n共 {len(self._records)} 轮，累计 {total / 60:.1f} min"
    if extra:
      body += f"\n{extra}"
    self.console.print(Panel(body, title="训练汇总", border_style="cyan"))

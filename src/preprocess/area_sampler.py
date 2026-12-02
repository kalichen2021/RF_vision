"""面积目标的分层（均衡）采样。

生成样本时如果每个数字都独立 `random.uniform(lo, hi)` 取目标面积，样本量不够
大时直方图会明显起伏：个别区间扎堆、个别区间稀疏。本模块把 `[lo, hi]` 等分成
若干个桶，**桶顺序打乱后轮转取用**，每个桶内再均匀随机取值，于是

- 每连续 `bins` 次采样，各桶刚好各取一次（长期严格等量）；
- 桶内连续取值，面积不会退化成几个固定档位；
- 顺序是打乱的，不会出现「面积从小到大周期变化」的可见规律。

批量生成用线程池并发调用同一个 `Preprocess`，采样本类必须线程安全
（内部用锁保护队列）。
"""

from __future__ import annotations

import random
import threading


class AreaSampler:
  """在 `[lo, hi]` 上做分桶轮转的均衡采样（线程安全）。

  Args:
      lo: 面积下限（含）。
      hi: 面积上限（含）；会与 `lo` 自动排序。
      bins: 分桶数量；越大越平稳（建议 8~16）。
      seed: 随机种子，便于测试复现；None 表示不固定。

  Attributes:
      lo (float): 面积下限。
      hi (float): 面积上限。
      bins (int): 分桶数量。
  """

  def __init__(self, lo: float, hi: float, bins: int = 10,
               seed: int | None = None) -> None:
    self.lo, self.hi = sorted((float(lo), float(hi)))
    self.bins = max(1, int(bins))
    self._rng = random.Random(seed)
    self._lock = threading.Lock()
    self._queue: list[int] = []

  def _refill(self) -> None:
    """把 0 ~ bins-1 打乱后重新入队（调用方需持锁）。"""
    idx = list(range(self.bins))
    self._rng.shuffle(idx)
    self._queue = idx

  def sample(self) -> float:
    """取一个目标面积。

    Returns:
        落在 `[lo, hi]` 内的面积；桶轮转保证长期各桶等量。
    """
    with self._lock:
      if not self._queue:
        self._refill()
      bucket = self._queue.pop()
      step = (self.hi - self.lo) / self.bins
      u = self._rng.random()
      return self.lo + (bucket + u) * step

  def sample_many(self, n: int) -> list[float]:
    """连续取 `n` 个目标面积（不重复用同一桶，尽量贴近区间内均匀铺开）。

    Args:
        n: 需要的数量。

    Returns:
        长度为 `n` 的目标面积列表。
    """
    return [self.sample() for _ in range(max(0, int(n)))]

  def __repr__(self) -> str:  # pragma: no cover - 仅调试用
    return f"AreaSampler(lo={self.lo:.1f}, hi={self.hi:.1f}, bins={self.bins})"

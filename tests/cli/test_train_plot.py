"""`train_plot.py` 的 `--pick` 序号解析与 argv 预处理测试（不画图）。"""

from __future__ import annotations

import pytest

from src.cli.train_plot import _normalize_argv, parse_pick


def test_parse_pick_positive_list() -> None:
  assert parse_pick("1,2,3", 5) == [0, 1, 2]


def test_parse_pick_negative_list() -> None:
  """-1 = 最新的一张（按时间从旧到新编号）"""
  assert parse_pick("-1,-2,-3", 5) == [4, 3, 2]


def test_parse_pick_slice_includes_both_ends() -> None:
  """2:-1 = 第 2 张到最后一张（右端包含，不像 Python 那样开区间）"""
  assert parse_pick("2:-1", 5) == [1, 2, 3, 4]
  assert parse_pick(":3", 5) == [0, 1, 2]
  assert parse_pick("3:", 5) == [2, 3, 4]


def test_parse_pick_mixed_and_dedup() -> None:
  assert parse_pick("1,3:-1,-1", 4) == [0, 2, 3]


def test_parse_pick_single_recent() -> None:
  assert parse_pick("-1", 7) == [6]


def test_parse_pick_tolerates_spaces() -> None:
  assert parse_pick(" 1 , 3 ", 4) == [0, 2]


@pytest.mark.parametrize("spec", ["0", "6", "-6", "3:2", "abc", ""])
def test_parse_pick_rejects_bad(spec: str) -> None:
  with pytest.raises(ValueError):
    parse_pick(spec, 5)


def test_normalize_argv_rewrites_negative_pick() -> None:
  """`--pick -1,-2` 会被 argparse 当成选项名，预处理成等号形式"""
  assert _normalize_argv(["--pick", "-1,-2", "--no-show"]) == [
      "--pick=-1,-2", "--no-show"]


def test_normalize_argv_keeps_normal_pick() -> None:
  """正数 / 切片不需要改写，其他参数也不动"""
  assert _normalize_argv(["--pick", "1,2", "--last", "3"]) == [
      "--pick", "1,2", "--last", "3"]

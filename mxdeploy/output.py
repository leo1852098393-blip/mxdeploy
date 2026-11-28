"""机器可读输出：JSON 必须原样输出。

rich 的 Console.print 会按终端宽度对文本换行，并可能插入换行符到字符串中间，
导致 JSON 结构被破坏（CI / 脚本解析会直接失败）。
因此所有 --format json 的输出统一走这里，绕开 rich 渲染。
"""

from __future__ import annotations

import json
from typing import Any


def to_json(data: Any) -> str:
    """序列化为 JSON 字符串（保留中文，不转义）。"""
    return json.dumps(data, ensure_ascii=False, indent=2)


def print_json(data: Any) -> None:
    """原样打印 JSON，不做任何样式化或换行处理。"""
    print(to_json(data))

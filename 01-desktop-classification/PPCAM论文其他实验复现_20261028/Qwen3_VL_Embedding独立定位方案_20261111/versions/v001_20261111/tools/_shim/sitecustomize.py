"""让 pip 在 DSH 沙箱下可用（只补 mkdtemp）。

问题：沙箱拒绝访问以 0o700 创建的目录——``os.mkdir(p)`` 正常，
``os.mkdir(p, 0o700)`` 之后连创建者自己都读不到（WinError 5）。
``tempfile.mkdtemp`` 内部正是 0o700，于是 pip 解压 wheel 失败。

**不要**补 ``mkstemp``：scipy 的 MessageStream 依赖它原有的行为，
替换后 ``import scipy.stats`` 会直接抛 ``TypeError: Expected bytes, got str``。

用法：把本目录加入 PYTHONPATH。**只在跑 pip / pytest 时加**，
跑模型时不要加，避免任何行为差异。
"""

from __future__ import annotations

import os
import tempfile
import uuid

_orig_mkdtemp = tempfile.mkdtemp


def _mkdtemp(suffix: str | None = None, prefix: str | None = None, dir: str | None = None) -> str:
    suffix = suffix or ""
    prefix = prefix or tempfile.gettempprefix()
    parent = dir or tempfile.gettempdir()
    for _ in range(100):
        path = os.path.join(parent, f"{prefix}{uuid.uuid4().hex[:10]}{suffix}")
        try:
            os.mkdir(path)          # 关键：不传 0o700
            return path
        except FileExistsError:
            continue
    return _orig_mkdtemp(suffix=suffix, prefix=prefix, dir=dir)


tempfile.mkdtemp = _mkdtemp

"""测试公共配置。

沙箱注意：pytest 的 ``tmp_path`` 与 ``tempfile.mkdtemp`` 都会以 0o700 创建目录，
在 Windows 受限令牌下会变成不可读/不可写/不可删（WinError 5）。因此本测试套件
一律使用 ``workdir`` fixture：在项目内用默认权限创建目录，测试结束自动清理。
"""

import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def workdir():
    base = ROOT / ".test_tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = base / uuid.uuid4().hex
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

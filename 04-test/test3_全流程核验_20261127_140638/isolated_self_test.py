from pathlib import Path
import os
import runpy

audit = Path(__file__).resolve().parent
project = Path(r"D:\test\test3\code")
runpy.run_path(str(project / "aurora_qwen" / "run.py"))
from aurora_qwen import tests

tests.TEST_DIR = audit / "tmp" / "self_tests"
tests.run_tests(lora_interface=True)
(audit / "self_test_passed.txt").write_text("All self-tests passed. See logs/06_self_test.log.\n", encoding="utf-8")

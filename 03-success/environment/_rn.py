import sys
from pathlib import Path
p = Path(r"D:\success\AuroraAlign-MSP\src\msp_utils\common.py")
s = p.read_text(encoding="utf-8")
s = s.replace('ROOT = Path(__file__).resolve().parents[2]', 'ROOT = Path(__file__).resolve().parents[2]')
p.write_text(s, encoding="utf-8")
print("renamed")

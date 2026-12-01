from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\phase3_text_grounding.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    sys.path.insert(0, str(AURORA / "src"))\n    from semantic.qwen_encoder import get_encoder',
              '    sys.path.insert(0, str(AURORA / "src"))\n    sys.path.insert(0, "D:/success/GeoAurora-VL/src")\n    from semantic.qwen_encoder import get_encoder')
p.write_text(s, encoding="utf-8")
print("ok")

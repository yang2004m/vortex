from pathlib import Path
p = Path(r"D:\success\AuroraAlign-MSP\experiments\phase1_pairing.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''         md_table([[s, f"{stats['count_match_ok'][s]}/{stats['n_regions_with_match']}")
                   for s in stats["count_match_ok"]],''',
'''         md_table([[s, f"{stats['count_match_ok'][s]}/{stats['n_regions_with_match']}"]
                   for s in stats["count_match_ok"]],''')
p.write_text(s, encoding="utf-8")
print("ok")

from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")
old = '''    lines = []
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u6781\u7b80\u7c7b\u522b\u6587\u672c\uff1a\u0394R@5@0.5 = {d_t0_t1.get('delta', np.nan):+.3f}\uff0c"
                 f"{verdict(d_t0_t1)}")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u901a\u7528\u89c6\u89c9\u6587\u672c\uff1a\u0394 = {d_t0_t2.get('delta', np.nan):+.3f}\uff0c{verdict(d_t0_t2)}")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u968f\u673a\u539f\u578b\uff1a\u0394 = {d_t0_t4.get('delta', np.nan):+.3f}\uff0c{verdict(d_t0_t4)}")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u53ef\u5b66\u4e60\u539f\u578b\uff1a\u0394 = {d_t0_t5.get('delta', np.nan):+.3f}\uff0c{verdict(d_t0_t5)}")'''
new = '''    C = load_contrasts()
    lines = []
    lines.append("- **\u4ee5\u4e8b\u4ef6\u7ea7\u914d\u5bf9\u4e3a\u51c6**\uff08Mean Best IoU@5\uff0c\u4e0e\u8868\u4e2d\u7684 R@5 \u7ed3\u8bba\u65b9\u5411\u4e00\u81f4\uff09\uff1a")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u6781\u7b80\u7c7b\u522b\u6587\u672c\uff08C3\uff09\uff1a{ctext(C, 'C3_minimal_vs_scientific')}")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u968f\u673a\u56fa\u5b9a\u539f\u578b\uff08C5\uff09\uff1a{ctext(C, 'C5_random_vs_scientific')}")
    lines.append(f"- \u79d1\u5b66\u6587\u672c vs \u8bcd\u5e8f\u6253\u4e71\uff08C6\uff09\uff1a{ctext(C, 'C6_sci_vs_shuffled')}")
    lines.append("")
    lines.append(f"- \u6298\u7ea7\u53c2\u8003\uff08R@5@IoU0.5\uff09\uff1aT1 {d_t0_t1.get('mean_a', np.nan):.3f} / T0 {d_t0_t1.get('mean_b', np.nan):.3f}\uff08\u0394 = {d_t0_t1.get('delta', np.nan):+.3f}\uff09\uff1b"
                 f"T2 {d_t0_t2.get('mean_a', np.nan):.3f} / T0 {d_t0_t2.get('mean_b', np.nan):.3f}\uff1b"
                 f"T4 {d_t0_t4.get('mean_a', np.nan):.3f} / T0 {d_t0_t4.get('mean_b', np.nan):.3f}\uff1b"
                 f"T5 {d_t0_t5.get('mean_a', np.nan):.3f} / T0 {d_t0_t5.get('mean_b', np.nan):.3f}")'''
assert old in s
s = s.replace(old, new, 1)

old_gate = '''                 "\u5426\u5219\u5fc5\u987b\u6539\u5199\u6210"
                 "\u201c\u89c6\u89c9\u2014\u8bed\u8a00\u5bf9\u9f50\u6846\u67b6 + \u53d7\u63a7\u6587\u672c\u6d88\u878d\u201d\uff0c\u5e76\u628a\u79d1\u5b66\u6587\u672c\u5b9a\u4f4d\u4e3a\u4e00\u79cd**\u53ef\u66ff\u6362\u7684\u6761\u4ef6\u8f93\u5165**\u3002")'''
new_gate = '''                 "\u5426\u5219\u5fc5\u987b\u6539\u5199\u6210"
                 "\u201c\u89c6\u89c9\u2014\u8bed\u8a00\u5bf9\u9f50\u6846\u67b6 + \u53d7\u63a7\u6587\u672c\u6d88\u878d\u201d\uff0c\u5e76\u628a\u79d1\u5b66\u6587\u672c\u5b9a\u4f4d\u4e3a\u4e00\u79cd**\u53ef\u66ff\u6362\u7684\u6761\u4ef6\u8f93\u5165**\u3002"
                 "\u5f53\u524d\u5b9e\u6d4b\uff1a\u4e8b\u4ef6\u7ea7 \u0394IoU \u5747\u63a5\u8fd1 0 \u4e14 CI \u542b 0\uff0c"
                 "\u56e0\u6b64 **Gate 1 \u4e0d\u6210\u7acb**\uff1b\u4e14 \u00a77 \u7684\u6587\u672c\u2014\u6587\u672c\u76f8\u4f3c\u5ea6\u663e\u793a\uff0c"
                 "\u8fd9\u4e9b\u6761\u4ef6\u5728\u5d4c\u5165\u7a7a\u95f4\u91cc\u672c\u6765\u5c31\u662f\u51e0\u4e4e\u540c\u4e00\u4e2a\u65b9\u5411\u3002")'''
assert old_gate in s
s = s.replace(old_gate, new_gate, 1)
p.write_text(s, encoding="utf-8")
print("ok")

from pathlib import Path
p = Path(r"D:\success\AuroraAlign\experiments\write_reports.py")
s = p.read_text(encoding="utf-8")
anchor = "    L += lines\n    L += text_similarity_section()"
add = ('    L += lines\n'
       '    L.append("")\n'
       '    L.append("**\u5f53\u524d\u5b9e\u6d4b**\uff1a\u4e0a\u8ff0\u4e09\u7ec4\u4e8b\u4ef6\u7ea7\u5bf9\u6bd4\u7684 95% CI \u5168\u90e8\u542b 0\uff0c"\n'
       '             "\u4e14 \u00a77 \u7684\u6587\u672c\u2014\u6587\u672c\u76f8\u4f3c\u5ea6\u8868\u660e\u8fd9\u4e9b\u6761\u4ef6\u5728\u5d4c\u5165\u7a7a\u95f4\u91cc"\n'
       '             "\u51e0\u4e4e\u662f\u540c\u4e00\u4e2a\u65b9\u5411\uff0c\u56e0\u6b64 **Gate 1 \u4e0d\u6210\u7acb**\u3002")\n'
       '    L += text_similarity_section()')
assert anchor in s
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8")
print("ok")

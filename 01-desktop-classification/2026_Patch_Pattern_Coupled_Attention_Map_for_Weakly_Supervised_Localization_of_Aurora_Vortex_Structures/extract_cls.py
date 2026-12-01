"""Extract elsarticle.cls from elsarticle.dtx and copy template files."""
import re
import shutil
import os

SRC = r"D:\Study\Elsevier\elsarticle\elsarticle"
DST = r"D:\Study\Elsevier\converted_latex"

# 1. Extract .cls from .dtx
with open(os.path.join(SRC, "elsarticle.dtx"), "r", encoding="utf-8", errors="replace") as f:
    dtx = f.read()

# Find the <*class>...</class> section
match = re.search(r'%<\*class>\n(.*?)%</class>', dtx, re.DOTALL)
if match:
    class_content = match.group(1)
    # Remove the leading %% comment markers and keep the actual code
    lines = class_content.split('\n')
    cleaned = []
    for line in lines:
        if line.startswith('%%') and not line.startswith('%% '):
            # Keep lines that start with %% but have content
            stripped = line[2:].lstrip()
            if stripped:
                cleaned.append(stripped)
        elif line.startswith('%% '):
            # Comment line, skip
            continue
        else:
            cleaned.append(line)
    cls_text = '\n'.join(cleaned)
    with open(os.path.join(DST, "elsarticle.cls"), "w", encoding="utf-8") as f:
        f.write(cls_text)
    print(f"Extracted elsarticle.cls: {len(cls_text)} chars, {len(cls_text.splitlines())} lines")
else:
    print("ERROR: Could not find class section in dtx!")

# 2. Copy template files
files_to_copy = [
    "elsarticle-harv.bst",
    "elsarticle-num.bst",
    "elsarticle-num-names.bst",
    "elsarticle.dtx",
    "elsarticle.ins",
    "README",
    "changelog.txt",
]
for fname in files_to_copy:
    src = os.path.join(SRC, fname)
    dst = os.path.join(DST, fname)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"Copied: {fname}")
    else:
        print(f"WARNING: {fname} not found")

print("Done extracting template files.")

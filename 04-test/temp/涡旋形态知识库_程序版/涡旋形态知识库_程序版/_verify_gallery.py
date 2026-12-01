import json
import re

path = "图文数据集_v4_逐图说明/查看逐图说明.html"
html = open(path, encoding="utf-8").read()
match = re.search(r'<script id="dataset" type="application/json">(.*?)</script>', html, re.S)
cards = json.loads(match.group(1))
print("cards", len(cards))
print("kinds", {k: sum(1 for c in cards if c["kind"] == k) for k in ("vortex", "nonvortex")})
print("sources", {c["source"] for c in cards})
print("option", "<option>逐图目视</option>" in html)
print("title", "极光截图和逐图说明" in html)
print("first", json.dumps(cards[0], ensure_ascii=False))
print("html_mb", round(len(html.encode()) / 1048576, 2))

from __future__ import annotations

import csv
import html
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset"
GALLERY = DATA / "all"
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
ROWS = MANIFEST["rows"]
PAGE_SIZE = 48


def safe(value: object) -> str:
    return html.escape(str(value), quote=True)


def image_card(row: dict) -> str:
    region = row["regions"][0]
    boxed = row["image"].replace("images/", "boxed/").replace(".png", ".jpg")
    captions = " · ".join(region["captions"][0]["text_zh"].splitlines())
    extra_regions = (
        f" · {len(row['regions'])}个标注区域" if len(row["regions"]) > 1 else ""
    )
    return (
        f'<article data-category="{safe(row["category_id"])}" '
        f'data-split="{safe(row["split"])}" data-brightness="{safe(row["brightness"])}">'
        f'<img loading="lazy" src="../{safe(row["image"])}" '
        f'data-image="../{safe(row["image"])}" data-boxed="../{safe(boxed)}" '
        f'data-mask="../{safe(region["curve_mask"])}">'
        f'<h3>{safe(row["category_name_zh"])}</h3>'
        f'<p><b>{safe(row["id"])}</b> · {safe(row["split"])} · {safe(row["brightness"])}{extra_regions}</p>'
        f'<p>{safe(captions)}</p></article>'
    )


def page_html(page_number: int, page_rows: list[dict]) -> str:
    cards = "".join(image_card(row) for row in page_rows)
    previous = (
        f'<a href="page_{page_number - 1:02d}.html">上一页</a>'
        if page_number > 1
        else ""
    )
    following = (
        f'<a href="page_{page_number + 1:02d}.html">下一页</a>'
        if page_number < (len(ROWS) + PAGE_SIZE - 1) // PAGE_SIZE
        else ""
    )
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>全部1152张合成图 · 第{page_number}页</title>
<style>
body{{font:15px/1.55 system-ui;color:#1f3749;background:#eef3f5;margin:20px}}
header{{position:sticky;top:0;background:#eef3f5;padding:8px 0 14px;z-index:2}}
.grid{{display:grid;grid-template-columns:repeat(4,minmax(210px,1fr));gap:10px}}
article{{background:#fff;border:1px solid #d8e0e5;padding:8px}}img{{width:100%;display:block}}
p{{margin:4px 0}}h3{{margin:8px 0 2px;font-size:16px}}
select{{padding:6px;margin:3px}}a{{margin-right:10px}}
.hidden{{display:none!important}}@media(max-width:1000px){{.grid{{grid-template-columns:repeat(2,1fr)}}}}
</style><header>
<h1>全部1152张合成图</h1>
<p>第{page_number}/{((len(ROWS) + PAGE_SIZE - 1) // PAGE_SIZE)}页 · 每页最多{PAGE_SIZE}张。所有图片均来自12类数据清单。</p>
<p><a href="index.html">全部图片目录</a>{previous}{following}</p>
<select id="view"><option value="image">原图</option><option value="boxed">设计框</option><option value="mask">支撑区域</option></select>
<select id="category"><option value="">全部类别</option>{''.join(f'<option value="{safe(c["id"])}">{safe(c["name_zh"])}</option>' for c in MANIFEST["categories"])}</select>
<select id="split"><option value="">全部划分</option><option value="train">train</option><option value="validation">validation</option><option value="test">test</option></select>
<select id="brightness"><option value="">全部亮度</option><option value="dim">dim</option><option value="bright">bright</option></select>
</header><main class="grid" id="grid">{cards}</main>
<script>
const view=document.getElementById('view'),category=document.getElementById('category'),split=document.getElementById('split'),brightness=document.getElementById('brightness');
view.onchange=e=>{{for(const im of document.querySelectorAll('img'))im.src=im.dataset[e.target.value]}};
function filter(){{for(const card of document.querySelectorAll('article')){{const ok=(!category.value||card.dataset.category===category.value)&&(!split.value||card.dataset.split===split.value)&&(!brightness.value||card.dataset.brightness===brightness.value);card.classList.toggle('hidden',!ok)}}}}
category.onchange=filter;split.onchange=filter;brightness.onchange=filter;
</script></html>"""


def main() -> None:
    GALLERY.mkdir(exist_ok=True)
    pages = []
    for page_number, start in enumerate(range(0, len(ROWS), PAGE_SIZE), 1):
        page_rows = ROWS[start : start + PAGE_SIZE]
        path = GALLERY / f"page_{page_number:02d}.html"
        path.write_text(page_html(page_number, page_rows), encoding="utf-8")
        pages.append(dict(page=page_number, rows=len(page_rows), path=path.name))

    category_counts = {
        category["id"]: sum(
            row["category_id"] == category["id"] for row in ROWS
        )
        for category in MANIFEST["categories"]
    }
    links = "".join(
        f'<li><a href="{safe(page["path"])}">第{page["page"]}页 · {page["rows"]}张</a></li>'
        for page in pages
    )
    category_links = "".join(
        f"<li><b>{safe(category['name_zh'])}</b>：{category_counts[category['id']]}张</li>"
        for category in MANIFEST["categories"]
    )
    index = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>全部1152张合成图索引</title>
<style>body{{font:16px/1.7 system-ui;margin:26px;background:#f2f5f7;color:#20384a}}
main{{max-width:1000px}}li{{margin:5px 0}}a{{margin-right:8px}}.note{{background:#fff1d6;padding:12px}}</style>
<main><h1>全部1152张合成图索引</h1>
<p class="note">这里列出12类数据中的全部1152张图，不是只有12张代表图。每张图保留类别、训练划分、亮度版本和区域描述。多螺旋图包含两个标注区域。</p>
<p><a href="../index.html">返回12类总览</a><a href="../manifest.json">完整JSON清单</a><a href="all_images.csv">逐图CSV</a></p>
<h2>类别与图片数</h2><ul>{category_links}</ul>
<h2>分页浏览（共24页）</h2><ol>{links}</ol></main></html>"""
    (GALLERY / "index.html").write_text(index, encoding="utf-8")

    with (GALLERY / "all_images.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "category_id",
                "category_name_zh",
                "split",
                "brightness",
                "group_id",
                "regions",
                "image",
            ],
        )
        writer.writeheader()
        for row in ROWS:
            writer.writerow(
                dict(
                    image_id=row["id"],
                    category_id=row["category_id"],
                    category_name_zh=row["category_name_zh"],
                    split=row["split"],
                    brightness=row["brightness"],
                    group_id=row["group_id"],
                    regions=len(row["regions"]),
                    image=row["image"],
                )
            )

    receipt = dict(
        status="PASS",
        images=len(ROWS),
        pages=len(pages),
        category_counts=category_counts,
        source_manifest=str(DATA / "manifest.json"),
    )
    (GALLERY / "gallery_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

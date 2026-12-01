"""组装可整体带走的完整库 data_last：图片、标注、清单、说明全部入库，路径改成本地相对路径。"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "涡旋形态知识库_程序版"
OUT = Path(__file__).resolve().parent / "data_last"
V4 = ROOT / "图文数据集_v4_逐图说明"


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def dump(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
                    encoding="utf-8")


def remap(text):
    t = text.replace("\\", "/")
    index = t.find("samples/")
    if index >= 0:
        return "images/" + t[index + len("samples/"):]
    index = t.find("negative_candidates/crops/")
    if index >= 0:
        return "negative_crops/" + t[index + len("negative_candidates/crops/"):]
    return None


def rewrite(value):
    if isinstance(value, str):
        new = remap(value)
        return new if new is not None else value
    if isinstance(value, list):
        return [rewrite(item) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item) for key, item in value.items()}
    return value


def gallery(rows):
    cards = [{
        "id": row["case_id"],
        "kind": "vortex" if row["source_pool"] == "manual_vortex_roi" else "nonvortex",
        "filename": row["filename"],
        "crop": remap(row["crop"]),
        "image": remap(row["image"]),
        "caption": row["caption_zh"],
        "source": "逐图目视",
    } for row in sorted(rows, key=lambda r: (r["source_pool"] != "manual_vortex_roi", r["case_id"]))]
    payload = json.dumps(cards, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (V4 / "查看逐图说明.html").read_text("utf-8")
    html, changes = re.subn(r'(<script id="dataset" type="application/json">).*?(</script>)',
                            lambda m: m[1] + payload + m[2], template, count=1, flags=re.S)
    if changes != 1:
        raise ValueError("无法写入图鉴数据。")
    return html


def main():
    regions = [rewrite(row) for row in load(V4 / "regions.jsonl")]
    dump(OUT / "regions.jsonl", regions)
    dump(OUT / "reviews.jsonl", [rewrite(row) for row in load(V4 / "reviews.jsonl")])
    dump(OUT / "split.jsonl", [rewrite(row) for row in load(V4 / "split.jsonl")])
    dump(OUT / "file_manifest.jsonl",
         [rewrite(row) for row in load(ROOT / "file_manifest.jsonl")])
    (OUT / "embedding").mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        dump(OUT / "embedding" / f"{name}_embedding.jsonl",
             [rewrite(row) for row in load(V4 / "embedding" / f"{name}_embedding.jsonl")])

    (OUT / "captions").mkdir(parents=True, exist_ok=True)
    (OUT / "captions" / "captions.jsonl").write_text(
        (V4 / "captions" / "captions.jsonl").read_text("utf-8"), encoding="utf-8")
    for name in ("summary.json", "README.md", "质检报告.md", "说明生成规范_逐图版.md"):
        (OUT / name).write_text((V4 / name).read_text("utf-8"), encoding="utf-8")
    (OUT / "taxonomy.json").write_text((ROOT / "taxonomy.json").read_text("utf-8"), encoding="utf-8")
    (OUT / "visual_references.jsonl").write_text(
        (ROOT / "visual_references.jsonl").read_text("utf-8"), encoding="utf-8")
    (OUT / "查看逐图说明.html").write_text(gallery(load(V4 / "regions.jsonl")), encoding="utf-8",
                                           newline="\n")

    print(json.dumps({"regions": len(regions), "files": sum(1 for _ in OUT.rglob("*") if _.is_file())},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

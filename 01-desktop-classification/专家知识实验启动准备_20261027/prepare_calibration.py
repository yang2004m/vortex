"""Prepare a CPU-only calibration packet; never create training labels or launch a model."""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone, timedelta
import base64
import csv
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
AUDIT = ROOT / "annotations_all适用性核查_20261027"
PLAN = ROOT / "专家证据少样本与抗误导_训练方案_20261027"
SOURCE = Path("D:/classification/annotations_all")
OUT = HERE / "校准包24张"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(p, rows):
    assert rows
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_json(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def check_sources(manifest):
    for r in manifest:
        assert digest(Path(r["path"])) == r["sha256"], r["path"]


audit = json.loads((AUDIT / "核查结果.json").read_text(encoding="utf-8"))
check_sources(audit["source_manifest"])
expert = load_csv(AUDIT / "专家复核候选清单.csv")
blocked = {r["base_id"] for r in audit["same_base_label_conflicts"]}
scope_disagreements = {Path(r["source"]).stem for r in load_csv(AUDIT / "old_label_scope_disagreements.csv")}
eligible = [r for r in expert if r["same_date_as_old_development"] == "False"
            and r["original_group"] not in blocked and r["original_group"] not in scope_disagreements]
assert len(eligible) == 102

# Sampling strata are existing record wording, never newly assigned semantic truth.
# Choose the smaller strata first, all by SHA, with at most one original per date.
quotas = [("卷曲／折叠易混淆，保留候选", 2), ("形态支持涡旋", 6),
          ("易混淆，保留非涡旋原标签", 6), ("可见形态不支持涡旋", 6),
          ("涡旋候选／易混淆，需复核", 4)]
picked = []
used_dates = set()
for verdict, quota in quotas:
    choices = sorted((r for r in eligible if r["verdict"] == verdict), key=lambda r: r["image_sha256"])
    n = 0
    for r in choices:
        if r["date"] in used_dates:
            continue
        picked.append(r)
        used_dates.add(r["date"])
        n += 1
        if n == quota:
            break
    assert n == quota, (verdict, n, quota)
picked.sort(key=lambda r: r["image_sha256"])
assert len(picked) == len(used_dates) == 24
assert len({r["original_group"] for r in picked}) == 24

# This is a fixed annotation workload, not a model-selected evidence subset.
detail_quotas = {"形态支持涡旋": 6, "可见形态不支持涡旋": 4,
                 "易混淆，保留非涡旋原标签": 4, "卷曲／折叠易混淆，保留候选": 2}
detailed = set()
for verdict, quota in detail_quotas.items():
    detailed.update(r["image_sha256"] for r in [x for x in picked if x["verdict"] == verdict][:quota])
assert len(detailed) == 16

records = json.loads((SOURCE / "annotations.json").read_text(encoding="utf-8-sig"))["images"]
by_source = {r["source"]: r for r in records}
OUT.mkdir(exist_ok=False)
(OUT / "原图").mkdir()
(OUT / "来源留底").mkdir()
shutil.copyfile(PLAN / "知识卡待审草案.csv", OUT / "知识卡待审草案.csv")
cards = load_csv(OUT / "知识卡待审草案.csv")
card_map = {c["知识ID"]: c for c in cards}
assert len(cards) == 12 and all("待人工审核" in c["确认状态"] for c in cards)

image_rows, region_rows, applicability_rows, provenance_rows = [], [], [], []
sections = []
for i, idx in enumerate(picked, 1):
    r = by_source[idx["source"]]
    assert r["manual"] and r["variant"] == "original"
    case = f"C{i:02d}"
    image_id = "I" + idx["image_sha256"][:20]
    svg = SOURCE / idx["source_svg"]
    tree = ET.fromstring(svg.read_text(encoding="utf-8"))
    im = tree.find("{http://www.w3.org/2000/svg}image")
    assert im is not None
    href = im.attrib.get("href", im.attrib.get("{http://www.w3.org/1999/xlink}href", ""))
    assert href.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(href.split(",", 1)[1], validate=True)
    assert hashlib.sha256(raw).hexdigest() == idx["image_sha256"] == r["source_sha256"]
    jpeg = OUT / "原图" / (image_id + ".jpg")
    jpeg.write_bytes(raw)
    assert digest(jpeg) == r["source_sha256"]
    boxes = r["boxes"]
    assert boxes
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        assert 0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"]
    # Prior reasons remain reference material; no revised statement is expert-certified here.
    first_sentence = re.split(r"[。\n]", r.get("reason", ""), maxsplit=1)[0]
    clauses = re.split(r"[；;]", first_sentence)
    clean_draft = "；".join(x for x in clauses if not re.search(r"原标签|目录|类别为|标签[01]|保留.{0,5}标签", x)).strip()
    if re.search(r"原标签|目录|标签[01]|类别为", clean_draft):
        clean_draft = ""
    if clean_draft:
        clean_draft += "。"
    detail = idx["image_sha256"] in detailed
    image_rows.append({"校准编号": case, "图片ID": image_id, "无框原图": str(jpeg),
                       "图像SHA256": r["source_sha256"], "日期": idx["date"],
                       "数据角色": "训练规范校准专用_不可用于独立测试", "原有复核深度": idx["tier"],
                       "原有结论_仅作历史参考": idx["verdict"], "已有候选框数": len(boxes),
                       "本次详细证据任务": "是" if detail else "否", "本次人工确认状态": "待确认"})
    provenance_rows.append({"校准编号": case, "图片ID": image_id, "原始来源": r["source"],
                            "原目录图像标签_非新区域真值": r["input_label"],
                            "原始帧组": idx["original_group"], "原SVG": str(svg), "原SVG_SHA256": digest(svg),
                            "原理由完整留底": r.get("reason", ""), "原图结论": r["analysis_verdict"],
                            "旧精确SHA角色": idx["old_exact_sha_role"],
                            "与旧开发同日期": False, "同源变体类别冲突": False, "旧框范围分歧": False})
    box_lines = []
    for j, b in enumerate(boxes, 1):
        region_id = f"{case}_R{j}"
        xyxy = b["xyxy"]
        region_rows.append({"区域ID": region_id, "图片ID": image_id, "校准编号": case,
                            "x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3],
                            "本次区域判断_是或否或证据不足": "", "本次框质量": "",
                            "原图理由摘录草稿_待核逐框适用": clean_draft,
                            "本次确认的可见理由": "", "证据位置_原图xyxy或点": "",
                            "无法确定的原因": "", "详细证据任务": "是" if detail else "否",
                            "标注者": "", "本次确认时间": "", "确认状态": "待确认"})
        for kid in ("K01", "K02", "K09"):
            c = card_map[kid]
            applicability_rows.append({"区域ID": region_id, "图片ID": image_id, "知识ID": kid,
                                       "知识版本": c["版本"], "卡片草案SHA256": hashlib.sha256(c["规则草案"].encode("utf-8")).hexdigest(),
                                       "知识草案": c["规则草案"], "适用或不适用或无法判断": "",
                                       "条件证据_支持或不符或证据不足": "", "依据位置或说明": "",
                                       "标注者": "", "本次确认时间": "", "确认状态": "待确认",
                                       "条目性质": "所有区域同样列出三条检查项_不是逐图知识适用性标签"})
        box_lines.append(f"- {region_id}：原图坐标 `{xyxy}`；区域判断：____；框质量：____。")
    sections.append(f"""## {case}（{'详细证据任务' if detail else '基本校准任务'}）

![{case}无框原图]({jpeg.as_posix()})

图像尺寸：{r['width']}×{r['height']}。下列框只是原有检查范围，不能从框的存在推定是正例。

{chr(10).join(box_lines)}

原记录结论，仅作校准参考：{idx['verdict']}。

原图理由摘录草稿，需确认是否适合此框：{clean_draft or '请参阅来源留底；没有自动填入理由。'}

请填写：区域是／否／证据不足；框是否合适。详细任务再确认一句可见理由，并在必要时补一个证据小框或点。已有框能直接覆盖所述依据时，可确认沿用，不要求重画。

另在知识适用性表中检查K01、K02、K09；三条对所有区域相同，不表示它们已被认定适用。其他规则可按实际增加，不能为了填满而作确定判断。

""")

save_csv(OUT / "24张校准清单.csv", image_rows)
save_csv(OUT / "区域待确认.csv", region_rows)
save_csv(OUT / "知识适用性待确认.csv", applicability_rows)
save_csv(OUT / "来源留底" / "原记录与来源.csv", provenance_rows)
(OUT / "逐图确认册.md").write_text("""# 24张训练规范校准册

本册复用您或领域人员先前实际复核的原图、框和理由。新任务的区域三态、细粒度证据与规则对应尚未确认，所有待填内容保留为空；没有自动制造专家标签。

这24张来自24个不同日期，均避开旧开发日期、同源变体类别冲突组及旧框范围分歧组。它们仅用于训练标注规范校准；一旦在此讨论或使用，就不作为新的盲测。日期不同仍不保证属于不同物理事件。

请先审核知识卡，再确认逐图内容；坐标为原图连续xyxy。无需把普通检查框全部重画成目标正框，不清楚时保留证据不足。来源标签及历史结论只供人校准，不能进入将来的模型输入。

""" + "\n".join(sections), encoding="utf-8")

status = {
    "state": "P0_CALIBRATION_PACKET_PREPARED_NOT_READY_FOR_GPU_TRAINING",
    "time_local": datetime.now(timezone(timedelta(hours=8))).isoformat(),
    "eligible_reviewed_originals": len(eligible), "eligible_dates": len({r['date'] for r in eligible}),
    "calibration_images": len(image_rows), "calibration_dates": len(used_dates),
    "existing_candidate_regions": len(region_rows), "detailed_images_designated": len(detailed),
    "new_region_labels_confirmed": 0, "knowledge_cards_pending": len(cards), "knowledge_cards_confirmed": 0,
    "applicability_rows_pending": len(applicability_rows),
    "raw_image_bytes_recovered_and_hash_verified": len(image_rows),
    "selected_old_development_date_overlaps": 0, "selected_variant_label_conflict_groups": 0,
    "selected_old_scope_disagreement_groups": 0,
    "new_training_code_written": False, "new_GPU_preflight_executed": False,
    "new_GPU_forwards": 0, "Qwen_updates": 0, "generations": 0, "F1_computed": False,
    "training_queue_created": False, "training_protocol_frozen": False,
    "source_data_modified": False, "new_holdout_set_created": False,
    "historical_training_overlap_allowed_for_P0_only": True,
    "sampling_strata_not_new_labels": dict(Counter(r['verdict'] for r in picked)),
    "required_before_P1": ["知识卡领域审核", "区域三态及详细证据确认", "规则适用性确认", "64张训练与独立开发小包固定",
                           "新训练实现与CPU检查", "有限GPU预检与时间估算", "冻结具体资源预算和执行协议"],
    "sampling_policy": "Existing-verdict strata with fixed quotas, SHA-order, one original per date; no model outputs used"
}
save_json(HERE / "启动检查结果.json", status)

(HERE / "开始前请看.md").write_text(f"""# 当前能否开始实验

2026-10-27核对结果：可以开始P0资料校准，完整P1训练尚未具备启动条件。现在没有运行新GPU实验，也没有排队自动启动。

本次已从116张经您确认复核的原图中筛出{len(eligible)}张可继续整理的候选，覆盖{len({r['date'] for r in eligible})}个日期；这个数字不是已完备的训练真值数量。

## 已替您完成

- 固定24张、24个日期的训练规范校准包；避开旧开发日期、同源变体类别冲突及旧框范围分歧。
- 从SVG无损提取24张无框原JPEG，逐张校验SHA一致；沿用{len(region_rows)}个现有检查框。
- 保存原始理由和来源。提供去除目录标签表述的理由摘录草稿，仍需确认逐框是否适合；未把文字结论自动改成新类别。
- 指定16张详细证据任务；其余8张只做基本规范校准。
- 复制12张待审知识卡；区域及规则适用性表均保留空白，没有制造专家答案。

## 您最少需要补充的内容

1. 审核知识卡：可用／修改／删除均可。K08关于“光带两端”的经验有待澄清，当前没有当作排除规则。K11、K12偏任务边界与标注规范，不能伪装成识别目标的充分条件。
2. 看24张校准册，逐框确认“是／否／证据不足”和框质量。原有理由正确且适合该框时可以直接沿用，无须重写长流程。
3. 对16张详细任务确认一句可见理由；已有局部框足够时沿用，只在位置不明确时补小框或点。
4. 检查每框列出的K01、K02、K09是否适用／不适用／无法判断。这三条只是统一检查项，不是程序给出的适用性答案；必要时可更换或添加规则。

打开“校准包24张/逐图确认册.md”看原图和已有框坐标，在“区域待确认.csv”“知识适用性待确认.csv”填写。两表可用Excel打开，但不要把空白批量填成否或不适用。标注时间填写实际确认时间，不回填过去时间。

24张规范明确后，再从其余可用资料扩展到64张训练和独立开发小包。完整新实验还需要训练实现、新GPU预检、实际耗时估算和冻结执行协议；之前B的1200步、24小时授权不自动套用到本方案。P1四组总1280次更新仍只是既有方案草案，不是已开跑任务。

## 为什么现在不能直接按开始键

当前要研究的是专家知识与视觉证据之间的对应及抗误导能力。现有“图像目录类别、候选框、整图理由”不能自动充当“每个区域的三态真值、依据位置、每条规则是否适用”。先补这层关系，才能区分模型学到可核查知识，还是学到目录类别及理由中的答案提示。

P0不要求先解决全部5475张或重画全部116张。24张只用于规范与训练准备，不用于独立测试。当前也没有新的封存盲测集。

本次未训练Qwen、未生成模型回答、未计算F1、未改动旧数据或实验。
""", encoding="utf-8")

# Verify actual new artifacts, blank new truth fields, source isolation, and unchanged sources.
assert all(not r['本次区域判断_是或否或证据不足'] for r in load_csv(OUT / '区域待确认.csv'))
assert all(not r['适用或不适用或无法判断'] for r in load_csv(OUT / '知识适用性待确认.csv'))
assert all(not r['本次确认时间'] for r in load_csv(OUT / '区域待确认.csv'))
assert len(list((OUT / '原图').glob('*.jpg'))) == 24
for p in [OUT / '24张校准清单.csv', OUT / '区域待确认.csv', OUT / '知识适用性待确认.csv']:
    with p.open(encoding='utf-8-sig', newline='') as f:
        all_rows = list(csv.reader(f))
    assert all(len(row) == len(all_rows[0]) for row in all_rows)
check_sources(audit['source_manifest'])
assert digest(OUT / '知识卡待审草案.csv') == digest(PLAN / '知识卡待审草案.csv')
receipt = dict(status)
receipt['artifact_checks'] = 'PASS:24 raw hashes,24 dates,blank new labels,no dev-date/conflict overlap,source hashes unchanged,rectangular CSV'
receipt['files'] = [{"path": str(p.relative_to(HERE)), "bytes": p.stat().st_size, "sha256": digest(p)}
                    for p in sorted(HERE.rglob('*')) if p.is_file() and p.name != 'completion_receipt.json']
save_json(HERE / 'completion_receipt.json', receipt)
print(json.dumps(status, ensure_ascii=True, indent=2))
print('P0 packet integrity PASS; no model training or GPU call.')

"""Prepare a result narrative and reproduction manifest; never train or mark acceptance."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PYTHON = r"D:\CodexEnvs\classification\python.exe"
SKILL_SCRIPT = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\references\roles\编程手\scripts\repro_manifest.py")


def sha(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            d.update(block)
    return d.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ref(path):
    path = Path(path)
    return {"path": str(path), "sha256": sha(path)}


def main():
    assert ROOT == Path(r"C:\Users\DeepLearningGroup\Desktop\classification\classification\几何引导PPCAM_20261017")
    backup = ROOT / "review" / "rendered_snapshot_pre_acceptance"
    backup.mkdir(exist_ok=True)
    for relative in ("reports/几何引导PPCAM报告.md", "reports/report_status.json", "process.json", "results/pipeline_status.json"):
        target = backup / Path(relative).name
        if not target.exists():
            shutil.copy2(ROOT / relative, target)
    original = (backup / "几何引导PPCAM报告.md").read_text(encoding="utf-8-sig")
    title, rest = original.split("\n", 1)
    lead = """
本轮未观察到定位改善。按照预先固定的第12轮权重、39图45框、无分类门控的PSA×SAF融合协议，原权重定位F1为4.76%，普通微调对照为6.02%，几何引导版为4.19%。几何版比配对对照低约1.84个百分点；分类准确率分别为80.82%、81.00%、80.64%。这是一轮单种子、小规模定位诊断中的数值结果，不是统计显著性或跨数据集结论。

几何辅助loss从首轮约0.92下降到约0.35，但没有转化为可用的定位收益。几何版融合图匹配到45个标注目标中的4个，另有142个误报框、41个漏检；预选案例也没有显示稳定的几何优势。因此，本轮实现不能作为“定位已经改善”的方案交付，也不能据此断定整个几何方向无效。
"""
    text = title + "\n" + lead + rest
    text = text.replace(
        "它不代替第12轮主结果，也未额外扫描best定位。详见results/evaluation/best_secondary.json。",
        "它不代替第12轮主结果，也未额外扫描best定位。普通微调best为第11轮（891/1095，81.37%），几何版best为第0轮（885/1095，80.82%，几何注入强度0）。这意味着本次几何微调没有超过其起点的分类验证准确率。详见results/evaluation/best_secondary.json。"
    )
    marker = "## 图表及复核"
    explanation = """## 案例观察与当前含义

6幅案例在推理前按路径固定选择，未挑选改善案例。逐图观察中，有的图碎片候选减少但框仍偏宽或错位；有的图PSA留下局部响应而SAF或融合图为零，仍然漏掉标注目标。自动脊线能够描出普通亮弧，也保留部分视场边缘和矩形角点响应。单凭脊线拟合不能区分“普通弧线”和“涡旋弧线”。

现有结果与“分类线索不足以保证定位到涡旋形态”的担忧相容，但没有独立证明模型采用了哪一种shortcut。当前数据也不足以确定失败来自几何提示噪声、耦合约束、优化方式或标注/评估差异。本次不在这39图上继续调参追分；若以后开展新试验，需要先另行明确验证设计，不能把本轮负结果改写为改善。

## 执行与恢复记录

两臂各12轮训练均完成。首次评估曾在Windows替换分类缓存JSON时遇到PermissionError；错误、日志和当时缓存已归档至review/failure_20261017_032337Z。确认原进程退出后，以完全相同的冻结源码/配置续跑，复用完整训练权重，评估与出图随后成功完成，没有重新训练或修改原始结果。原pipeline_stderr.log与results/failure.json保留为历史记录；最新状态见process.json及最终验收记录。

"""
    text = text.replace(marker, explanation + marker)
    text = text.replace(
        "所有正式图为600dpi PNG、嵌入TrueType的PDF、含可编辑文本SVG；",
        "10张报告图导出600dpi PNG，6张案例plate导出300dpi PNG；均另有嵌入TrueType的PDF和含可编辑文本SVG。"
    )
    text = text.replace(
        "当前实际读图状态为pending，最终验收需另外保存逐项结论和哈希。",
        "最终数值验收仍在进行。报告图和彩灰案例的逐项实际读图记录保存在review；最终交付是否完成以根目录final_acceptance.json为准，不以渲染时生成的pending快照代替实际复核。"
    )
    # Absolute links allow the desktop file viewer to show the actual local outputs.
    text = text.replace("../figures/", (ROOT / "figures").as_posix() + "/")
    cases = read(ROOT / "results/evaluation/preregistered_cases.json")
    manifest = read(ROOT / "results/evaluation/case_plates/manifest.json")
    pngs = [x for x in manifest if x["path"].endswith(".png") and x["role"] == "color image plate"]
    assert len(pngs) == 6
    text += "\n## 6幅预选定位对照\n\n每幅按行显示原权重、普通微调、几何引导；蓝色虚线为标注框，橙色实线为融合图候选框。几何提示与热图不是概率或人工空间真值。\n\n"
    for index, entry in enumerate(pngs, 1):
        text += f"- [预选案例{index}：{entry['case_id']}]({Path(entry['path']).as_posix()})\n"
    text += "\n复现命令、环境、参数与文件签名见results/复现清单.json；完整分类、四种定位图和两种门控均保存在results/evaluation。\n"
    (ROOT / "reports/几何引导PPCAM报告.md").write_text(text, encoding="utf-8")

    spec = importlib.util.spec_from_file_location("skill_repro_manifest", SKILL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = read(ROOT / "config.json")
    command = f'& \'{PYTHON}\' -B \'{ROOT / "code/run_experiment.py"}\' --run'
    manifest = module.build_manifest(
        [ROOT / "config.json", ROOT / "results/binding.json", ROOT / "results/input_manifest.csv", ROOT / "review/p1_acceptance.json", Path(config["source_checkpoint"])],
        config["seed"], config, command,
        ["torch", "torchvision", "timm", "numpy", "scipy", "matplotlib", "pandas", "scikit-learn", "Pillow"])
    manifest["scope"] = "Two paired 12-epoch arms from one common old checkpoint; no new training performed by this documentation script."
    manifest["working_directory"] = str(ROOT)
    manifest["executable"] = PYTHON
    manifest["source_binding"] = ref(ROOT / "results/binding.json")
    manifest["source_signature_count"] = len(read(ROOT / "results/binding.json")["source_sha256"])
    manifest["full_data_sha256"] = config["expected_data_sha256"]
    manifest["read_only_verification_command"] = f'& \'{PYTHON}\' -B \'{ROOT / "review/audit_geometry_results.py"}\''
    manifest["render_command"] = f'& \'{PYTHON}\' -B \'{ROOT / "code/report_geometry.py"}\''
    manifest["render_note"] = "Rendering reproduces the frozen generated snapshot. Final narrative and independent acceptance records are separate review outputs; do not blindly rerender over the accepted report."
    manifest["generation_helper"] = ref(SKILL_SCRIPT)
    manifest["documentation_script"] = ref(__file__)
    manifest["checkpoint_files"] = [ref(ROOT / "results/training" / arm / (kind + ".pt")) for arm in config["arms"] for kind in ("best", "final")]
    manifest["finalization_policy"] = "Requires independent numerical PASS, 32 actual color/grayscale reads, file and actual PDF-font PASS, and final documentation review before marking complete."
    output = ROOT / "results/复现清单.json"
    assert not output.exists(), "Preserve an existing reproduction manifest instead of overwriting it."
    write(output, manifest)
    write(ROOT / "review/documentation_preparation.json", {
        "at": datetime.now(timezone.utc).isoformat(), "status": "prepared_pending_final_acceptance",
        "script": ref(__file__), "report": ref(ROOT / "reports/几何引导PPCAM报告.md"),
        "reproduction_manifest": ref(output), "generated_report_snapshot": ref(backup / "几何引导PPCAM报告.md"),
        "frozen_runtime_sources_modified": False, "training_or_inference": False})
    print(json.dumps({"status": "documentation_prepared_pending_final_acceptance", "report": str(ROOT / "reports/几何引导PPCAM报告.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

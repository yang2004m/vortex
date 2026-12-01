"""Bind the accepted numerical/visual evidence into the final narrative only."""
from pathlib import Path
import hashlib
import json
import shutil
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    d = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            d.update(block)
    return d.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def ref(path):
    return dict(path=str(path), sha256=sha(path))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    evidence = ['p2_numeric_acceptance_v2.json', 'p2_report_actual_visual_qa.json',
                'p2_case_actual_visual_qa.json', 'file_font_acceptance.json',
                'bilinear_roundoff_investigation_v2.json']
    for name in evidence:
        assert read(ROOT/'review'/name)['status'] == 'PASS', name
    assert read(ROOT/'review/p2_numeric_acceptance_v2.json')['error_count'] == 0
    assert read(ROOT/'review/p2_report_actual_visual_qa.json')['actual_visual_reads'] == 20
    assert read(ROOT/'review/p2_case_actual_visual_qa.json')['actual_visual_reads'] == 12
    assert read(ROOT/'review/figure_skill_audit.json')['ok'] is True
    script = ROOT/'review/audit_geometry_results_v2.py'
    assert sha(script) == '75dcc477f44cb34052ef62b22498c95584b1260f3fc327ac42d14255270304e5'

    report = ROOT/'reports/几何引导PPCAM报告.md'
    manifest_path = ROOT/'results/复现清单.json'
    backup = ROOT/'review/documentation_before_final_numeric_binding'
    backup.mkdir(exist_ok=True)
    for path in (report, manifest_path):
        target = backup/path.name
        assert not target.exists(), 'Preserve the existing before-final snapshot'
        shutil.copy2(path, target)
    text = report.read_text(encoding='utf-8-sig')
    old = '最终数值验收仍在进行。报告图和彩灰案例的逐项实际读图记录保存在review；最终交付是否完成以根目录final_acceptance.json为准，不以渲染时生成的pending快照代替实际复核。'
    assert text.count(old) == 1
    new = ('独立P2数值验收通过：133,375项检查、0错误，包含5475原图签名、两臂各12轮、4份权重strict reload、1104组地图/连通分量/一对一匹配重算及全部结果闭环。'
           '10张报告图和彩灰案例共32个正式视图已实际逐图读取并通过；54个正式导出文件与16份PDF真实字体验收通过，无Type3字体。'
           '逐项记录为review/p2_numeric_acceptance_v2.json、p2_report_actual_visual_qa.json、p2_case_actual_visual_qa.json及file_font_acceptance.json。'
           '渲染时figure_manifest/completion中的pending字段作为原始快照保留；最终交付闭环以根目录final_acceptance.json为准。')
    text = text.replace(old, new)
    marker = '## 图表及复核'
    note = ('独立数值复核曾有一张热图的单个像素超出原CPU/GPU插值容差。核实后，同一原始数组按冻结配置的确定性CUDA路径可逐位复现缓存和归一化图，阈值掩膜、候选框及匹配完全一致。'
            '复核保留原容差、原失败记录和原审核器，未修改训练源码或评估结果；最终只读验收入口为review/audit_geometry_results_v2.py，差异证据见review/bilinear_roundoff_investigation_v2.json。\n\n')
    assert text.count(marker) == 1
    text = text.replace(marker, note+marker)
    report.write_text(text, encoding='utf-8')

    manifest = read(manifest_path)
    manifest['read_only_verification_command'] = f"& '{manifest['executable']}' -B '{script}'"
    manifest['verification_script'] = ref(script)
    manifest['verification_evidence'] = [ref(ROOT/'review'/name) for name in evidence]
    manifest['preserved_initial_audit_failure'] = ref(ROOT/'review/p2_numeric_acceptance_v1_failure.json')
    manifest['numerical_verification_note'] = 'Same deterministic CUDA interpolation operator exactly reproduced the one CPU-tolerance exception. Original tolerance, original auditor and failure record preserved; source and evaluation outputs unchanged.'
    write(manifest_path, manifest)
    write(ROOT/'review/final_documentation_binding.json', {
        'at': datetime.now(timezone.utc).isoformat(), 'status': 'pending_independent_documentation_review',
        'script': ref(__file__), 'report': ref(report), 'reproduction_manifest': ref(manifest_path),
        'frozen_code_config_data_modified': False, 'training_inference': False})
    print(json.dumps({'status': 'final_narrative_ready_for_independent_review', 'report': ref(report), 'reproduction': ref(manifest_path)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

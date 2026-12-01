"""CPU-only delivery sealing after both training arms, real readout and actual visual inspection."""
from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
RUN=Path(__file__).resolve().parents[1];ROOT=RUN.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    assert read(RUN/'integrity_audit.json')['status']=='PASS'
    assert read(RUN/'real_preview_repair_process_exit.json')['exit_code']==0
    assert not (ROOT/'active_run.lock').exists()
    p=RUN/'训练进度.html';s=p.read_text(encoding='utf-8')
    old="if(e.event==='worker_start')worker=e.name;"
    new="if(e.event==='standalone_real_readout_complete')exit.real_preview=0;if(e.event==='worker_start')worker=e.name;"
    assert old in s;p.write_text(s.replace(old,new),encoding='utf-8')
    visual={'scope':'same-author technical display review, not independent accuracy acceptance',
        'actually_viewed':{'mobilenet_synthetic_gallery_images':9,'qwen_synthetic_gallery_images':9,
            'real_comparison_montages':4,'real_images_covered_in_montages':20,'qwen_four_case_response_montage':True},
        'observations':['In the displayed synthetic first two geometry groups, Qwen retained output across more imaging variants; MobileNet had several empty outputs.',
            'Both real models have many empty outputs. Qwen produces boxes for cases04/05/06/10/14/20; MobileNet for01/10/14, using their independent frozen thresholds.',
            'Real case20 Qwen box covers a broad saturated bright region; semantic correctness remains for the user to judge.',
            'Response maps share a fixed 0-1 scale and are localization-head response, not language explanation, CAM attribution, or segmentation.'],
        'user_semantic_review':'pending','real_tp_fp_fn_or_f1_not_computed':True,'new_optimization':0,'new_model_forward':0}
    write(RUN/'technical_visual_review.json',visual)
    (RUN/'实验交付记录.md').write_text('''# 本次实验交付记录

两组冻结视觉编码器，各正式900次定位头更新。共同头初始权重和实际900批样本顺序SHA一致。输入、损失、优化预算相同，输入投影参数量因通道数不同；两者预训练来源和容量不同。

MobileNet合成留出定位F1 0.6344828，Precision 0.9387755、Recall 0.4791667；Qwen合成留出定位F1 0.7927928，Precision 0.9361702、Recall 0.6875。每组均按验证集选权重及阈值：MobileNet第150次/阈值0.2，Qwen第50次/阈值0.35。后续训练未超过各自早期最佳验证成绩，因此不能把“多训练”直接当作已验证的改善方向。

2304张程序图来自5张真实参考，参考来源分组独立；合成测试集384张来自1张留出设计参考的64个几何变体及成像/有无目标配对。这个成绩不能等同于跨真实事件的极光定位F1。

完整20张真实图已分别完成冻结推理，每组20张编码器前向和20张定位头前向，真实优化0。保留固定阈值结果、无框输出、低分最高候选、原始objectness/box张量和响应图。没有用人工框提示模型，也没有计算有漏标疑虑的真实F1或按原框自动判对错。

原始总入口在两组训练都正常退出后，于真实预览的父进程相等性断言处退出1；该断言在任何真实图前向之前。错误源和原退出1收据均保留，具体中间父进程未在失败当时捕获，未声称已证实某个进程转发原因。随后确认各训练进程已退出，沿用已有独立锁及原始execute实现单独完成预览，修复进程退出0。没有重跑训练，没有修改权重，没有改阈值，没有隐藏失败重放。

integrity_audit PASS只表示计数、SHA、采样一致、权重和指标复算等技术检查通过，不等于目标语义全部正确。真实20张三列图册已实际查看；第20张Qwen对宽亮团的响应等仍需用户审查。合成所有384张预测都已列入“合成测试全量预测.html”。
''',encoding='utf-8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{background:#111820;color:#edf2fa;font:18px system-ui;max-width:1000px;margin:35px auto;padding:20px}a{color:#9edaff}p{line-height:1.8}table{border-collapse:collapse;width:100%}td,th{padding:13px;text-align:left;border-bottom:1px solid #415267}</style><h1>新合成数据定位对照：已完成</h1><p>MobileNet与Qwen各900次更新，编码器冻结；共同头初始化及实际采样顺序一致。</p><table><tr><th>视觉编码器</th><th>合成定位F1</th><th>Precision</th><th>Recall</th></tr><tr><td>MobileNetV3-Small</td><td>0.6345</td><td>0.9388</td><td>0.4792</td></tr><tr><td>Qwen3-VL-4B视觉部分</td><td>0.7928</td><td>0.9362</td><td>0.6875</td></tr></table><p>本表仅适用于这套程序指定范围的合成开发留出集；真实图展示未计算定位F1。</p><p><a href="real_preview/真实极光20张核查.html">查看真实20张迁移：原图、预测框、响应图和MobileNet对照</a></p><p><a href="合成测试全量预测.html">查看全部384张合成测试预测</a></p><p><a href="结果总览.html">完整结果总览</a> · <a href="comparison.csv">下载结果表</a> · <a href="全部新合成图.html">全部2304张合成输入</a></p><p><a href="实验交付记录.md">运行过程、实际计数和限制</a> · <a href="integrity_audit.json">技术完整性核验</a></p></html>'''
    (RUN/'交付索引.html').write_text(page,encoding='utf-8')
    files=[RUN/p for p in ['comparison.csv','结果说明.md','实验交付记录.md','交付索引.html','合成测试全量预测.html','integrity_audit.json','technical_visual_review.json']]
    write(RUN/'delivery_completion_receipt.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'status':'technical_delivery_complete',
        'integrity_audit':'PASS','training_workers_exit_codes':[0,0],'original_orchestrator_exit_code':1,'original_real_preview_exit_code':1,
        'standalone_readout_repair_exit_code':0,'formal_updates_per_arm':900,'new_optimization_in_delivery':0,'new_forward_in_delivery':0,
        'output_sha256':{p.name:sha(p) for p in files}})
    print(json.dumps({'status':'complete','index':str(RUN/'交付索引.html')},ensure_ascii=False))
if __name__=='__main__':main()

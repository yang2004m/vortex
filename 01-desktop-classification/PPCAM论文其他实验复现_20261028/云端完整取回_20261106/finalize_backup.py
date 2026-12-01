"""Post-backup index and cleanup of this task's own interrupted transport files only."""
from pathlib import Path
import collections,datetime,hashlib,json,shutil
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
DEST=Path('D:/Aurora_Cloud_Backup_20261106');MIRROR=DEST/'mirror'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    receipt=read(DEST/'backup_receipt.json');m=read(DEST/'SNAPSHOT_MANIFEST.json');rows={r['path']:r for r in m['entries'] if r['kind']=='file'}
    assert receipt['status']=='PASS' and receipt['regular_files_verified']==len(rows)==87581
    assert receipt['original_file_bytes_verified']==sum(r['size'] for r in rows.values())==28875976736
    assert sha(DEST/'SNAPSHOT_MANIFEST.json')==receipt['manifest_sha256']
    assert read(ROOT/'windows_path_check.json')['status']=='PASS'
    assert DEST.resolve()==Path('D:/Aurora_Cloud_Backup_20261106').resolve()
    # Existing scientific audit anchors are independent of the transfer manifest itself.
    audit=read(PROJECT/'Qwen视觉解冻加速_20261105/downloaded_results/audit_verified/audit.json')
    suite=read(MIRROR/'qwen_unfreeze_fast_v2_20261105/run/suite_receipt.json');assert suite['completed']==9 and suite['core_formal_updates']==63180
    assert read(MIRROR/'qwen_unfreeze_fast_v2_20261105/coordinator_exit.json')['exit_code']==0
    core=[]
    for r in suite['statuses']:
        base=Path(r['folder'].removeprefix('/root/autodl-tmp/'));p=MIRROR/base
        c=read(p/'completion_receipt.json');assert c['status']=='PASS' and c['counts']['optimizer_updates']==7020
        anchor=next(x for x in audit['jobs'] if x['job']==r['job']);weights={}
        for field in ('source_final','final'):
            n=(base/c[field]).as_posix();assert rows[n]['sha256']==anchor['weight_sha256'][field];assert (MIRROR/n).stat().st_size==rows[n]['size']
            weights[field]=dict(path=str(MIRROR/n),sha256=rows[n]['sha256'],bytes=rows[n]['size'])
        core.append(dict(job=r['job'],reused=r['reused'],weights=weights,formal_updates=7020))
    oldrun=MIRROR/'aurora_ablation_20261104/aurora_b_cloud/runs/20261104_234002';plan=read(oldrun/'plan.json');assert len(plan)==96
    historic=[]
    for r in plan:
        p=oldrun/r['job'];assert read(p/'completion_receipt.json')['status']=='PASS';assert read(oldrun/'process_exits'/(r['job']+'.json'))['exit_code']==0
        historic.append(dict(job=r['job'],folder=str(p),weight_files=[dict(path=str(f),bytes=f.stat().st_size) for f in sorted(p.glob('*.pt'))]))
    index=dict(status='PASS',core9=core,historical96=historic,all_pt_files=sum(n.endswith('.pt') for n in rows),all_pt_files_note='Includes formal weights, checkpoints, paused state and technical fixtures; this is not a count of independent trained models.')
    save(DEST/'model_index.json',index);save(ROOT/'model_index.json',index)
    cleanup=[]
    for name in ['aurora_cloud_complete_20261106.tar.gz.partial','aurora_cloud_complete_20261106.tar.zst.partial']:
        p=DEST/name
        if p.exists():
            assert p.resolve().parent==DEST.resolve() and p.is_file() and not p.is_symlink()
            cleanup.append(dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p),reason='Only this backup task\'s interrupted transport file; full regular-file backup already PASS.'))
    save(ROOT/'temporary_cleanup_plan.json',dict(status='AUTHORIZED_TASK_TEMP_ONLY',complete_backup_manifest_sha256=receipt['manifest_sha256'],files=cleanup,no_original_experiment_files=True))
    for r in cleanup:Path(r['path']).unlink()
    clean=dict(status='DONE',files=cleanup,reclaimed_bytes=sum(r['bytes'] for r in cleanup),local_original_experiment_files_deleted=[])
    save(ROOT/'temporary_cleanup_receipt.json',clean);save(DEST/'temporary_cleanup_receipt.json',clean)
    control=DEST/'backup_control'
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix.lower() in ['.py','.json','.md','.ps1']:shutil.copyfile(p,control/p.name)
    receipt.update(old_partial_archives_retained=[],temporary_transfer_files_deleted=clean['files'],temporary_bytes_reclaimed=clean['reclaimed_bytes'],core9_weight_sha_matches_existing_scientific_audit=True,
                   historical96_completion_and_exit_receipts_verified=True,model_index_sha256=sha(DEST/'model_index.json'),free_bytes_after=shutil.disk_usage(DEST).free)
    save(DEST/'backup_receipt.json',receipt);save(ROOT/'backup_receipt.json',receipt)
    text=f'''# 云端内容取回完成

全部{receipt['regular_files_verified']:,}个普通文件、原始{receipt['original_file_bytes_verified']/10**9:.2f}GB内容已取回并逐文件通过SHA-256。另有9条Linux符号链接记录，不在Windows直接创建链接。

位置：D:/Aurora_Cloud_Backup_20261106。

## 已取回

- 96次消融：正式权重、配置、训练日志、逐图预测、原始热图和全部技术收据。
- 8项诊断：原始数组、成对图、冻结规则、代码及计数。
- 核心9次冻结/解冻对照：两阶段权重、完整原始预测、热图、恢复checkpoint；复用U0_seed26单独保留原目录。
- 原27次队列已完成/暂停部分、初次提速失败记录、部署包、原始图像/冻结特征、环境版本及可保存的环境文件。

## 如何使用

mirror是可直接读取的完整文件副本。model_index.json列出96次及核心9次的权重路径；核心9次的权重SHA另与之前科学验收收据一致。

parts的8个云端分卷＋reused_local.tar.zst，共9个分卷，以及SNAPSHOT_MANIFEST.json和LINUX_SYMLINK_RECORDS.json组成完整归档集。复用的本地文件已复制到D盘并归档，备份不依赖C盘原文件。

Linux环境外部系统链接目标和服务商账户配置不属于实验文件，未冒充已取回；软件版本和链接信息均已保存。环境不能直接当作Windows环境执行。

## 存储与清理

未删除任何本地旧实验、人工标注或云端原件。仅在完整备份PASS后清理了本次任务自己生成的两个中断传输临时包，释放{clean['reclaimed_bytes']/10**9:.2f}GB。D盘当前剩余约{receipt['free_bytes_after']/10**9:.1f}GB。

原始文件清单和指纹见SNAPSHOT_MANIFEST.json；分卷指纹及验收状态见backup_receipt.json。云端服务器没有被自动关闭。
'''
    (ROOT/'取回完成报告.md').write_text(text,encoding='utf-8');(DEST/'取回完成报告.md').write_text(text,encoding='utf-8')
    save(ROOT/'final_delivery_receipt.json',dict(status='PASS',mirror=str(MIRROR),backup_receipt_sha256=sha(DEST/'backup_receipt.json'),model_index_sha256=sha(DEST/'model_index.json'),report_sha256=sha(DEST/'取回完成报告.md'),file_count=len(rows),original_bytes=28875976736,old_files_deleted=[],utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(json.dumps(dict(status='PASS',regular_files=len(rows),original_bytes=28875976736,model_index=str(DEST/'model_index.json'),free_bytes=receipt['free_bytes_after']),ensure_ascii=False))
if __name__=='__main__':main()

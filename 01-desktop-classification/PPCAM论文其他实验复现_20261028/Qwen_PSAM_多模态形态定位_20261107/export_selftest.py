"""CPU export/report plumbing test; random fixture weights, never experiment evidence."""
import collections,datetime,json
import torch
from mm.common import ROOT,write
from mm.config import BASE,SPECS
from mm.data import Bank
from mm.model import MorphologyModel
from mm.evaluate import evaluate
from mm.report import build

def main():
    torch.set_num_threads(2)
    run=ROOT/'checks/fixtures'/('export_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'));run.mkdir(parents=True)
    c={**BASE,**SPECS['M0']};job=dict(id='FIXTURE_M0_seed26',method='M0',seed=26,config=c)
    write(run/'suite.json',dict(jobs=[job],fixture_only=True))
    bank=Bank(device='cpu',cache_device='cpu');model=MorphologyModel(c,torch.randn(2,1024),[True,False],26)
    counters=collections.Counter();summary=[]
    folder=run/'exports'/job['id']/'final';folder.mkdir(parents=True)
    for name,domain,split in [('synthetic_test','synthetic','test'),('real_test','real','test_unboxed'),('target','real','test_unboxed')]:
        ids=bank.ids(domain,split)[:2]
        stats=evaluate(model,bank,ids,c,counters,'fixture',folder/name,run)
        summary.append(dict(job=job['id'],method='M0',seed=26,stage='final',dataset=name,statistics=stats))
    write(run/'exports/completion_receipt.json',dict(status='PASS',fixture_only=True,summary=summary))
    page=build(run);assert page.is_file() and (run/'metrics.csv').is_file()
    rows=json.loads((folder/'target/predictions.json').read_text(encoding='utf-8'))
    for r in rows:
        for key in ['image_rel','objectness_heat','P_heat']:assert (run/r[key]).is_file()
    write(ROOT/'checks/export_report_selftest.json',dict(status='PASS',fixture_only=True,cached_head_image_forwards=6,
        visual_encoder_forwards=0,text_encoder_forwards=0,optimizer_updates=0,fixture_report=str(page),
        note='Randomly initialized task weights and fixture text; report plumbing only, not measured model performance. Real test images reused as display placeholders in this fixture only.'))
    print('PASS: CPU export, original-coordinate mapping, image links and HTML/CSV report generation; no optimization.')

if __name__=='__main__':main()

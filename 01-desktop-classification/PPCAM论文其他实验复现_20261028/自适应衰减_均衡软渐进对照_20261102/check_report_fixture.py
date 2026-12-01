"""SIMULATED DATA ONLY: CPU report layout fixture, never experiment results."""
from pathlib import Path
from datetime import datetime
import json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
from analyze import plot
from experiment import ROOT,CONFIG,write

def main():
    out=ROOT/'checks'/('SIMULATED_report_fixture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    long=[]
    for arm in CONFIG['encoders']:
        for policy in CONFIG['policies']:
            for mode in CONFIG['lr_modes']:
                for u in range(50,901,50):
                    x=u/900
                    long.append({'encoder':arm,'policy':policy,'lr_mode':mode,'update':u,
                        'fixed_f1':.2+.5*x,'positive_mean_top1_iou':.35+.3*x,'validation_loss_ema':2.-x,
                        'learning_rate_next':.001 if mode=='fixed' else max(.00001,.001*.5**(u//200))})
    plot(out,long,fixture=True)
    write(out/'fixture_receipt.json',{'status':'CPU_LAYOUT_FIXTURE_PASS','DATA_ARE_SIMULATED_NOT_EXPERIMENT_RESULTS':True,
        'no_experimental_metrics_produced':True,'new_model_forwards':0,'new_optimization':0,
        'plot_layout_audit':json.loads((out/'figures/layout_audit.json').read_text(encoding='utf-8'))})
    print('SIMULATED REPORT LAYOUT FIXTURE PASS '+str(out))

if __name__=='__main__':main()

"""从实际训练日志和测试JSON画图。"""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data_loader import load_config

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='config.yaml');p.add_argument('--run-dir');a=p.parse_args();cfg=load_config(a.config);run=Path(a.run_dir or cfg['output_dir']);rows=list(csv.DictReader((run/'history.csv').open()))
 plt.rcParams.update({'font.size':12,'axes.titlesize':13})
 fig,axes=plt.subplots(1,2,figsize=(10.6,3.8))
 axes[0].plot([int(r['epoch']) for r in rows],[float(r['train_loss']) for r in rows],color='#455c7a',marker='o',markersize=4)
 axes[0].set(title='GNN: training loss',xlabel='Epoch',ylabel='CE + order loss')
 for split,color,offset in [('public','#455c7a',0.)]:
  m=json.loads((run/split/'metrics.json').read_text());values=[m['node_accuracy']*100,m['slice_f1']*100,m['proxy3d']['recall_20mm']*100]
  bars=axes[1].bar([i+offset for i in range(3)],values,width=.34,color=color,label='Public validation')
  for bar,value in zip(bars,values):axes[1].text(bar.get_x()+bar.get_width()/2,value+1,f'{value:.2f}',ha='center',fontsize=10)
 axes[1].set(title=f'Public validation: epoch {int(rows[-1]["epoch"])}',xticks=range(3),xticklabels=['Node Acc.','Slice F1','3D Recall'],ylim=(0,118),ylabel='Percent (%)');axes[1].legend(loc='upper left',fontsize=11,frameon=False,ncol=2)
 for ax in axes:
  ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
 fig.tight_layout();fig.savefig(run/'baseline_results.png',dpi=200,bbox_inches='tight');plt.close(fig)
 print(run/'baseline_results.png')
if __name__=='__main__':main()

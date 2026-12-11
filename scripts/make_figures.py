"""Create classifier comparison and confusion matrix."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from graspdecode.plots import confusion_plot,paired_test


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--synthetic',action='store_true'); args=ap.parse_args()
    root=Path('results/synthetic' if args.synthetic else 'results'); out=root/'figures'; out.mkdir(exist_ok=True)
    s=pd.read_csv(root/'tables/scores.csv'); s=s.query("split=='loso' and signals=='both' and lead_ms==0 and classifier!='majority'")
    p=s.groupby(['classifier','representation','test_person']).balanced_acc.mean().reset_index()
    stats=p.groupby(['classifier','representation']).balanced_acc.agg(['mean','std']); stats.to_csv(root/'tables/classifier_summary.csv')
    ax=stats['mean'].unstack().plot.bar(yerr=stats['std'].unstack().fillna(0),ylim=(0,1),ylabel='Balanced accuracy'); ax.figure.tight_layout(); ax.figure.savefig(out/'classifiers.png'); plt.close(ax.figure)
    best=stats['mean'].idxmax(); d=pd.read_parquet(root/'predictions.parquet'); d=d[(d.signals=='both')&(d.classifier==best[0])&(d.representation==best[1])&(d.seed==0)&(d.lead_ms==0)]
    fig,ax=plt.subplots(figsize=(8,6)); confusion_plot(d,ax); fig.tight_layout(); fig.savefig(out/'confusion.png'); plt.close(fig)
    rows=[]
    for name,g in p.groupby('classifier'):
        w=g.pivot(index='test_person',columns='representation',values='balanced_acc').dropna()
        if {'raw','pca95'}<=set(w): rows.append(dict(classifier=name,p=paired_test(w.raw,w.pca95),n=len(w)))
    pd.DataFrame(rows).to_csv(root/'tables/paired_pca.csv',index=False)

if __name__=='__main__': main()

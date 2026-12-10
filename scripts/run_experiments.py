"""Run experiments with nested training-only tuning."""
import argparse
from pathlib import Path
from time import perf_counter
from itertools import product
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, GridSearchCV
from graspdecode.splits import make_splits
from graspdecode.models import CLASSIFIERS, build_model
from graspdecode.evaluate import score_predictions


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='configs/experiments.yaml')
    ap.add_argument('--synthetic',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--jobs',type=int,default=1)
    args=ap.parse_args()
    root=Path(yaml.safe_load(Path(args.config).read_text())['data_root'])
    df=pd.read_parquet(root/('synthetic_features.parquet' if args.synthetic else 'features.parquet'))
    if args.smoke and not args.synthetic: ap.error('--smoke requires --synthetic')
    out=Path('results/synthetic' if args.synthetic else 'results')
    (out/'tables').mkdir(parents=True,exist_ok=True)
    scores,preds=[],[]
    experiments=list(product(('loso','within','random'),('eeg','emg','both'),('raw','pca95'),CLASSIFIERS,(0,)))
    experiments+=list(product(('loso',),('eeg','emg','both'),('raw',),('lda',),(100,250,500)))
    experiments += [('loso','both','raw','majority',0)] + [('loso','both','raw','no_foresight',ms) for ms in (100,250,500)]
    if args.smoke: experiments=[('loso','both','raw','lda',0),('within','emg','pca95','lda',0),('random','eeg','raw','majority',0)]
    for split,signals,rep,name,lead in experiments:
        target='label' if lead==0 else f'label_lead{lead}'
        d=df[df[target].isin(range(6))].reset_index(drop=True)  # Exclude unavailable targets
        cols=[c for c in d if c.startswith(('eeg_','emg_') if signals=='both' else (signals+'_',))]
        X=d[cols].to_numpy(); y=d[target].to_numpy()
        for seed in (range(3) if name in ('rf','mlp') or split=='random' else [0]):
            for person,tr,te in make_splits(d,split,seed):
                if name=='no_foresight':
                    start=perf_counter(); pred=d.label.to_numpy()[te]; elapsed=perf_counter()-start
                else:
                    model,grid=build_model(name,rep,seed)
                    groups=d.person.to_numpy()[tr] if split=='loso' else (d.person*100+d.series).to_numpy()[tr]
                    if grid:
                        model=GridSearchCV(model,grid,cv=GroupKFold(n_splits=min(3,len(np.unique(groups)))),scoring='balanced_accuracy',n_jobs=args.jobs,error_score='raise')
                        model.fit(X[tr],y[tr],groups=groups)
                    else: model.fit(X[tr],y[tr])
                    start=perf_counter(); pred=model.predict(X[te]); elapsed=perf_counter()-start
                meta=dict(split=split,signals=signals,representation=rep,classifier=name,lead_ms=lead,seed=seed,test_person=person)
                scores.append({**meta,**score_predictions(y[te],pred,elapsed)})
                if split=='loso' and lead==0: preds.append(pd.DataFrame({**meta,'true_label':y[te],'predicted_label':pred}))
                if args.smoke: break
        pd.DataFrame(scores).to_csv(out/'tables/scores.csv',index=False)
        print(split,signals,rep,name,lead,flush=True)
    if preds: pd.concat(preds,ignore_index=True).to_parquet(out/'predictions.parquet',index=False)

if __name__=='__main__': main()

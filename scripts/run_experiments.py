"""Run experiments with nested training-only tuning."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, GridSearchCV
from graspdecode.splits import make_splits
from graspdecode.models import CLASSIFIERS, build_model
from graspdecode.evaluate import score_predictions

LEADS = (100, 250, 500)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default='configs/experiments.yaml')
    ap.add_argument('--synthetic',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--jobs',type=int,default=1)
    args=ap.parse_args()
    root=Path(yaml.safe_load(Path(args.config).read_text())['data_root'])
    df=pd.read_parquet(root/('synthetic_features.parquet' if args.synthetic else 'features.parquet'))
    out=Path('results/synthetic' if args.synthetic else 'results/smoke' if args.smoke else 'results')
    (out/'tables').mkdir(parents=True,exist_ok=True)
    scores,preds=[],[]

    # Order = most important first, so a run cut short still has the core results.
    # 1) baselines and Q2 (fast), 2) LOSO raw (main result), 3) LOSO PCA, 4) within-person, 5) random split.
    experiments=[('loso','both','raw','majority',0)]
    experiments+=[('loso','both','raw','no_foresight',lead) for lead in LEADS]
    experiments+=[('loso',signals,'raw','lda',lead) for lead in LEADS for signals in ('eeg','emg','both')]
    experiments+=[(split,signals,rep,name,0) for split in ('loso','within','random') for rep in ('raw','pca95')
                  for signals in ('eeg','emg','both') for name in CLASSIFIERS]
    if args.smoke: experiments=[('loso','both','raw','lda',0),('loso','both','raw','no_foresight',250),('within','emg','pca95','mlp',0),('random','eeg','raw','majority',0)]

    for split,signals,rep,name,lead in experiments:
        started=perf_counter()
        target='label' if lead==0 else f'label_lead{lead}'
        d=df[df[target].isin(range(6))].reset_index(drop=True)  # Exclude unavailable targets
        # Neighbouring windows overlap by 80%, so we train on every 5th window (no overlap) to save time.
        # The test person still uses every window.
        thin=(d.groupby(['person','series','trial']).cumcount()%5==0).to_numpy()
        cols=[c for c in d if c.startswith(('eeg_','emg_') if signals=='both' else (signals+'_',))]
        X=d[cols].to_numpy(); y=d[target].to_numpy()
        # Extra seeds only where randomness matters and it is affordable: RF and MLP on the main setting.
        many_seeds=name in ('rf','mlp') and split=='loso' and signals=='both' and rep=='raw'
        for seed in (range(3) if many_seeds else [0]):
            for person,tr,te in make_splits(d,split,seed):
                tr=tr[thin[tr]]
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
                # Keep per-window predictions only where they are used: figures (both signals, seed 0) and Q2 (lead runs).
                if split=='loso' and seed==0 and (signals=='both' or lead>0):
                    preds.append(pd.DataFrame({**meta,'t_end':d.t_end.to_numpy()[te],'current_label':d.label.to_numpy()[te],
                                               'true_label':y[te],'predicted_label':pred}))
                if args.smoke: break
        pd.DataFrame(scores).to_csv(out/'tables/scores.csv',index=False)
        print(split,signals,rep,name,lead,f'{perf_counter()-started:.0f} s',flush=True)
    if preds: pd.concat(preds,ignore_index=True).to_parquet(out/'predictions.parquet',index=False)

if __name__=='__main__': main()
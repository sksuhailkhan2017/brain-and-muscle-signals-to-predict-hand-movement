"""Generate artificial features for software testing only."""
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(42)
    rows = []
    for p in range(1,13):
        for s in range(1,10):
            for t in range(1,3):
                labels = rng.integers(0,6,30)
                for w,y in enumerate(labels):
                    row = dict(person=p,series=s,trial=t,t_end=.25+w*.05,label=int(y))
                    for ms in (100,250,500):
                        j=w+ms//50
                        row[f'label_lead{ms}']=int(labels[j]) if j<len(labels) else -1
                    for prefix,n in [('emg',20),('eeg',32)]:
                        row.update({f'{prefix}_{i:02d}':v for i,v in enumerate(rng.normal(size=n))})
                    rows.append(row)
    path=Path('data/synthetic_features.parquet')
    path.parent.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_parquet(path,index=False)
    print(path,df.shape)

if __name__=='__main__': main()

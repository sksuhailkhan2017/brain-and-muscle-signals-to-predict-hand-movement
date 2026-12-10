import pandas as pd
from graspdecode.splits import make_splits


def test_splits():
    d=pd.DataFrame([(p,s,y) for p in range(1,13) for s in range(1,10) for y in range(6)],columns=['person','series','label'])
    for kind in ('loso','within','random'):
        folds=list(make_splits(d,kind))
        assert len(folds)==(1 if kind=='random' else 12)
        for p,tr,te in folds:
            assert not set(tr)&set(te)
            if kind=='loso': assert p not in set(d.iloc[tr].person) and set(d.iloc[te].person)=={p}
            if kind=='within': assert d.iloc[tr].series.max()==6 and d.iloc[te].series.min()==7

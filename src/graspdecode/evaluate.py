"""Six-class evaluation metrics."""
import numpy as np
from sklearn.metrics import recall_score, f1_score
NAMES = ('rest','reach','grasp','lift_hold','put_down','release')


def score_predictions(y, pred, elapsed: float) -> dict:
    """Calculate fixed-label macro metrics and prediction latency."""
    recalls = recall_score(y,pred,labels=range(6),average=None,zero_division=0)
    present = np.isin(np.arange(6),np.unique(y))
    return dict(balanced_acc=float(recalls[present].mean()),macro_f1=f1_score(y,pred,labels=range(6),average='macro',zero_division=0), **{f'recall_{n}':float(r) for n,r in zip(NAMES,recalls)},predict_ms_per_window=elapsed*1000/len(y))

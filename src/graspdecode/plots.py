"""Report plots and paired comparisons."""
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import ConfusionMatrixDisplay
from graspdecode.evaluate import NAMES


def confusion_plot(df, ax):
    """Plot row-normalized six-class confusion matrix."""
    return ConfusionMatrixDisplay.from_predictions(df.true_label,df.predicted_label,labels=range(6),display_labels=NAMES,normalize='true',xticks_rotation=45,ax=ax)


def paired_test(a,b):
    """Compare aligned per-person scores."""
    a,b=np.asarray(a),np.asarray(b)
    return 1.0 if np.all(a==b) else float(wilcoxon(a,b).pvalue)

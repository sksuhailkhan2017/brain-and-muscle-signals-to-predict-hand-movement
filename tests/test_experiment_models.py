import numpy as np
from graspdecode.models import build_model,CLASSIFIERS
from graspdecode.evaluate import score_predictions


def test_models():
    x=np.random.default_rng(0).normal(size=(120,8)); y=np.tile(np.arange(6),20)
    for name in CLASSIFIERS:
        model,_=build_model(name,'pca95',0); model.fit(x,y); assert len(model.predict(x))==120


def test_metrics():
    y=np.arange(6); assert score_predictions(y,y,.01)['macro_f1']==1

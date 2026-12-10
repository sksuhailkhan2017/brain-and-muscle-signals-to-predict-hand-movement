"""Training-only preprocessing and classifier grids."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier

CLASSIFIERS = ('lda','qda','gnb','knn','tree','rf','mlp')


def build_model(name: str, representation: str, seed: int):
    """Return a pipeline and a small tuning grid."""
    models = {
        'lda': (LinearDiscriminantAnalysis(solver='lsqr'), {'clf__shrinkage':[None,'auto']}),
        'qda': (QuadraticDiscriminantAnalysis(), {'clf__reg_param':[.1,.5]}),
        'gnb': (GaussianNB(), {'clf__var_smoothing':[1e-9,1e-7]}),
        'knn': (KNeighborsClassifier(n_jobs=1), {'clf__n_neighbors':[5,15]}),
        'tree': (DecisionTreeClassifier(random_state=seed), {'clf__max_depth':[8,16]}),
        'rf': (RandomForestClassifier(n_estimators=50,random_state=seed,n_jobs=1), {'clf__max_depth':[12,None]}),
        'mlp': (MLPClassifier(hidden_layer_sizes=(32,),max_iter=300,random_state=seed), {'clf__alpha':[.001,.01]}),
        'majority': (DummyClassifier(strategy='most_frequent'), {}),
    }
    clf, grid = models[name]
    if representation not in ('raw','pca95'): raise ValueError(representation)
    return Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=.95,svd_solver='full') if representation=='pca95' else 'passthrough'),('clf',clf)]), grid

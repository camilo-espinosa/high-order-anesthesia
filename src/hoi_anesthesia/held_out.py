import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .article_measures import weighted_auc

def make_folds(meta, cls):
    a = meta.animal.to_numpy()
    r_an = sorted(set(a[cls == "R"]))
    nr_an = sorted(set(a[cls == "NR"]))
    folds = []
    for r in r_an:
        for nr in nr_an:
            if r == nr:
                continue
            held = ((a == r) & (cls == "R")) | ((a == nr) & (cls == "NR"))
            train = np.isin(cls, ("R", "NR")) & ~held
            test = held | ((cls == "held") & np.isin(a, (r, nr)))
            folds.append(dict(kind="pair", name=f"R_{r}|NR_{nr}", r=r, nr=nr, train=train, test=test))
    for an in sorted(set(a)):
        mine = a == an
        both = {"R", "NR"} <= set(cls[mine])
        if both or ((cls == "held") & mine).any():
            train = np.isin(cls, ("R", "NR")) & ~mine
            if {"R", "NR"} <= set(cls[train]):
                folds.append(dict(kind="animal", name=f"animal_{an}", r=an, nr=an, train=train, test=mine))
    return folds


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=np.logspace(-3, 2, 12), cv=StratifiedKFold(5, shuffle=True, random_state=0),
        scoring="roc_auc", max_iter=5000))


def fit_score(F, y, w, tr, te):
    clf = logistic()
    clf.fit(F[tr], y[tr], logisticregressioncv__sample_weight=w)
    return clf.decision_function(F[te])


def oriented(x_train, x_test, y, w):
    a = weighted_auc(x_train[None, :], y, w)[0]
    return x_test if a >= 0.5 else -x_test

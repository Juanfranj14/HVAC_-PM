"""
=============================================================================
STAGE 3 (v2): MODELADO SIN FUGA + AJUSTE DE HIPERPARAMETROS
=============================================================================
Corrige las dos fuentes de optimismo de la v1:

  A) FUGA POR ESCALADO GLOBAL. La v1 ajustaba RobustScaler/Imputer sobre todo el
     dataset antes del split. Aqui el escalado vive dentro de un Pipeline de
     sklearn que se ajusta SOLO con el train en cada fold (build_estimator()).

  B) FUGA POR AUTOCORRELACION TEMPORAL. La v1 usaba train_test_split aleatorio
     sobre series temporales: filas contiguas casi identicas caian a ambos lados
     del split, inflando todas las metricas. Aqui se usa una particion EN BLOQUE
     temporal por grupo (blocked holdout): dentro de cada grupo se ordenan las
     filas y el ultimo tramo (test_size) va a test. Asi:
        - todas las clases estan en train y test (a diferencia de un GroupKFold
          que dejaria clases enteras fuera),
        - train y test proceden de tramos temporales distintos del mismo ensayo,
          rompiendo la adyacencia que causaba la fuga.

  C) AJUSTE DE HIPERPARAMETROS. RandomizedSearchCV con validacion estratificada
     sobre el train (el test en bloque queda intacto como holdout honesto).

Devuelve metricas honestas: accuracy, F1-macro, F1-weighted, OvR-AUC, informe
por clase y matriz de confusion.
=============================================================================
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score, accuracy_score)


# =============================================================================
# PARTICION EN BLOQUE TEMPORAL POR GRUPO (anti-fuga)
# =============================================================================
def blocked_split(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  order: Optional[np.ndarray] = None, test_size: float = 0.25
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Holdout en bloque: dentro de cada grupo, ordena por 'order' (o por el indice
    de aparicion si order es None) y asigna el ultimo 'test_size' de cada grupo a
    test. Garantiza presencia de cada clase en ambos conjuntos sin adyacencia
    temporal entre train y test.

    Returns:
        (idx_train, idx_test) como arrays de indices enteros.
    """
    n = len(y)
    order = np.arange(n) if order is None else np.asarray(order)
    idx_tr, idx_te = [], []
    for g in pd.unique(groups):
        gi = np.where(groups == g)[0]
        gi = gi[np.argsort(order[gi], kind="mergesort")]   # estable, por tiempo
        k = int(round(len(gi) * (1.0 - test_size)))
        k = min(max(k, 1), len(gi) - 1) if len(gi) > 1 else len(gi)
        idx_tr.extend(gi[:k]); idx_te.extend(gi[k:])
    return np.array(idx_tr), np.array(idx_te)


# =============================================================================
# ESTIMADOR LEAKAGE-SAFE
# =============================================================================
def build_estimator(n_estimators: int = 300, max_depth: Optional[int] = None,
                    min_samples_leaf: int = 1, max_features: str = "sqrt",
                    random_state: int = 42) -> Pipeline:
    """Pipeline imputador -> escalador -> RandomForest. El fit ajusta TODO solo
    con el train que reciba (sin fuga)."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
            class_weight="balanced_subsample", random_state=random_state,
            n_jobs=2)),
    ])


# =============================================================================
# AJUSTE DE HIPERPARAMETROS (CV estratificada sobre el train)
# =============================================================================
def tune(X_tr: np.ndarray, y_tr: np.ndarray, n_iter: int = 15,
         random_state: int = 42, verbose: int = 0, cv_splits: int = 3,
         search_subsample: Optional[int] = None) -> Pipeline:
    """RandomizedSearchCV optimizando F1-macro. Devuelve (mejor_Pipeline, best_params).

    search_subsample: si se indica y el train es mayor, la BUSQUEDA se realiza sobre
    una submuestra estratificada de ese tamano (por coste computacional); el modelo
    final se REAJUSTA con el train COMPLETO usando los mejores hiperparametros. Esto
    no introduce fuga: la submuestra procede solo del train, nunca del holdout."""
    base = build_estimator(random_state=random_state)
    space = {
        "clf__n_estimators":     [150, 250, 350],
        "clf__max_depth":        [None, 12, 20, 30],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features":     ["sqrt", "log2"],
    }
    # submuestreo estratificado del train solo para la busqueda
    Xs, ys = X_tr, y_tr
    if search_subsample and len(y_tr) > search_subsample:
        rng = np.random.RandomState(random_state)
        idx = []
        for c in np.unique(y_tr):
            ci = np.where(y_tr == c)[0]
            k = max(2, int(round(search_subsample * len(ci) / len(y_tr))))
            idx.extend(rng.choice(ci, size=min(k, len(ci)), replace=False))
        idx = np.array(idx); Xs, ys = X_tr[idx], y_tr[idx]
    n_splits = max(2, min(cv_splits, int(np.min(np.bincount(_dense_labels(ys))))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        base, space, n_iter=n_iter, scoring="f1_macro", cv=cv,
        random_state=random_state, n_jobs=2, verbose=verbose, refit=False)
    search.fit(Xs, ys)
    best = search.best_params_
    final = build_estimator(random_state=random_state).set_params(**best)
    final.fit(X_tr, y_tr)   # reajuste sobre el train completo
    return final, best


def _dense_labels(y):
    _, inv = np.unique(y, return_inverse=True)
    return inv


# =============================================================================
# EVALUACION HONESTA
# =============================================================================
def evaluate(est: Pipeline, X_te: np.ndarray, y_te: np.ndarray,
             class_names: Optional[Dict] = None) -> Dict:
    """Calcula metricas multiclase sobre el holdout en bloque."""
    yp  = est.predict(X_te)
    ypr = est.predict_proba(X_te)
    classes = est.named_steps["clf"].classes_

    f1m = f1_score(y_te, yp, average="macro", zero_division=0)
    f1w = f1_score(y_te, yp, average="weighted", zero_division=0)
    acc = accuracy_score(y_te, yp)

    y_bin = label_binarize(y_te, classes=classes)
    try:
        if len(classes) == 2:
            auc = roc_auc_score((y_te == classes[1]).astype(int), ypr[:, 1])
        else:
            # promediar solo clases presentes en test (evita error por columna vacia)
            present = y_bin.sum(axis=0) > 0
            auc = roc_auc_score(y_bin[:, present], ypr[:, present],
                                multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")

    names = ([class_names.get(c, str(c)) for c in classes]
             if class_names else [str(c) for c in classes])
    report = classification_report(y_te, yp, target_names=names,
                                   zero_division=0, digits=3)
    cm = confusion_matrix(y_te, yp, labels=classes)
    return {"accuracy": acc, "f1_macro": f1m, "f1_weighted": f1w, "auc_ovr": auc,
            "report": report, "confusion": cm, "classes": classes, "names": names,
            "proba": ypr, "y_true": np.asarray(y_te)}


# =============================================================================
# RUTINA COMPLETA POR ACTIVO
# =============================================================================
def run_asset(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
              order: Optional[np.ndarray] = None, name: str = "",
              class_names: Optional[Dict] = None, do_tune: bool = True,
              test_size: float = 0.25, n_iter: int = 15,
              cv_splits: int = 3, search_subsample: Optional[int] = None) -> Dict:
    """Split en bloque -> (tuning) -> evaluacion. Devuelve dict con metricas."""
    idx_tr, idx_te = blocked_split(X, y, groups, order, test_size)
    X_tr, X_te = X[idx_tr], X[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]

    if do_tune:
        est, best = tune(X_tr, y_tr, n_iter=n_iter, cv_splits=cv_splits,
                         search_subsample=search_subsample)
    else:
        est, best = build_estimator(), {}
        est.fit(X_tr, y_tr)

    res = evaluate(est, X_te, y_te, class_names)
    res.update({"name": name, "best_params": best,
                "n_train": len(y_tr), "n_test": len(y_te),
                "estimator": est})
    print(f"\n[{name}]  N_train={len(y_tr):,}  N_test={len(y_te):,}  "
          f"Clases={len(res['classes'])}")
    print(f"  Accuracy   : {res['accuracy']:.4f}")
    print(f"  F1 macro   : {res['f1_macro']:.4f}")
    print(f"  F1 weighted: {res['f1_weighted']:.4f}")
    print(f"  OvR AUC    : {res['auc_ovr']:.4f}")
    if best:
        print(f"  Mejores hiperparametros: {best}")
    return res

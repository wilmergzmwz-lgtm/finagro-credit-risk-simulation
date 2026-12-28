# -*- coding: utf-8 -*-
"""
Funciones comunes del estudio semisintetico (piloto E4 y replicas E5).
======================================================================
- Carga de la base congelada (E3) y de las probabilidades generadoras (E4).
- Generacion de Y por escenario y replica con semillas registradas.
- Preprocesamiento aprendido solo con entrenamiento (one-hot con agrupacion de categorias
  infrecuentes, estandarizacion, B-splines cubicos con extrapolacion lineal).
- Los cuatro modelos del protocolo y sus rejillas.
- Metricas del protocolo: error de recuperacion, Brier, log-loss, calibracion, AUC, captura.
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from configuracion import DATOS as D  # noqa: E402
CONT = ['log_valor', 'plazo', 'cuotas', 'puntos_adicionales']
BIN = ['indicador_lec', 'nuevo']
CAT = ['tipo_cartera', 'tipo_productor', 'periodicidad_tasa_indexacion', 'cadena', 'eslabon_cadena', 'cod_destino',
       'codigo_dane_depto']
ESCENARIOS = ['M1_p05', 'M1_p10', 'M2_p05', 'M2_p10', 'M3_p05', 'M3_p10']
MIN_FREC = 50

REJILLAS = {
    'glm_lineal': [dict(C=c) for c in (0.01, 0.1, 1.0)],
    'glm_flexible': [dict(n_knots=k, C=c) for k in (5, 8) for c in (0.1, 1.0)],
    'rf': [dict(max_features=m, min_samples_leaf=l) for m in ('sqrt', 0.3) for l in (200, 500)],
    'xgb': [dict(max_depth=d) for d in (3, 5, 7)],
}


def cargar():
    B = pd.read_parquet(D / 'v3_e3_base.parquet')
    P = pd.read_parquet(D / 'v3_e4_p.parquet')
    assert (B.id_credito.values == P.id_credito.values).all()
    X = B.assign(log_valor=np.log(B.valor_credito.astype(float)))[CONT + BIN + CAT].copy()
    X[CAT] = X[CAT].astype(str)
    X[BIN] = X[BIN].astype(float)
    part = B.particion.values
    return X, P, part


def simular_y(p, semilla, idx_escenario):
    """Y ~ Bernoulli(p) con un flujo aleatorio propio por (semilla, escenario)."""
    rng = np.random.default_rng([int(semilla), int(idx_escenario)])
    return (rng.random(len(p)) < p).astype(np.int8)


def _cat():
    return OneHotEncoder(min_frequency=MIN_FREC, handle_unknown='infrequent_if_exist')


class Acotar(BaseEstimator, TransformerMixin):
    """Acota cada columna en los percentiles 0,5 y 99,5 aprendidos en entrenamiento. Se usa en los
    GLM (sensibles a valores extremos); los arboles no dependen de la escala y no lo necesitan."""

    def fit(self, X, y=None):
        a = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.percentile(a, 0.5, axis=0), np.percentile(a, 99.5, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def modelo(nombre, cfg, semilla_alg):
    if nombre == 'glm_lineal':
        pre = ColumnTransformer([('num', make_pipeline(Acotar(), StandardScaler()), CONT),
                                 ('bin', StandardScaler(), BIN), ('cat', _cat(), CAT)])
        return make_pipeline(pre, LogisticRegression(C=cfg['C'], max_iter=3000))
    if nombre == 'glm_flexible':
        spl = make_pipeline(Acotar(), StandardScaler(),
                            SplineTransformer(n_knots=cfg['n_knots'], degree=3, knots='quantile',
                                              extrapolation='linear'))
        pre = ColumnTransformer([('spl', spl, CONT), ('bin', 'passthrough', BIN), ('cat', _cat(), CAT)])
        return make_pipeline(pre, LogisticRegression(C=cfg['C'], max_iter=3000))
    pre = ColumnTransformer([('num', 'passthrough', CONT + BIN), ('cat', _cat(), CAT)])
    if nombre == 'rf':
        return make_pipeline(pre, RandomForestClassifier(n_estimators=200, max_samples=0.5,
                                                         max_features=cfg['max_features'],
                                                         min_samples_leaf=cfg['min_samples_leaf'], n_jobs=-1,
                                                         random_state=semilla_alg))
    if nombre == 'xgb':
        return make_pipeline(pre, XGBClassifier(n_estimators=3000, learning_rate=0.05, max_depth=cfg['max_depth'],
                                                min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                                                tree_method='hist', eval_metric='logloss', early_stopping_rounds=50,
                                                n_jobs=-1, random_state=semilla_alg))
    raise ValueError(nombre)


def ajustar(nombre, cfg, semilla_alg, Xtr, ytr, Xva, yva):
    """Ajusta y devuelve (modelo, segundos, n_arboles). XGBoost usa validacion solo para parada temprana."""
    m = modelo(nombre, cfg, semilla_alg)
    t0 = time.perf_counter()
    if nombre == 'xgb':
        pre = m.steps[0][1]
        Ztr = pre.fit_transform(Xtr)
        Zva = pre.transform(Xva)
        m.steps[1][1].fit(Ztr, ytr, eval_set=[(Zva, yva)], verbose=False)
        n_arb = int(m.steps[1][1].best_iteration) + 1
    else:
        m.fit(Xtr, ytr)
        n_arb = None
    return m, time.perf_counter() - t0, n_arb


def _intercepto_offset(y, off):
    """Intercepto de calibracion con pendiente fija en 1: resuelve sum(y - expit(a + off)) = 0."""
    return brentq(lambda a: (y - expit(a + off)).sum(), -20, 20)


def metricas(ph, y, p):
    ph = np.clip(ph, 1e-6, 1 - 1e-6)
    lg = logit(ph)
    cal = LogisticRegression(penalty=None, max_iter=1000).fit(lg.reshape(-1, 1), y)
    n10 = int(np.ceil(0.10 * len(ph)))
    rng = np.random.default_rng(0)
    orden = np.lexsort((rng.random(len(ph)), -ph))           # empates por orden aleatorio con semilla
    captura = y[orden[:n10]].sum() / max(y.sum(), 1)
    return dict(error_recuperacion=float(np.mean((ph - p) ** 2)),
                brier=float(np.mean((ph - y) ** 2)),
                logloss=float(-np.mean(y * np.log(ph) + (1 - y) * np.log(1 - ph))),
                intercepto_pend1=float(_intercepto_offset(y, lg)),
                intercepto=float(cal.intercept_[0]), pendiente=float(cal.coef_[0, 0]),
                auc=float(roc_auc_score(y, ph)) if 0 < y.sum() < len(y) else np.nan,
                captura10=float(captura), media_ph=float(ph.mean()), media_y=float(y.mean()), media_p=float(p.mean()))

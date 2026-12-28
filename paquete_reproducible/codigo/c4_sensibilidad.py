# -*- coding: utf-8 -*-
"""
Sensibilidad de las conclusiones a los supuestos del generador (analisis complementario).
=========================================================================================
Reconstruye el generador de b3_generador.py (mismas variables, coeficientes, efectos de cadena,
acotamiento y residualizacion) y varia dos supuestos de diseno en los mecanismos M2 y M3 con
frecuencia del 5 %:
  - proporcion no lineal del indice: 25 % y 75 % (base: 50 %), con AUC del modelo ideal de 0,72;
  - dificultad: AUC del modelo ideal de 0,65 y 0,80 (base: 0,72), con proporcion no lineal del 50 %.
Control: con los valores base reproduce las probabilidades de datos/v3_e4_p.parquet.
Para cada variante corre 20 replicas (generacion 3000 + r, algoritmo 7000 + r) de los cuatro modelos,
con la configuracion congelada del escenario base correspondiente (sin reajustar hiperparametros).
Uso:  python c4_sensibilidad.py [R=20]
Salidas: datos/v3_e6_sens_p.parquet, datos/v3_e6_sens_diagnostico.csv, datos/v3_e6_sens_metricas.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from comun import D, ajustar, cargar, metricas, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
G = json.load(open(D / 'v3_e4_generador.json', encoding='utf-8'))
BETA, PI = G['beta'], 0.05
VARIANTES = [(m, s, a) for m in ['M2', 'M3'] for s, a in [(0.25, 0.72), (0.75, 0.72), (0.50, 0.65), (0.50, 0.80)]]


def auc_esperado(score, p):
    o = np.argsort(score, kind='mergesort')
    s, pp = np.asarray(score)[o], np.asarray(p)[o]
    q = 1 - pp
    _, ini = np.unique(s, return_index=True)
    Pp, Q, PQ = np.add.reduceat(pp, ini), np.add.reduceat(q, ini), np.add.reduceat(pp * q, ini)
    q_antes = np.concatenate([[0], np.cumsum(Q)[:-1]])
    return ((Pp * q_antes).sum() + 0.5 * ((Pp * Q).sum() - PQ.sum())) / (pp.sum() * q.sum() - (pp * q).sum())


B = pd.read_parquet(D / 'v3_e3_base.parquet')
tr = (B.particion == 'entrenamiento').values
Xg = pd.DataFrame(index=B.index)
crudo = dict(valor=np.log(B.valor_credito.astype(float)), plazo=B.plazo.astype(float))
for k, v in crudo.items():
    a = G['acotamiento'][k]
    Xg[f'z_{k}'] = (v.clip(a['p005'], a['p995']) - a['media']) / a['de']
Xg['nuevo'] = B.nuevo.astype(float)
Xg['pequeno'] = (B.tipo_productor == 'Pequeño').astype(float)
Xg['sustit'] = (B.tipo_cartera == 'Sustitutiva').astype(float)
Xg['u_cadena'] = B.cadena.map(G['efecto_cadena']).fillna(0.0)
L = (sum(BETA[c] * Xg[c] for c in BETA) + Xg.u_cadena).values
N_raw = {'M2': (Xg.z_plazo ** 2 + np.logaddexp(0, -2 * (Xg.z_valor + 0.5))).values,
         'M3': (1.2 * Xg.nuevo * Xg.pequeno + 1.0 * (B.plazo > 84).astype(float) * (1 - Xg.pequeno)
                + 0.8 * Xg.z_plazo * Xg.nuevo + 0.8 * (Xg.z_valor < -1).astype(float) * (Xg.u_cadena > 0).astype(float)).values}
coef_cols = list(G['mecanismos']['M2']['coef_residualizacion'].keys())
cad_tr = sorted(G['efecto_cadena'].keys())
Dm = pd.concat([pd.Series(1.0, index=B.index, name='const'), Xg[['z_valor', 'z_plazo', 'nuevo', 'pequeno', 'sustit']],
                pd.get_dummies(B.cadena.where(B.cadena.isin(cad_tr), 'otra'), prefix='cad', drop_first=True, dtype=float)],
               axis=1)[coef_cols].values
RES = {}
for m in ['M2', 'M3']:
    c = np.array(list(G['mecanismos'][m]['coef_residualizacion'].values()))
    RES[m] = N_raw[m] - Dm @ c


def calibrar(f, auc_obj):
    def alfa(eta):
        return brentq(lambda a: expit(a + eta * f[tr]).mean() - PI, -200, 200)
    eta = brentq(lambda e: auc_esperado(f[tr], expit(alfa(e) + e * f[tr])) - auc_obj, 0.05, 6, xtol=1e-6)
    return eta, alfa(eta)


Pbase = pd.read_parquet(D / 'v3_e4_p.parquet')
Ps, diag = pd.DataFrame({'id_credito': B.id_credito}), []
for m, share, auc_obj in [('M2', 0.5, 0.72), ('M3', 0.5, 0.72)] + VARIANTES:
    res = RES[m]
    k = np.sqrt(share / (1 - share)) * L[tr].std() / res[tr].std()
    f = L + k * res
    eta, a = calibrar(f, auc_obj)
    p = expit(a + eta * f)
    nombre = f'{m}_nl{int(share * 100)}_auc{int(round(auc_obj * 100))}'
    if (share, auc_obj) == (0.5, 0.72):
        dif = np.abs(p - Pbase[f'{m}_p05'].values).max()
        print(f'Control {m}: diferencia maxima con el generador base = {dif:.2e}')
        assert dif < 1e-6, 'el generador reconstruido no reproduce el base'
        continue
    Ps[nombre] = p
    te = (B.particion == 'prueba').values
    diag.append(dict(variante=nombre, mecanismo=m, proporcion_no_lineal=share, auc_objetivo=auc_obj, eta=eta, alpha=a,
                     media_p_prueba=p[te].mean(), auc_oraculo_prueba=auc_esperado(p[te], p[te])))
Ps.to_parquet(D / 'v3_e6_sens_p.parquet', index=False)
pd.DataFrame(diag).to_csv(D / 'v3_e6_sens_diagnostico.csv', index=False)
print(pd.DataFrame(diag).round(4).to_string(index=False), flush=True)

# ---------------------------------------------------------------- replicas
CONG = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
X, _, part = cargar()
tr2, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
F = D / 'v3_e6_sens_metricas.csv'
hechos = set()
if F.exists():
    prev = pd.read_csv(F)
    hechos = set(zip(prev.variante, prev.replica))
t0 = time.perf_counter()
nombres = [c for c in Ps.columns if c != 'id_credito']
for r in range(1, R + 1):
    for iv, v in enumerate(nombres):
        if (v, r) in hechos:
            continue
        p = Ps[v].values
        y = simular_y(p, 3000 + r, 100 + iv)
        base = f'{v[:2]}_p05'
        filas = [dict(variante=v, replica=r, modelo='constante',
                      **metricas(np.full(te.sum(), y[tr2].mean()), y[te], p[te]))]
        for m in ['glm_lineal', 'glm_flexible', 'rf', 'xgb']:
            mod, seg, _ = ajustar(m, CONG[f'{base}|{m}'], 7000 + r, X[tr2], y[tr2], X[va], y[va])
            filas.append(dict(variante=v, replica=r, modelo=m, segundos=seg,
                              **metricas(mod.predict_proba(X[te])[:, 1], y[te], p[te])))
        pd.DataFrame(filas).to_csv(F, mode='a', header=not F.exists(), index=False)
        print(f'r{r:02d} {v} listo  [{(time.perf_counter() - t0) / 60:.1f} min]', flush=True)
print('Sensibilidad terminada', flush=True)

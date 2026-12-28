# -*- coding: utf-8 -*-
"""
Re-ejecucion diagnostica de las replicas 1 a K (analisis complementario, posterior al congelamiento).
====================================================================================================
Con las mismas semillas que las replicas finales (generacion 1000 + r, algoritmo 5000 + r) y la misma
configuracion congelada, reproduce exactamente los modelos de las replicas 1 a K y guarda lo que las
replicas finales no guardaron: las predicciones por credito. Con ellas calcula:
  - comprobacion de reproducibilidad: las metricas de prueba deben coincidir con datos/v3_e5_metricas.csv;
  - KS y Gini en validacion (2024Q2) y prueba (2024Q3), y las demas metricas en validacion;
  - PSI del puntaje entre entrenamiento y prueba (deciles de entrenamiento);
  - metricas tambien en entrenamiento (para comparar entrenamiento, validacion y prueba);
  - PSI por cosecha frente al puntaje de entrenamiento, con la PD media, la probabilidad verdadera
    media y la frecuencia simulada de cada cosecha;
  - curvas ROC de la replica 1 en validacion y prueba (puntos submuestreados);
  - importancia por permutacion en la replica 1: aumento del error de recuperacion y caida del AUC
    al permutar cada covariable en prueba (3 repeticiones).
Uso:  python c2_diagnostico.py [K=10]
Salidas: datos/v3_e6_diag_metricas.csv, datos/v3_e6_diag_roc.csv, datos/v3_e6_diag_importancia.csv,
         datos/v3_e6_diag_reproducibilidad.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from comun import BIN, CAT, CONT, D, ESCENARIOS, ajustar, cargar, metricas, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODELOS = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
CONG = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
FINAL = pd.read_csv(D / 'v3_e5_metricas.csv').set_index(['escenario', 'replica', 'modelo'])
X, P, part = cargar()
COSECHA = pd.read_parquet(D / 'v3_e3_base.parquet', columns=['cosecha']).cosecha.values
tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
Xtr, Xva, Xte = X[tr], X[va], X[te]
COVS = CONT + BIN + CAT


def ks(y, s):
    f, t, _ = roc_curve(y, s)
    return float(np.max(t - f))


def psi(ref, act, bins=10):
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    a = np.histogram(ref, cortes)[0] / len(ref)
    b = np.histogram(act, cortes)[0] / len(act)
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


met, roc, imp, rep, coh = [], [], [], [], []
t0 = time.perf_counter()
for r in range(1, K + 1):
    for ie, s in enumerate(ESCENARIOS):
        p = P[s].values
        y = simular_y(p, 1000 + r, ie)
        for m in MODELOS:
            mod, seg, n_arb = ajustar(m, CONG[f'{s}|{m}'], 5000 + r, Xtr, y[tr], Xva, y[va])
            ptr, pva, pte = (mod.predict_proba(Z)[:, 1] for Z in (Xtr, Xva, Xte))
            mtr, mv, mt = metricas(ptr, y[tr], p[tr]), metricas(pva, y[va], p[va]), metricas(pte, y[te], p[te])
            # PSI y nivel por cosecha (referencia: puntaje en entrenamiento)
            ph_all = np.empty(len(p))
            ph_all[tr], ph_all[va], ph_all[te] = ptr, pva, pte
            for c in sorted(set(COSECHA)):
                mc = COSECHA == c
                coh.append(dict(escenario=s, replica=r, modelo=m, cosecha=c, psi=psi(ptr, ph_all[mc]),
                                media_ph=ph_all[mc].mean(), media_p=p[mc].mean(), media_y=y[mc].mean()))
            fin = FINAL.loc[(s, r, m)]
            rep.append(dict(escenario=s, replica=r, modelo=m, er_final=fin.error_recuperacion, er_rerun=mt['error_recuperacion'],
                            auc_final=fin.auc, auc_rerun=mt['auc'],
                            identico=bool(np.isclose(fin.error_recuperacion, mt['error_recuperacion'], rtol=1e-9, atol=1e-12)
                                          and np.isclose(fin.auc, mt['auc'], rtol=1e-9))))
            met.append(dict(escenario=s, replica=r, modelo=m, ks_entren=ks(y[tr], ptr), ks_val=ks(y[va], pva),
                            ks_prueba=ks(y[te], pte), gini_entren=2 * mtr['auc'] - 1, gini_val=2 * mv['auc'] - 1,
                            gini_prueba=2 * mt['auc'] - 1, psi_entren_prueba=psi(ptr, pte), psi_entren_val=psi(ptr, pva),
                            **{f'{k}_entren': v for k, v in mtr.items()},
                            **{f'{k}_val': v for k, v in mv.items()}, **{f'{k}_prueba': v for k, v in mt.items()}))
            if r == 1:
                for nombre_p, yy, ss in [('validacion', y[va], pva), ('prueba', y[te], pte)]:
                    f, t, _ = roc_curve(yy, ss)
                    idx = np.unique(np.linspace(0, len(f) - 1, 200).astype(int))
                    roc.append(pd.DataFrame(dict(escenario=s, modelo=m, particion=nombre_p, fpr=f[idx], tpr=t[idx])))
                rng = np.random.default_rng(77)
                base_er, base_auc = mt['error_recuperacion'], mt['auc']
                for c in COVS:
                    d_er, d_auc = [], []
                    for _ in range(3):
                        Xp = Xte.copy()
                        Xp[c] = rng.permutation(Xp[c].values)
                        pp = mod.predict_proba(Xp)[:, 1]
                        mp = metricas(pp, y[te], p[te])
                        d_er.append(mp['error_recuperacion'] - base_er)
                        d_auc.append(base_auc - mp['auc'])
                    imp.append(dict(escenario=s, modelo=m, variable=c, aumento_er=np.mean(d_er), caida_auc=np.mean(d_auc)))
        print(f'r{r:02d} {s} listo  [{(time.perf_counter() - t0) / 60:.1f} min]', flush=True)
        pd.DataFrame(met).to_csv(D / 'v3_e6_diag_metricas.csv', index=False)
        pd.DataFrame(rep).to_csv(D / 'v3_e6_diag_reproducibilidad.csv', index=False)
        pd.DataFrame(coh).to_csv(D / 'v3_e6_diag_cosechas.csv', index=False)
        if roc:
            pd.concat(roc).to_csv(D / 'v3_e6_diag_roc.csv', index=False)
        if imp:
            pd.DataFrame(imp).to_csv(D / 'v3_e6_diag_importancia.csv', index=False)
R = pd.DataFrame(rep)
print(f'Reproducibilidad: {int(R.identico.sum())} de {len(R)} ajustes identicos a las replicas finales')

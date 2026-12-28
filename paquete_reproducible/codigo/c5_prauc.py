# -*- coding: utf-8 -*-
"""
Precision promedio (AP) y captura del 5 % superior (analisis complementario;
Guia de correcciones, apartado 7.2).
============================================================================================================
Re-entrena las replicas 1 a K de los escenarios al 5 % con las mismas semillas (generacion 1000 + r, algoritmo
5000 + r) y la configuracion congelada, y calcula en la cosecha de prueba (2024Q3):
  - precision promedio (AP, average_precision_score: pondera las precisiones por los incrementos de
    exhaustividad; no es una integracion trapezoidal del area bajo la curva) de cada modelo y del modelo
    ideal (p como puntaje); la columna del CSV conserva el nombre pr_auc;
  - captura del 5 % y del 10 % superior, con empates por orden aleatorio con semilla (como en comun);
  - comprobacion: el error de recuperacion debe coincidir con datos/v3_e5_metricas.csv.
Uso:  python c5_prauc.py [K=3]     (re-entrena; unos 20 minutos)
      python c5_prauc.py tabla     (solo rehace la tabla desde datos/v3_e6_prauc.csv)
Salidas: datos/v3_e6_prauc.csv, resultados/tablas/tab_e6_prauc.tex
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from configuracion import TABLAS
from comun import D, ESCENARIOS, ajustar, cargar, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
SOLO_TABLA = len(sys.argv) > 1 and sys.argv[1] == 'tabla'   # solo rehace la tabla desde el CSV guardado
K = 3 if SOLO_TABLA else (int(sys.argv[1]) if len(sys.argv) > 1 else 3)
ESC = ['M1_p05', 'M2_p05', 'M3_p05']
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
MET = {'glm_lineal': 'GLM lineal', 'glm_flexible': 'GLM flexible', 'rf': 'Random Forest', 'xgb': 'XGBoost'}


def captura(ph, y, frac):
    n = int(np.ceil(frac * len(ph)))
    orden = np.lexsort((np.random.default_rng(0).random(len(ph)), -ph))
    return y[orden[:n]].sum() / max(y.sum(), 1)


if SOLO_TABLA:
    R = pd.read_csv(D / 'v3_e6_prauc.csv')
else:
    CONG = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
    FIN = pd.read_csv(D / 'v3_e5_metricas.csv').set_index(['escenario', 'replica', 'modelo'])
    X, P, part = cargar()
    tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'

    filas = []
    t0 = time.perf_counter()
    for r in range(1, K + 1):
        for s in ESC:
            p = P[s].values
            y = simular_y(p, 1000 + r, ESCENARIOS.index(s))
            yt, pt = y[te], p[te]
            filas.append(dict(escenario=s, replica=r, modelo='oraculo', pr_auc=average_precision_score(yt, pt),
                              captura05=captura(pt, yt, 0.05), captura10=captura(pt, yt, 0.10), frecuencia=yt.mean(),
                              er=np.nan, er_final=np.nan))
            for m in MOD:
                mod, _, _ = ajustar(m, CONG[f'{s}|{m}'], 5000 + r, X[tr], y[tr], X[va], y[va])
                ph = mod.predict_proba(X[te])[:, 1]
                filas.append(dict(escenario=s, replica=r, modelo=m, pr_auc=average_precision_score(yt, ph),
                                  captura05=captura(ph, yt, 0.05), captura10=captura(ph, yt, 0.10), frecuencia=yt.mean(),
                                  er=float(np.mean((ph - pt) ** 2)), er_final=FIN.loc[(s, r, m), 'error_recuperacion']))
            print(f'r{r} {s} listo  [{(time.perf_counter() - t0) / 60:.1f} min]', flush=True)
    R = pd.DataFrame(filas)
    R.to_csv(D / 'v3_e6_prauc.csv', index=False)
    dif = (R.er - R.er_final).abs().max()
    print(f'Diferencia máxima de ER con las réplicas finales: {dif:.2e}')


def num(x, dec=1):
    return f'{x:,.{dec}f}'.replace(',', '\\,').replace('.', ',')


g = R.groupby(['escenario', 'modelo']).mean(numeric_only=True)
lin = ['\\begin{tabular}{l l r r r}', '\\toprule',
       '\\textbf{Escenario} & \\textbf{Modelo} & \\textbf{AP} & \\textbf{Captura 5\\,\\%} & '
       '\\textbf{Captura 10\\,\\%} \\\\', '\\midrule']
for s in ESC:
    for k, m in enumerate(MOD + ['oraculo']):
        x = g.loc[(s, m)]
        nom = '\\textit{Modelo ideal ($p$)}' if m == 'oraculo' else MET[m]
        celdas = [num(x.pr_auc, 3), f'{num(100 * x.captura05)}\\,\\%', f'{num(100 * x.captura10)}\\,\\%']
        if m == 'oraculo':
            celdas = [f'\\textit{{{c}}}' for c in celdas]
        et = f'{s[:2]}, 5\\,\\%' if k == 0 else ''
        lin.append(f'{et} & {nom} & ' + ' & '.join(celdas) + ' \\\\')
    if s != ESC[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
(TABLAS / 'tab_e6_prauc.tex').write_text('\n'.join(lin), encoding='utf-8')
pd.set_option('display.width', 200)
print(g[['pr_auc', 'captura05', 'captura10', 'frecuencia']].round(4).to_string())

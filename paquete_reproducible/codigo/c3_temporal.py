# -*- coding: utf-8 -*-
"""
Validacion temporal con la respuesta simulada (analisis complementario; secciones 7.3 y 7.5.3 de la
version revisada, adaptadas).
====================================================================================================
Con el generador fijo, estos analisis miden como afectan a los modelos los cambios de COMPOSICION
entre cosechas; no validan incumplimientos reales. Escenarios M1, M2 y M3 al 5 %, replicas 1 a R con
las mismas semillas de las replicas finales (generacion 1000 + r, algoritmo 5000 + r) y la
configuracion congelada de cada escenario.
  backtesting  ventana creciente: prueba en 2023Q4, 2024Q1, 2024Q2 y 2024Q3; validacion (parada
               temprana) en la cosecha anterior; entrenamiento con todas las cosechas previas
  distancia    prueba en 2024Q3 con la validacion a 2, 3, 4 y 5 trimestres (la distancia 1 es el
               corte 2024Q3 del backtesting, igual a las replicas finales)
  aleatoria    particion aleatoria 75 / 12,5 / 12,5 de todas las cosechas (semilla 4242 + r)
Uso:  python c3_temporal.py [R=5]
Salida: datos/v3_e6_temporal.csv
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from comun import D, ESCENARIOS, ajustar, cargar, metricas, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ESC = ['M1_p05', 'M2_p05', 'M3_p05']
MODELOS = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
COS = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3']
CONG = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
X, P, part = cargar()
cos = pd.read_parquet(D / 'v3_e3_base.parquet', columns=['cosecha']).cosecha.values

DIS = []
for T in ['2023Q4', '2024Q1', '2024Q2', '2024Q3']:                      # backtesting
    it = COS.index(T)
    DIS.append(('backtesting', T, COS[:it - 1], COS[it - 1], T))
for d in [2, 3, 4, 5]:                                                   # distancia a 2024Q3
    iv = COS.index('2024Q3') - d
    DIS.append(('distancia', f'{d} trimestres', COS[:iv], COS[iv], '2024Q3'))
F = D / 'v3_e6_temporal.csv'
hechos = set()
if F.exists():
    prev = pd.read_csv(F)
    hechos = set(zip(prev.diseno, prev.corte, prev.escenario, prev.replica))


def ks(y, s):
    f, t, _ = roc_curve(y, s)
    return float(np.max(t - f))


t0 = time.perf_counter()
for r in range(1, R + 1):
    for s in ESC:
        ie = ESCENARIOS.index(s)
        p = P[s].values
        y = simular_y(p, 1000 + r, ie)
        rng = np.random.default_rng(4242 + r)
        u = rng.random(len(p))
        disenos = [(n, c, np.isin(cos, tr), cos == va, cos == te) for n, c, tr, va, te in DIS]
        disenos.append(('aleatoria', 'aleatoria', u < 0.75, (u >= 0.75) & (u < 0.875), u >= 0.875))
        for nombre, corte, mtr, mva, mte in disenos:
            if (nombre, corte, s, r) in hechos:
                continue
            filas = []
            for m in MODELOS:
                mod, seg, n_arb = ajustar(m, CONG[f'{s}|{m}'], 5000 + r, X[mtr], y[mtr], X[mva], y[mva])
                ph = mod.predict_proba(X[mte])[:, 1]
                filas.append(dict(diseno=nombre, corte=corte, escenario=s, replica=r, modelo=m,
                                  n_entren=int(mtr.sum()), n_prueba=int(mte.sum()), segundos=seg,
                                  ks=ks(y[mte], ph), **metricas(ph, y[mte], p[mte])))
            pd.DataFrame(filas).to_csv(F, mode='a', header=not F.exists(), index=False)
            print(f'r{r} {s} {nombre} {corte} listo  [{(time.perf_counter() - t0) / 60:.1f} min]', flush=True)
print('Validacion temporal terminada', flush=True)

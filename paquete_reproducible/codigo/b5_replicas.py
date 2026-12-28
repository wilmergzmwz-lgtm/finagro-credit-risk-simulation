# -*- coding: utf-8 -*-
"""
B5. Replicas finales del estudio semisintetico (protocolo E2, secciones 5 y 6).
==========================================================================================
Para cada replica r y escenario s: genera una nueva Y con la semilla 1000 + r (flujo propio por
escenario), entrena los cuatro modelos con la configuracion congelada en el piloto
(datos/v3_e4_config_congelada.json) y la semilla de algoritmo 5000 + r, y calcula las metricas
del protocolo en la cosecha de prueba (2024Q3). Incluye la referencia de probabilidad constante.
Los cuatro modelos reciben exactamente las mismas Y en cada replica.

Las replicas se recorren en orden (r = 1 en los seis escenarios, luego r = 2, ...), de modo que
los resultados parciales quedan equilibrados entre escenarios. Cada replica se guarda al
terminar; si el proceso se interrumpe, al relanzarlo continua donde quedo. Los fallos de ajuste
se registran con su mensaje y metricas vacias, sin eliminarse.

Uso:  python b5_replicas.py [R=100] [r_inicial=1]
Salidas: datos/v3_e5_metricas.csv      una fila por escenario, replica y modelo
         datos/v3_e5_calibracion.csv   deciles de calibracion por escenario, replica y modelo
"""
import json
import sys
import time
import traceback

import numpy as np
import pandas as pd

from comun import D, ESCENARIOS, ajustar, cargar, metricas, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
R0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODELOS = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
F_MET, F_CAL = D / 'v3_e5_metricas.csv', D / 'v3_e5_calibracion.csv'

CONG = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
X, P, part = cargar()
tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
Xtr, Xva, Xte = X[tr], X[va], X[te]
hechos = set()
if F_MET.exists():
    prev = pd.read_csv(F_MET)
    hechos = set(zip(prev.escenario, prev.replica))
    print(f'Continuando: {len(hechos)} combinaciones escenario-replica ya calculadas', flush=True)


def deciles(ph, y, p):
    q = pd.qcut(pd.Series(ph).rank(method='first'), 10, labels=False)
    return (pd.DataFrame(dict(decil=q, ph=ph, y=y, p=p)).groupby('decil')
            .agg(creditos=('y', 'size'), media_ph=('ph', 'mean'), media_y=('y', 'mean'), media_p=('p', 'mean'))
            .reset_index())


t_ini = time.perf_counter()
for r in range(R0, R + 1):
    for ie, s in enumerate(ESCENARIOS):
        if (s, r) in hechos:
            continue
        p = P[s].values
        y = simular_y(p, 1000 + r, ie)
        filas, cal = [], []
        # referencia: probabilidad constante igual a la frecuencia de entrenamiento
        pc = np.full(te.sum(), y[tr].mean())
        filas.append(dict(escenario=s, replica=r, modelo='constante', segundos=0.0, n_arboles=None, error='',
                          **metricas(pc, y[te], p[te])))
        for m in MODELOS:
            cfg = CONG[f'{s}|{m}']
            try:
                mod, seg, n_arb = ajustar(m, cfg, 5000 + r, Xtr, y[tr], Xva, y[va])
                ph = mod.predict_proba(Xte)[:, 1]
                filas.append(dict(escenario=s, replica=r, modelo=m, segundos=seg, n_arboles=n_arb, error='',
                                  **metricas(ph, y[te], p[te])))
                cal.append(deciles(ph, y[te], p[te]).assign(escenario=s, replica=r, modelo=m))
            except Exception as e:                                   # se registra, no se elimina
                filas.append(dict(escenario=s, replica=r, modelo=m, segundos=np.nan, n_arboles=None,
                                  error=f'{type(e).__name__}: {e}'))
                traceback.print_exc()
        pd.DataFrame(filas).to_csv(F_MET, mode='a', header=not F_MET.exists(), index=False)
        if cal:
            pd.concat(cal).to_csv(F_CAL, mode='a', header=not F_CAL.exists(), index=False)
        hechos.add((s, r))
        f = pd.DataFrame(filas).set_index('modelo')
        print(f'r{r:03d} {s}  ER: ' + '  '.join(f'{m} {f.loc[m, "error_recuperacion"]:.6f}' for m in MODELOS
                                               if m in f.index and pd.notna(f.loc[m].get('error_recuperacion')))
              + f'  [{(time.perf_counter() - t_ini) / 60:.1f} min]', flush=True)
print('Listo:', len(hechos), 'combinaciones escenario-replica', flush=True)

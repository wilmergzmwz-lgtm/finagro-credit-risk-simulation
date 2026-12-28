# -*- coding: utf-8 -*-
"""
Entregable E4 - Piloto del experimento (protocolo E2, secciones 4 y 6).
=======================================================================
Replicas piloto con semillas de generacion 1-5 (se excluyen del analisis final). Para cada
escenario, replica, modelo y configuracion de la rejilla se ajusta en entrenamiento y se mide
el Brier en validacion; la configuracion con menor Brier medio de validacion por escenario y
modelo queda congelada para E5. Tambien se registran tiempos y las metricas de prueba de la
configuracion elegida (solo para comprobar el codigo; no son resultados del estudio).

Uso:
  python v3_e4_piloto.py tiempo      -> una replica de M1_p05 con todas las configuraciones
  python v3_e4_piloto.py completo    -> 6 escenarios x 5 replicas
Salidas: data/v3_e4_piloto_validacion.csv, data/v3_e4_piloto_prueba.csv,
         data/v3_e4_config_congelada.json
"""
import json
import sys

import numpy as np
import pandas as pd

from v3_sim_comun import D, ESCENARIOS, REJILLAS, ajustar, cargar, metricas, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
MODO = sys.argv[1] if len(sys.argv) > 1 else 'tiempo'
SEMILLAS = [1] if MODO == 'tiempo' else [1, 2, 3, 4, 5]
ESC = ['M1_p05'] if MODO == 'tiempo' else ESCENARIOS
SUF = '_tiempo' if MODO == 'tiempo' else ''
# modo 'glm': repite solo los dos GLM (tras incorporar el acotamiento de las continuas) y conserva
# las filas ya calculadas de Random Forest y XGBoost, que no dependen de ese cambio
REJ = {k: v for k, v in REJILLAS.items() if k.startswith('glm')} if MODO == 'glm' else REJILLAS

X, P, part = cargar()
tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
Xtr, Xva, Xte = X[tr], X[va], X[te]
filas, prueba = [], []
if MODO == 'glm':
    previo = pd.read_csv(D / 'v3_e4_piloto_validacion.csv')
    previo.to_csv(D / 'v3_e4_piloto_validacion_sin_acotar.csv', index=False)
    filas = previo[~previo.modelo.str.startswith('glm')].to_dict('records')
for s in ESC:
    ie = ESCENARIOS.index(s)
    p = P[s].values
    for r in SEMILLAS:
        y = simular_y(p, r, ie)
        for nombre, rej in REJ.items():
            for c, cfg in enumerate(rej):
                m, seg, n_arb = ajustar(nombre, cfg, 9000 + r, Xtr, y[tr], Xva, y[va])
                pva = m.predict_proba(Xva)[:, 1]
                pte = m.predict_proba(Xte)[:, 1]
                mv = metricas(pva, y[va], p[va])
                mt = metricas(pte, y[te], p[te])
                filas.append(dict(escenario=s, replica=r, modelo=nombre, config=c, cfg=json.dumps(cfg), segundos=seg,
                                  n_arboles=n_arb, brier_val=mv['brier'], recup_val=mv['error_recuperacion'],
                                  **{f'{k}_prueba': v for k, v in mt.items()}))
                print(f'{s} r{r} {nombre:<13} cfg{c} {json.dumps(cfg):<45} {seg:7.1f}s  Brier val {mv["brier"]:.5f}'
                      f'  recup prueba {mt["error_recuperacion"]:.6f}  AUC prueba {mt["auc"]:.4f}', flush=True)
        pd.DataFrame(filas).to_csv(D / f'v3_e4_piloto_validacion{SUF}.csv', index=False)
V = pd.DataFrame(filas)
V.to_csv(D / f'v3_e4_piloto_validacion{SUF}.csv', index=False)
# configuracion congelada: menor Brier medio de validacion por escenario y modelo
sel = (V.groupby(['escenario', 'modelo', 'config', 'cfg']).brier_val.mean().reset_index()
       .sort_values('brier_val').groupby(['escenario', 'modelo']).head(1))
cong = {f'{r.escenario}|{r.modelo}': json.loads(r.cfg) for r in sel.itertuples()}
ntree = V.merge(sel[['escenario', 'modelo', 'config']]).query("modelo == 'xgb'").groupby('escenario').n_arboles.median()
json.dump(dict(configuraciones=cong, xgb_arboles_mediana=ntree.to_dict(), criterio='menor Brier medio en validacion',
               semillas_piloto=SEMILLAS), open(D / f'v3_e4_config_congelada{SUF}.json', 'w'), indent=1)
T = V.merge(sel[['escenario', 'modelo', 'config']])
T.to_csv(D / f'v3_e4_piloto_prueba{SUF}.csv', index=False)
print('\nTiempo medio por ajuste (s):')
print(V.groupby(['modelo', 'config']).segundos.mean().round(1).to_string())
print('\nConfiguracion elegida y metricas de prueba del piloto (media de replicas):')
print(T.groupby(['escenario', 'modelo'])[['error_recuperacion_prueba', 'brier_prueba', 'auc_prueba', 'pendiente_prueba',
                                          'segundos']].mean().round(5).to_string())

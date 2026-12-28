# -*- coding: utf-8 -*-
"""
C7. Cuánto de la parte no lineal de M2 explica el destino del crédito (Sección 7.9).
====================================================================================
Regresiones lineales, en entrenamiento, de la parte no lineal de M2 (efecto en U del plazo y riesgo
de los montos pequeños) sobre el valor y el plazo en forma lineal, sobre el destino y sobre la cadena.
Uso:  python c7_destino_proxy.py
"""
import json

import numpy as np
import pandas as pd

from configuracion import DATOS

b = pd.read_parquet(DATOS / 'v3_e3_base.parquet')
G = json.load(open(DATOS / 'v3_e4_generador.json', encoding='utf-8'))
tr = (b.particion == 'entrenamiento').values
z = {}
for k, v in {'valor': np.log(b.valor_credito.astype(float)), 'plazo': b.plazo.astype(float)}.items():
    a = G['acotamiento'][k]
    z[k] = ((v.clip(a['p005'], a['p995']) - a['media']) / a['de']).values
N = z['plazo'] ** 2 + np.logaddexp(0, -2 * (z['valor'] + 0.5))       # parte no lineal de M2


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - np.var(y - X @ beta) / np.var(y)


lin = np.column_stack([z['valor'], z['plazo']])[tr]
y = N[tr]
dest = pd.get_dummies(b.cod_destino.astype(str), drop_first=True, dtype=float).values[tr]
cad = pd.get_dummies(b.cadena.astype(str), drop_first=True, dtype=float).values[tr]
print('R2 de la parte no lineal de M2 explicada por:')
print('  valor y plazo lineales:', round(r2(y, lin), 3))
print('  + destino (one-hot):  ', round(r2(y, np.column_stack([lin, dest])), 3))
print('  + cadena (one-hot):   ', round(r2(y, np.column_stack([lin, cad])), 3))
print('  solo destino:         ', round(r2(y, dest), 3))

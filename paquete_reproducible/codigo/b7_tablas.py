# -*- coding: utf-8 -*-
"""
B7. Tablas y cifras del capitulo de resultados, generadas desde los resultados.
=============================================================================================
Lee datos/v3_e5_tabla_principal.csv, datos/v3_e5_diferencias.csv y datos/v3_e5_metricas.csv
(producidos por b6_analisis.py y b5_replicas.py) y escribe archivos LaTeX que la tesis
incluye con \\input. Al volver a correr este script con los resultados finales, las tablas y las
cifras citadas en el texto se actualizan sin copiar numeros a mano.

Salidas (carpeta resultados/tablas/):
  tab_e5_frecuencia.tex     frecuencia simulada en prueba por escenario
  tab_e5_principal.tex      tabla principal por escenario y modelo
  tab_e5_diferencias.tex    diferencias emparejadas en error de recuperacion y AUC
  cifras_e5.tex             macros \\cf{escenario}{modelo}{medida} y \\cfd{escenario}{par}{medida}
"""
import sys

import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from configuracion import DATOS as D, TABLAS as OUT
ESC = ['M1_p05', 'M1_p10', 'M2_p05', 'M2_p10', 'M3_p05', 'M3_p10']
ET = {'M1_p05': 'M1, 5\\,\\%', 'M1_p10': 'M1, 10\\,\\%', 'M2_p05': 'M2, 5\\,\\%', 'M2_p10': 'M2, 10\\,\\%',
      'M3_p05': 'M3, 5\\,\\%', 'M3_p10': 'M3, 10\\,\\%'}
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb', 'constante']
MET = {'glm_lineal': 'GLM lineal', 'glm_flexible': 'GLM flexible', 'rf': 'Random Forest', 'xgb': 'XGBoost',
       'constante': 'Constante'}
CLAVE = {'glm_lineal': 'glmlin', 'glm_flexible': 'glmflex', 'rf': 'rf', 'xgb': 'xgb', 'constante': 'const'}
PARES = {'GLM flexible - GLM lineal': 'flexlin', 'Random Forest - GLM flexible': 'rfflex',
         'XGBoost - GLM flexible': 'xgbflex', 'XGBoost - Random Forest': 'xgbrf'}
PAR_ET = {'GLM flexible - GLM lineal': 'GLM flexible $-$ GLM lineal',
          'Random Forest - GLM flexible': 'Random Forest $-$ GLM flexible',
          'XGBoost - GLM flexible': 'XGBoost $-$ GLM flexible', 'XGBoost - Random Forest': 'XGBoost $-$ Random Forest'}


def num(x, dec=2):
    """Numero con coma decimal y espacio fino de miles."""
    if pd.isna(x):
        return '---'
    s = f'{x:,.{dec}f}'.replace(',', '\u2009').replace('.', ',').replace('\u2009', '\\,')
    return s.replace('-', '$-$') if s.startswith('-') else s


T = pd.read_csv(D / 'v3_e5_tabla_principal.csv')
DF = pd.read_csv(D / 'v3_e5_diferencias.csv')
M = pd.read_csv(D / 'v3_e5_metricas.csv')
M = M[M.error.fillna('').astype(str) == '']
R = int(M.groupby('escenario').replica.nunique().min())
n_prueba = 51166
erc = T[T.modelo == 'constante'].set_index('escenario').error_recuperacion_media

# ---------------------------------------------------------------- frecuencia simulada
fr = M[M.modelo == 'constante'].groupby('escenario').agg(media_y=('media_y', 'mean'), de_y=('media_y', 'std'),
                                                         media_p=('media_p', 'mean'))
lin = ['\\begin{tabular}{l r r r r}', '\\toprule',
       '\\textbf{Escenario} & \\textbf{$p$ media} & \\textbf{Frecuencia simulada} & '
       '\\textbf{DE entre réplicas} & \\textbf{Eventos} \\\\', '& \\textbf{(prueba)} & \\textbf{media} & & '
       '\\textbf{por réplica} \\\\', '\\midrule']
for s in ESC:
    f = fr.loc[s]
    lin.append(f'{ET[s]} & {num(100 * f.media_p)}\\,\\% & {num(100 * f.media_y)}\\,\\% & '
               f'{num(100 * f.de_y)} pp & {num(f.media_y * n_prueba, 0)} \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
(OUT / 'tab_e5_frecuencia.tex').write_text('\n'.join(lin), encoding='utf-8')

# ---------------------------------------------------------------- tabla principal
lin = ['\\begin{tabular}{l l r r r r r r r r}', '\\toprule',
       '& & \\multicolumn{3}{c}{\\textbf{Recuperación}} & \\multicolumn{2}{c}{\\textbf{Calibración}} & '
       '\\multicolumn{2}{c}{\\textbf{Discriminación}} & \\\\',
       '\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}',
       '\\textbf{Escenario} & \\textbf{Modelo} & \\textbf{ER $\\times 10^4$} & \\textbf{Err. típ.} & '
       '\\textbf{ER rel.} & \\textbf{Interc.} & \\textbf{Pend.} & \\textbf{AUC} & \\textbf{Capt. 10\\,\\%} & '
       '\\textbf{Seg.} \\\\',
       '\\midrule']
for s in ESC:
    for m in MOD:
        t = T[(T.escenario == s) & (T.modelo == m)]
        if t.empty:
            continue
        t = t.iloc[0]
        er = f'{num(1e4 * t.error_recuperacion_media)} ({num(1e4 * t.error_recuperacion_mcse, 3)})'
        tip = f'{num(100 * np.sqrt(t.error_recuperacion_media), 2)}'
        rel ='---' if m == 'constante' else f'{num(100 * t.er_relativo_media, 1)}\\,\\%'
        ic = '---' if m == 'constante' else num(t.intercepto_pend1_media, 3)
        pe = '---' if m == 'constante' else num(t.pendiente_media, 3)
        auc = '---' if m == 'constante' else num(t.auc_media, 3)
        cap = '---' if m == 'constante' else f'{num(100 * t.captura10_media, 1)}\\,\\%'
        seg = '---' if m == 'constante' else num(t.segundos_media, 1)
        nom = ET[s] if m == 'glm_lineal' else ''
        lin.append(f'{nom} & {MET[m]} & {er} & {tip} & {rel} & {ic} & {pe} & {auc} & {cap} & {seg} \\\\')
    if s != ESC[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
(OUT / 'tab_e5_principal.tex').write_text('\n'.join(lin), encoding='utf-8')

# ---------------------------------------------------------------- diferencias
d = DF[DF.medida.isin(['error_recuperacion', 'auc'])].copy()
lin = ['\\begin{tabular}{l l r r l r r}', '\\toprule',
       '& & \\multicolumn{3}{c}{\\textbf{Error de recuperación}} & \\multicolumn{2}{c}{\\textbf{AUC}} \\\\',
       '\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}',
       '\\textbf{Escenario} & \\textbf{Par} & \\textbf{$\\Delta$ (pts.)} & \\textbf{Gana 1.\\textsuperscript{o}} & '
       '\\textbf{Lectura} & \\textbf{$\\Delta$ (pts.)} & \\textbf{Lectura} \\\\', '\\midrule']
for s in ESC:
    for k, (pa, cl) in enumerate(PARES.items()):
        e = d[(d.escenario == s) & (d.par == pa) & (d.medida == 'error_recuperacion')]
        a = d[(d.escenario == s) & (d.par == pa) & (d.medida == 'auc')]
        if e.empty:
            continue
        e, a = e.iloc[0], a.iloc[0]
        de = 100 * e.media_dif / erc[s]
        me = 100 * 2 * e.mcse / erc[s]
        lec_e = 'clara' if e.lectura.startswith('clara') else 'no clara'
        lec_a = 'clara' if a.lectura.startswith('clara') else 'no clara'
        nom = ET[s] if k == 0 else ''
        lin.append(f'{nom} & {PAR_ET[pa]} & {num(de, 1)} $\\pm$ {num(me, 1)} & {num(e.pct_gana_primero, 0)}\\,\\% & '
                   f'{lec_e} & {num(100 * a.media_dif, 2)} $\\pm$ {num(100 * 2 * a.mcse, 2)} & {lec_a} \\\\')
    if s != ESC[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
(OUT / 'tab_e5_diferencias.tex').write_text('\n'.join(lin), encoding='utf-8')

# ---------------------------------------------------------------- cifras para el texto
mac = ['% Cifras generadas por b7_tablas.py: no editar a mano',
       '\\providecommand{\\cf}[3]{\\csname cf@#1@#2@#3\\endcsname}',
       '\\providecommand{\\cfd}[3]{\\csname cfd@#1@#2@#3\\endcsname}',
       f'\\providecommand{{\\Rfinal}}{{}}\\renewcommand{{\\Rfinal}}{{{R}}}']


def defm(nombre, valor):
    mac.append(f'\\expandafter\\def\\csname {nombre}\\endcsname{{{valor}}}')


for s in ESC:
    sc = s.replace('_', '')
    for m in MOD:
        t = T[(T.escenario == s) & (T.modelo == m)]
        if t.empty:
            continue
        t = t.iloc[0]
        defm(f'cf@{sc}@{CLAVE[m]}@er', num(1e4 * t.error_recuperacion_media))
        defm(f'cf@{sc}@{CLAVE[m]}@tip', num(100 * np.sqrt(t.error_recuperacion_media), 1))
        defm(f'cf@{sc}@{CLAVE[m]}@errel', num(100 * t.er_relativo_media, 1))
        defm(f'cf@{sc}@{CLAVE[m]}@auc', num(t.auc_media, 3))
        defm(f'cf@{sc}@{CLAVE[m]}@cap', num(100 * t.captura10_media, 1))
        defm(f'cf@{sc}@{CLAVE[m]}@pend', num(t.pendiente_media, 2))
        defm(f'cf@{sc}@{CLAVE[m]}@seg', num(t.segundos_media, 0))
    for pa, cl in PARES.items():
        e = d[(d.escenario == s) & (d.par == pa) & (d.medida == 'error_recuperacion')]
        a = d[(d.escenario == s) & (d.par == pa) & (d.medida == 'auc')]
        if not e.empty:
            defm(f'cfd@{sc}@{cl}@er', num(100 * e.iloc[0].media_dif / erc[s], 1))
            defm(f'cfd@{sc}@{cl}@gana', num(e.iloc[0].pct_gana_primero, 0))
        if not a.empty:
            defm(f'cfd@{sc}@{cl}@auc', num(100 * a.iloc[0].media_dif, 2))
(OUT / 'cifras_e5.tex').write_text('\n'.join(mac), encoding='utf-8')
print(f'Tablas y cifras escritas en {OUT} con {R} replicas por escenario')

# -*- coding: utf-8 -*-
"""
Tablas y figuras de los analisis complementarios (no modifican las replicas finales).
====================================================================================
Lee las salidas de c2_diagnostico.py, c4_sensibilidad.py y c3_temporal.py y produce:
  tab_e6_discriminacion.tex        AUC en entrenamiento, 2024Q2 y 2024Q3; Gini y KS en 2024Q3 (replicas 1-10)
  tab_e6_calibracion_cosecha.tex   intercepto y pendiente de calibracion en 2024Q2 y 2024Q3; Brier y log-loss
  tab_e6_psi_cosecha.tex           PSI del puntaje por cosecha frente a entrenamiento (M2 al 5 %)
  tab_e6_sensibilidad.tex          porcentaje de recuperacion por variante del generador
  tab_e6_backtesting.tex           ventana creciente, prueba en 2023Q4 a 2024Q3
  tab_e6_distancia.tex             prueba en 2024Q3 con la validacion a 1-5 trimestres
  tab_e6_aleatoria.tex             particion aleatoria frente a temporal
  fig_e6_roc.png  fig_e6_psi.png  fig_e6_importancia.png  fig_e6_sensibilidad.png
El porcentaje de recuperacion es 100 x (1 - ER_modelo / ER_constante), con la referencia constante igual a
la frecuencia simulada de entrenamiento. La validacion temporal no guardo esa referencia: se recalcula con
las mismas semillas (Y: 1000 + r; particion aleatoria: 4242 + r).
Uso:  python c6_complementario.py
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_auc_score, roc_curve

from comun import ESCENARIOS, cargar, simular_y

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from configuracion import DATOS as D, FIGURAS, TABLAS as OUT
coma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
MET = {'glm_lineal': 'GLM lineal', 'glm_flexible': 'GLM flexible', 'rf': 'Random Forest', 'xgb': 'XGBoost'}
MCORTO = {'glm_lineal': 'GLM lin.', 'glm_flexible': 'GLM flex.', 'rf': 'RF', 'xgb': 'XGB'}
COLOR = {'glm_lineal': '#4c72b0', 'glm_flexible': '#55a868', 'rf': '#c44e52', 'xgb': '#8172b2'}
ESC5 = ['M1_p05', 'M2_p05', 'M3_p05']
ET = {e: f'{e[:2]}, {int(e[-2:])}\\,\\%' for e in ESCENARIOS}
COS = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def num(x, dec=1):
    s = f'{x:,.{dec}f}'.replace(',', '\u2009').replace('.', ',').replace('\u2009', '\\,')
    return s.replace('-', '$-$') if s.startswith('-') else s


def guardar(nombre, lin):
    (OUT / nombre).write_text('\n'.join(lin), encoding='utf-8')


def cabecera_modelos(primeras, bloques):
    """Encabezado de dos niveles: columnas fijas y bloques de cuatro modelos."""
    n0 = len(primeras)
    l1 = ' & ' * (n0 - 1) + ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{\\textbf{{{b}}}}}' for b in bloques)
    cm = ''.join(f'\\cmidrule(lr){{{n0 + 1 + 4 * k}-{n0 + 4 + 4 * k}}}' for k in range(len(bloques)))
    l2 = ' & '.join(f'\\textbf{{{c}}}' for c in primeras) + ' & ' + \
        ' & '.join(f'\\textbf{{{MCORTO[m]}}}' for _ in bloques for m in MOD)
    return [l1 + ' \\\\', cm, l2 + ' \\\\']


X, P, part = cargar()
cos = pd.read_parquet(D / 'v3_e3_base.parquet', columns=['cosecha']).cosecha.values
tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'

# ======================================================================== 1. discriminacion (C1)
M = pd.read_csv(D / 'v3_e6_diag_metricas.csv')
K = M.replica.nunique()
orac = []
for s in ESC5:
    for r in sorted(M.replica.unique()):
        y = simular_y(P[s].values, 1000 + r, ESCENARIOS.index(s))
        a = {k: roc_auc_score(y[msk], P[s].values[msk]) for k, msk in [('entren', tr), ('val', va), ('prueba', te)]}
        f, t, _ = roc_curve(y[te], P[s].values[te])
        orac.append(dict(escenario=s, replica=r, auc_entren=a['entren'], auc_val=a['val'], auc_prueba=a['prueba'],
                         ks_prueba=float(np.max(t - f))))
O = pd.DataFrame(orac).groupby('escenario').mean()
g = M.groupby(['escenario', 'modelo']).mean(numeric_only=True)
lin = ['\\begin{tabular}{l l r r r r r}', '\\toprule',
       '& & \\multicolumn{3}{c}{\\textbf{AUC}} & \\multicolumn{2}{c}{\\textbf{2024Q3}} \\\\',
       '\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}',
       '\\textbf{Escenario} & \\textbf{Modelo} & \\textbf{Entren.} & \\textbf{2024Q2} & \\textbf{2024Q3} & '
       '\\textbf{Gini} & \\textbf{KS} \\\\', '\\midrule']
for s in ESC5:
    for k, m in enumerate(MOD):
        x = g.loc[(s, m)]
        lin.append(f'{ET[s] if k == 0 else ""} & {MET[m]} & {num(x.auc_entren, 3)} & {num(x.auc_val, 3)} & '
                   f'{num(x.auc_prueba, 3)} & {num(x.gini_prueba, 3)} & {num(x.ks_prueba, 3)} \\\\')
    o = O.loc[s]
    lin.append(f' & \\textit{{Modelo ideal ($p$)}} & \\textit{{{num(o.auc_entren, 3)}}} & \\textit{{{num(o.auc_val, 3)}}} & '
               f'\\textit{{{num(o.auc_prueba, 3)}}} & \\textit{{{num(2 * o.auc_prueba - 1, 3)}}} & '
               f'\\textit{{{num(o.ks_prueba, 3)}}} \\\\')
    if s != ESC5[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_e6_discriminacion.tex', lin)

# ======================================================================== 2. calibracion por cosecha (C2)
lin = ['\\begin{tabular}{l l r r r r r r}', '\\toprule',
       '& & \\multicolumn{2}{c}{\\textbf{2024Q2}} & \\multicolumn{4}{c}{\\textbf{2024Q3}} \\\\',
       '\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}',
       '\\textbf{Escenario} & \\textbf{Modelo} & \\textbf{Intercepto} & \\textbf{Pendiente} & \\textbf{Intercepto} & '
       '\\textbf{Pendiente} & \\textbf{Brier} & \\textbf{Log-loss} \\\\', '\\midrule']
for s in ESC5:
    for k, m in enumerate(MOD):
        x = g.loc[(s, m)]
        lin.append(f'{ET[s] if k == 0 else ""} & {MET[m]} & {num(x.intercepto_pend1_val, 3)} & {num(x.pendiente_val, 2)} & '
                   f'{num(x.intercepto_pend1_prueba, 3)} & {num(x.pendiente_prueba, 2)} & {num(x.brier_prueba, 4)} & '
                   f'{num(x.logloss_prueba, 4)} \\\\')
    if s != ESC5[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_e6_calibracion_cosecha.tex', lin)

# ======================================================================== 3. ROC (C1)
R = pd.read_csv(D / 'v3_e6_diag_roc.csv')
paneles = [('M2_p05', 'validacion', 'M2, 5 %: validación (2024Q2)'), ('M2_p05', 'prueba', 'M2, 5 %: prueba (2024Q3)'),
           ('M3_p05', 'prueba', 'M3, 5 %: prueba (2024Q3)')]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
for ax, (s, pa, tit) in zip(axs, paneles):
    ax.plot([0, 1], [0, 1], color='grey', lw=0.8, ls='--')
    for m in MOD:
        x = R[(R.escenario == s) & (R.particion == pa) & (R.modelo == m)]
        auc = g.loc[(s, m), 'auc_val' if pa == 'validacion' else 'auc_prueba']
        ax.plot(x.fpr, x.tpr, color=COLOR[m], lw=1.3, label=f'{MET[m]} ({num(auc, 3)})')
    ax.set_title(tit)
    ax.set_xlabel('Tasa de falsos positivos')
    ax.xaxis.set_major_formatter(coma)
    ax.yaxis.set_major_formatter(coma)
    ax.legend(frameon=False, fontsize=7.5, loc='lower right', title='AUC medio', title_fontsize=7.5)
axs[0].set_ylabel('Tasa de verdaderos positivos')
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_e6_roc.png', dpi=200, bbox_inches='tight', facecolor='white')

# ======================================================================== 4. PSI por cosecha (C4)
C = pd.read_csv(D / 'v3_e6_diag_cosechas.csv')
gc = C.groupby(['escenario', 'cosecha', 'modelo']).mean(numeric_only=True)
PET = {'2024Q2': 'Valid.', '2024Q3': 'Prueba'}
s = 'M2_p05'
lin = ['\\begin{tabular}{l l r r r r r r r}', '\\toprule',
       '& & & \\textbf{Frec.} & \\textbf{PD} & \\multicolumn{4}{c}{\\textbf{PSI del puntaje}} \\\\',
       '\\cmidrule(lr){6-9}',
       '\\textbf{Cosecha} & \\textbf{Partición} & \\textbf{$p$ media} & \\textbf{simulada} & '
       '\\textbf{XGB} & ' + ' & '.join(f'\\textbf{{{MCORTO[m]}}}' for m in MOD) + ' \\\\', '\\midrule']
for c in COS:
    x = gc.loc[(s, c)]
    lin.append(f'{c} & {PET.get(c, "Entren.")} & {num(100 * x.loc["xgb", "media_p"], 2)}\\,\\% & '
               f'{num(100 * x.loc["xgb", "media_y"], 2)}\\,\\% & {num(100 * x.loc["xgb", "media_ph"], 2)}\\,\\% & ' +
               ' & '.join(num(x.loc[m, 'psi'], 3) for m in MOD) + ' \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_e6_psi_cosecha.tex', lin)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, s in zip(axs, ESC5):
    ax.axhspan(0.10, 0.25, color='#f2c14e', alpha=0.15, lw=0)
    ax.axvspan(4.5, 6.5, color='#c44e52', alpha=0.06, lw=0)
    for m in MOD:
        ax.plot(range(7), [gc.loc[(s, c, m), 'psi'] for c in COS], 'o-', ms=3, color=COLOR[m], label=MET[m])
    ax.set_xticks(range(7), COS, rotation=45, fontsize=7.5)
    ax.set_title(ET[s].replace('\\,\\%', ' %'))
    ax.yaxis.set_major_formatter(coma)
axs[0].set_ylabel('PSI frente a entrenamiento')
axs[0].set_ylim(0, 0.12)
axs[0].legend(frameon=False, fontsize=7.5)
fig.text(0.5, -0.04, 'Banda amarilla: franja de alerta (0,10 a 0,25). Fondo rojo: cosechas de validación y prueba.',
         ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_e6_psi.png', dpi=200, bbox_inches='tight', facecolor='white')

# ======================================================================== 5. importancia (C5)
I = pd.read_csv(D / 'v3_e6_diag_importancia.csv')
GEN = {'log_valor', 'plazo', 'nuevo', 'tipo_productor', 'tipo_cartera', 'cadena'}
NV = {'log_valor': 'Valor del crédito', 'plazo': 'Plazo', 'cuotas': 'Cuotas de interés',
      'puntos_adicionales': 'Puntos adicionales', 'indicador_lec': 'LEC', 'nuevo': 'Productor nuevo',
      'tipo_cartera': 'Tipo de cartera', 'tipo_productor': 'Tipo de productor',
      'periodicidad_tasa_indexacion': 'Periodicidad de indexación', 'cadena': 'Cadena', 'eslabon_cadena': 'Eslabón',
      'cod_destino': 'Destino', 'codigo_dane_depto': 'Departamento'}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
orden = (I[I.escenario == 'M2_p05'].groupby('variable').caida_auc.mean().sort_values().index.tolist())
yy = np.arange(len(orden))
for ax, s in zip(axs, ['M2_p05', 'M3_p05']):
    for j, m in enumerate(MOD):
        v = I[(I.escenario == s) & (I.modelo == m)].set_index('variable').caida_auc.reindex(orden)
        ax.barh(yy + (j - 1.5) * 0.2, 100 * v.values, height=0.2, color=COLOR[m], label=MET[m])
    ax.axvline(0, color='black', lw=0.6)
    ax.set_title(ET[s].replace('\\,\\%', ' %'))
    ax.set_xlabel('Caída del AUC al permutar la variable (puntos)')
    ax.xaxis.set_major_formatter(coma)
axs[0].set_yticks(yy, [NV[v] + (' *' if v in GEN else '') for v in orden])
axs[1].legend(frameon=False, fontsize=8, loc='lower right')
fig.text(0.5, -0.03, '* Variable del generador. Réplica 1, cosecha de prueba (2024Q3), promedio de tres permutaciones.',
         ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_e6_importancia.png', dpi=200, bbox_inches='tight', facecolor='white')

# ======================================================================== 6. sensibilidad (C6)
S = pd.read_csv(D / 'v3_e6_sens_metricas.csv')
cs = S[S.modelo == 'constante'].set_index(['variante', 'replica']).error_recuperacion
S = S[S.modelo != 'constante'].copy()
S['rel'] = 100 * (1 - S.error_recuperacion.values / cs.reindex(pd.MultiIndex.from_arrays([S.variante, S.replica])).values)
F5 = pd.read_csv(D / 'v3_e5_metricas.csv')
cf = F5[F5.modelo == 'constante'].set_index(['escenario', 'replica']).error_recuperacion
F5 = F5[F5.modelo != 'constante'].copy()
F5['rel'] = 100 * (1 - F5.error_recuperacion.values / cf.reindex(pd.MultiIndex.from_arrays([F5.escenario, F5.replica])).values)
base = F5.groupby(['escenario', 'modelo']).rel.agg(['mean', 'std', 'count'])
sens = S.groupby(['variante', 'modelo']).rel.agg(['mean', 'std', 'count'])
VAR = [('nl25_auc72', 'No lineal 25\\,\\%', 0.25, 0.72), ('base', 'Base (50\\,\\%; AUC 0,72)', 0.50, 0.72),
       ('nl75_auc72', 'No lineal 75\\,\\%', 0.75, 0.72), ('nl50_auc65', 'AUC ideal 0,65', 0.50, 0.65),
       ('nl50_auc80', 'AUC ideal 0,80', 0.50, 0.80)]


def fila_sens(mec, v):
    if v == 'base':
        return base.loc[f'{mec}_p05']
    return sens.loc[f'{mec}_{v}']


lin = ['\\begin{tabular}{l l r r r r}', '\\toprule',
       '\\textbf{Mecanismo} & \\textbf{Variante del generador} & ' +
       ' & '.join(f'\\textbf{{{MCORTO[m]}}}' for m in MOD) + ' \\\\', '\\midrule']
for mec in ['M2', 'M3']:
    for k, (v, nom, _, _) in enumerate(VAR):
        x = fila_sens(mec, v)
        celdas = []
        for m in MOD:
            mu, mc = x.loc[m, 'mean'], x.loc[m, 'std'] / np.sqrt(x.loc[m, 'count'])
            celdas.append(f'{num(mu)} ({num(mc)})')
        lin.append(f'{mec if k == 0 else ""} & {nom} & ' + ' & '.join(celdas) + ' \\\\')
    if mec == 'M2':
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_e6_sensibilidad.tex', lin)

fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.2), sharey='row')
for i, mec in enumerate(['M2', 'M3']):
    for j, (eje, vs, xs, xl) in enumerate([('nl', ['nl25_auc72', 'base', 'nl75_auc72'], [25, 50, 75],
                                           'Parte no lineal del índice (%)'),
                                          ('auc', ['nl50_auc65', 'base', 'nl50_auc80'], [0.65, 0.72, 0.80],
                                           'AUC ideal')]):
        ax = axs[i, j]
        for m in MOD:
            mu = [fila_sens(mec, v).loc[m, 'mean'] for v in vs]
            ax.plot(xs, mu, 'o-', ms=4, color=COLOR[m], label=MET[m])
        ax.set_xticks(xs)
        ax.xaxis.set_major_formatter(coma)
        ax.yaxis.set_major_formatter(coma)
        ax.set_title(f'{mec}, 5 %')
        ax.set_xlabel(xl)
    axs[i, 0].set_ylabel('Porcentaje de recuperación (%)')
axs[0, 0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_e6_sensibilidad.png', dpi=200, bbox_inches='tight', facecolor='white')

# ======================================================================== 7. validacion temporal (C3)
T = pd.read_csv(D / 'v3_e6_temporal.csv')
DIS = {}
for c in ['2023Q4', '2024Q1', '2024Q2', '2024Q3']:
    it = COS.index(c)
    DIS[('backtesting', c)] = (COS[:it - 1], c)
for d in [2, 3, 4, 5]:
    DIS[('distancia', f'{d} trimestres')] = (COS[:COS.index('2024Q3') - d], '2024Q3')
ref = {}
for s in ESC5:
    p = P[s].values
    for r in sorted(T.replica.unique()):
        y = simular_y(p, 1000 + r, ESCENARIOS.index(s))
        u = np.random.default_rng(4242 + r).random(len(p))
        for (dn, c), (ctr, cte) in DIS.items():
            mtr, mte = np.isin(cos, ctr), cos == cte
            ref[(dn, c, s, r)] = np.mean((y[mtr].mean() - p[mte]) ** 2)
        ref[('aleatoria', 'aleatoria', s, r)] = np.mean((y[u < 0.75].mean() - p[u >= 0.875]) ** 2)
T['rel'] = 100 * (1 - T.error_recuperacion / [ref[k] for k in zip(T.diseno, T.corte, T.escenario, T.replica)])
gt = T.groupby(['diseno', 'corte', 'escenario', 'modelo']).agg(rel=('rel', 'mean'), auc=('auc', 'mean'),
                                                               n=('n_entren', 'first'), R=('replica', 'nunique'))
print('Replicas por celda de la validacion temporal:', gt.R.min(), '-', gt.R.max())


def tabla_temporal(nombre, filas, col1):
    lin = ['\\begin{tabular}{l l r r r r r r r r r}', '\\toprule']
    lin += cabecera_modelos(['Escenario', col1, 'Entren.'], ['Porcentaje de recuperación', 'AUC'])
    lin.append('\\midrule')
    for s in ESC5:
        for k, (dn, c, et) in enumerate(filas):
            x = gt.loc[(dn, c, s)]
            lin.append(f'{ET[s] if k == 0 else ""} & {et} & {num(x.n.iloc[0], 0)} & ' +
                       ' & '.join(num(x.loc[m, 'rel']) for m in MOD) + ' & ' +
                       ' & '.join(num(x.loc[m, 'auc'], 3) for m in MOD) + ' \\\\')
        if s != ESC5[-1]:
            lin.append('\\midrule')
    lin += ['\\bottomrule', '\\end{tabular}']
    guardar(nombre, lin)


tabla_temporal('tab_e6_backtesting.tex', [('backtesting', c, c) for c in ['2023Q4', '2024Q1', '2024Q2', '2024Q3']],
               'Prueba')
tabla_temporal('tab_e6_distancia.tex', [('backtesting', '2024Q3', '1')] +
               [('distancia', f'{d} trimestres', str(d)) for d in [2, 3, 4, 5]], 'Distancia')
tabla_temporal('tab_e6_aleatoria.tex', [('backtesting', '2024Q3', 'Temporal'), ('aleatoria', 'aleatoria', 'Aleatoria')],
               'Partición')

# ======================================================================== resumen en consola
pd.set_option('display.width', 200)
print('\nDiscriminación (media de', K, 'réplicas):')
print(g[['auc_entren', 'auc_val', 'auc_prueba', 'gini_prueba', 'ks_prueba', 'psi_entren_prueba']].round(3).to_string())
print('\nModelo ideal:\n', O.round(3).to_string())
print('\nCalibración:')
print(g[['intercepto_pend1_val', 'pendiente_val', 'intercepto_pend1_prueba', 'pendiente_prueba']].round(3).to_string())
print('\nPSI por cosecha (máximo por escenario y modelo):')
print(C.groupby(['escenario', 'modelo']).psi.max().unstack().round(3).to_string())
print('\nSensibilidad:\n', sens['mean'].unstack().round(1).to_string())
print('\nTemporal (porcentaje de recuperación):\n', gt.rel.unstack().round(1).to_string())
print('\nTemporal (AUC):\n', gt.auc.unstack().round(3).to_string())
print('\nImportancia (caída del AUC x 100, M2 y M3 al 5 %):')
print((100 * I[I.escenario.isin(['M2_p05', 'M3_p05'])].pivot_table(index='variable', columns=['escenario', 'modelo'],
                                                                     values='caida_auc')).round(2).to_string())
print('\nListo: 7 tablas en resultados/tablas y 4 figuras fig_e6_*.png')

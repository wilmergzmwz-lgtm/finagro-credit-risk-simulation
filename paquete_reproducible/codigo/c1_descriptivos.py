# -*- coding: utf-8 -*-
"""
Tablas y figuras descriptivas del documento (no requieren entrenar modelos).
============================================================================
  tab_cosechas.tex         creditos por cosecha y particion
  tab_caracterizacion.tex  composicion de la poblacion por particion
  tab_p_segmentos.tex      probabilidad verdadera media por particion y segmento (escenarios al 5 %)
  tab_piloto.tex           Brier de validacion por configuracion en el piloto (relativo a la mejor)
  tab_ganancia.tex         concentracion de eventos por decil: captura acumulada y lift
  fig_p_distribucion.png   distribucion de la probabilidad verdadera en prueba
  tab_psi_variables.tex    PSI de cada covariable de entrenamiento a validacion y prueba
  tab_descriptivos_num.tex media y percentiles de las variables numericas por particion
  fig_ganancia.png         curvas de ganancia acumulada
  fig_composicion_mensual.png  composicion mensual de la cartera (cambio entre cosechas)
Salidas en resultados/tablas/ (tablas) y en la carpeta del proyecto (figuras).
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from configuracion import DATOS as D, FIGURAS, TABLAS as OUT
coma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
ESC = ['M1_p05', 'M1_p10', 'M2_p05', 'M2_p10', 'M3_p05', 'M3_p10']
ET = {e: f'{e[:2]}, {int(e[-2:])}\\,\\%' for e in ESC}
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
MET = {'glm_lineal': 'GLM lineal', 'glm_flexible': 'GLM flexible', 'rf': 'Random Forest', 'xgb': 'XGBoost'}
COLOR = {'glm_lineal': '#4c72b0', 'glm_flexible': '#55a868', 'rf': '#c44e52', 'xgb': '#8172b2'}
PART = ['entrenamiento', 'validacion', 'prueba']
PET = {'entrenamiento': 'Entrenamiento', 'validacion': 'Validación', 'prueba': 'Prueba'}


def num(x, dec=1):
    s = f'{x:,.{dec}f}'.replace(',', '\u2009').replace('.', ',').replace('\u2009', '\\,')
    return s.replace('-', '$-$') if s.startswith('-') else s


def guardar(nombre, lin):
    (OUT / nombre).write_text('\n'.join(lin), encoding='utf-8')


B = pd.read_parquet(D / 'v3_e3_base.parquet')
P = pd.read_parquet(D / 'v3_e4_p.parquet')
B = B.merge(P.drop(columns='particion'), on='id_credito')

# ---------------------------------------------------------------- cosechas
c = B.groupby(['cosecha', 'particion']).size().reset_index(name='n')
lin = ['\\begin{tabular}{l l r}', '\\toprule', '\\textbf{Cosecha} & \\textbf{Partición} & \\textbf{Créditos} \\\\',
       '\\midrule']
for _, r in c.iterrows():
    lin.append(f'{r.cosecha} & {PET[r.particion]} & {num(r.n, 0)} \\\\')
lin += ['\\midrule', f'\\textbf{{Total}} & & \\textbf{{{num(len(B), 0)}}} \\\\', '\\bottomrule', '\\end{tabular}']
guardar('tab_cosechas.tex', lin)

# ---------------------------------------------------------------- caracterizacion
top = B.cadena.value_counts().index[:5]
filas = [('Créditos', lambda x: num(len(x), 0)),
         ('Redescuento (\\%)', lambda x: num(100 * (x.tipo_cartera == 'Redescuento').mean())),
         ('Sustitutiva (\\%)', lambda x: num(100 * (x.tipo_cartera == 'Sustitutiva').mean())),
         ('Pequeño productor (\\%)', lambda x: num(100 * (x.tipo_productor == 'Pequeño').mean())),
         ('Mediano productor (\\%)', lambda x: num(100 * (x.tipo_productor == 'Mediano').mean())),
         ('Productor nuevo (\\%)', lambda x: num(100 * x.nuevo.mean())),
         ('Con LEC (\\%)', lambda x: num(100 * x.indicador_lec.mean())),
         ('Plazo: mediana (meses)', lambda x: num(x.plazo.median(), 0)),
         ('Plazo mayor de 84 meses (\\%)', lambda x: num(100 * (x.plazo > 84).mean())),
         ('Valor: mediana (millones)', lambda x: num(x.valor_credito.median() / 1e6)),
         ('Puntos adicionales: mediana', lambda x: num(x.puntos_adicionales.median()))]
NOMBRE_CADENA = {'Platano': 'Plátano', 'Ganaderia Leche': 'Ganadería de leche', 'Ganado DP': 'Ganado de doble propósito',
                 'Cafe': 'Café', 'Unidad Campesina': 'Unidad campesina'}
filas += [(f'Cadena: {NOMBRE_CADENA.get(c, c)} (\\%)', (lambda cc: (lambda x: num(100 * (x.cadena == cc).mean())))(c))
          for c in top]
lin = ['\\begin{tabular}{l r r r}', '\\toprule',
       '\\textbf{Característica} & \\textbf{Entrenamiento} & \\textbf{Validación} & \\textbf{Prueba} \\\\',
       '& \\textbf{2023Q1--2024Q1} & \\textbf{2024Q2} & \\textbf{2024Q3} \\\\', '\\midrule']
for nombre, f in filas:
    lin.append(nombre + ' & ' + ' & '.join(f(B[B.particion == pa]) for pa in PART) + ' \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_caracterizacion.tex', lin)

# ---------------------------------------------------------------- p por segmento
segs = [('Partición: entrenamiento', B.particion == 'entrenamiento'), ('Partición: validación', B.particion == 'validacion'),
        ('Partición: prueba', B.particion == 'prueba'), ('Productor nuevo', B.nuevo == 1), ('Productor no nuevo', B.nuevo == 0),
        ('Pequeño productor', B.tipo_productor == 'Pequeño'), ('Mediano o grande', B.tipo_productor != 'Pequeño'),
        ('Plazo de 84 meses o menos', B.plazo <= 84), ('Plazo mayor de 84 meses', B.plazo > 84),
        ('Cartera sustitutiva', B.tipo_cartera == 'Sustitutiva')]
lin = ['\\begin{tabular}{l r r r r}', '\\toprule',
       '\\textbf{Segmento} & \\textbf{Créditos} & \\textbf{M1} & \\textbf{M2} & \\textbf{M3} \\\\', '\\midrule']
for nombre, msk in segs:
    x = B[msk]
    lin.append(f'{nombre} & {num(len(x), 0)} & ' + ' & '.join(f'{num(100 * x[f"{m}_p05"].mean(), 2)}\\,\\%'
                                                              for m in ['M1', 'M2', 'M3']) + ' \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_p_segmentos.tex', lin)

# ---------------------------------------------------------------- piloto
V = pd.read_csv(D / 'v3_e4_piloto_validacion.csv')
g = V.groupby(['escenario', 'modelo', 'cfg']).brier_val.mean().reset_index()
g['rel'] = g.groupby(['escenario', 'modelo']).brier_val.transform(lambda s: 100 * (s / s.min() - 1))
cong = json.load(open(D / 'v3_e4_config_congelada.json'))['configuraciones']
g['elegida'] = [json.loads(c) == cong[f'{e}|{m}'] for e, m, c in zip(g.escenario, g.modelo, g.cfg)]
resumen = g.groupby(['modelo', 'cfg']).agg(rel_media=('rel', 'mean'), rel_max=('rel', 'max'),
                                          veces=('elegida', 'sum')).reset_index()


def cfg_txt(m, c):
    c = json.loads(c)
    if m == 'glm_lineal':
        return f'$C = {num(c["C"], 2)}$'
    if m == 'glm_flexible':
        return f'{c["n_knots"]} nodos; $C = {num(c["C"], 1)}$'
    if m == 'rf':
        mf = 'raíz' if c['max_features'] == 'sqrt' else '30\\,\\%'
        return f'variables: {mf}; hoja: {c["min_samples_leaf"]}'
    return f'profundidad {c["max_depth"]}'


lin = ['\\begin{tabular}{l l r r r}', '\\toprule',
       '\\textbf{Modelo} & \\textbf{Configuración} & \\textbf{Brier: exceso medio} & \\textbf{Exceso máximo} & '
       '\\textbf{Escenarios} \\\\', '& & \\textbf{sobre la mejor (\\%)} & \\textbf{(\\%)} & \\textbf{en que gana} \\\\',
       '\\midrule']
for m in MOD:
    x = resumen[resumen.modelo == m]
    for k, (_, r) in enumerate(x.iterrows()):
        lin.append(f'{MET[m] if k == 0 else ""} & {cfg_txt(m, r.cfg)} & {num(r.rel_media, 2)} & {num(r.rel_max, 2)} & '
                   f'{int(r.veces)} \\\\')
    if m != MOD[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_piloto.tex', lin)

# ---------------------------------------------------------------- ganancia por decil
C = pd.read_csv(D / 'v3_e5_calibracion.csv')
C['eventos'] = C.creditos * C.media_y
C = C.sort_values(['escenario', 'replica', 'modelo', 'decil'], ascending=[True, True, True, False])
C['acum'] = C.groupby(['escenario', 'replica', 'modelo']).eventos.cumsum() / \
    C.groupby(['escenario', 'replica', 'modelo']).eventos.transform('sum')
C['rango'] = 10 - C.decil                        # 1 = decil de mayor riesgo
gan = C.groupby(['escenario', 'modelo', 'rango']).acum.mean().unstack()
lift = C[C.rango == 1].groupby(['escenario', 'modelo']).apply(
    lambda x: (x.media_y.mean()) / 1, include_groups=False)
tasa = C.groupby(['escenario', 'replica', 'modelo']).apply(lambda x: x.eventos.sum() / x.creditos.sum(),
                                                         include_groups=False).groupby(['escenario', 'modelo']).mean()
lin = ['\\begin{tabular}{l l r r r r}', '\\toprule',
       '& & \\multicolumn{3}{c}{\\textbf{Captura acumulada de eventos}} & \\\\', '\\cmidrule(lr){3-5}',
       '\\textbf{Escenario} & \\textbf{Modelo} & \\textbf{10\\,\\%} & \\textbf{20\\,\\%} & \\textbf{30\\,\\%} & '
       '\\textbf{\\textit{Lift} decil 1} \\\\', '\\midrule']
for s in ESC:
    for k, m in enumerate(MOD):
        gm = gan.loc[(s, m)]
        lf = lift.loc[(s, m)] / tasa.loc[(s, m)]
        lin.append(f'{ET[s] if k == 0 else ""} & {MET[m]} & {num(100 * gm[1])}\\,\\% & {num(100 * gm[2])}\\,\\% & '
                   f'{num(100 * gm[3])}\\,\\% & {num(lf, 2)} \\\\')
    if s != ESC[-1]:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_ganancia.tex', lin)

# ---------------------------------------------------------------- p por cosecha
lin = ['\\begin{tabular}{l l r r r r r r r}', '\\toprule',
       '& & & \\multicolumn{3}{c}{\\textbf{Frecuencia del 5\\,\\%}} & \\multicolumn{3}{c}{\\textbf{Frecuencia del 10\\,\\%}} \\\\',
       '\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}',
       '\\textbf{Cosecha} & \\textbf{Partición} & \\textbf{Créditos} & \\textbf{M1} & \\textbf{M2} & \\textbf{M3} & '
       '\\textbf{M1} & \\textbf{M2} & \\textbf{M3} \\\\', '\\midrule']
for (cos, pa), x in B.groupby(['cosecha', 'particion']):
    lin.append(f'{cos} & {PET[pa]} & {num(len(x), 0)} & ' + ' & '.join(f'{num(100 * x[e].mean(), 2)}'
                                                                        for e in ['M1_p05', 'M2_p05', 'M3_p05', 'M1_p10',
                                                                                  'M2_p10', 'M3_p10']) + ' \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_p_cosecha.tex', lin)

# ---------------------------------------------------------------- PSI por variable
def psi_var(ref, act, continua):
    if continua:
        cortes = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        cortes[0], cortes[-1] = -np.inf, np.inf
        a = np.histogram(ref, cortes)[0] / len(ref)
        b = np.histogram(act, cortes)[0] / len(act)
    else:
        cats = ref.value_counts(normalize=True)
        a = cats.values
        b = act.value_counts(normalize=True).reindex(cats.index, fill_value=0).values
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(np.sum((b - a) * np.log(b / a)))


VARS = [('valor_credito', True, 'Valor del crédito'), ('plazo', True, 'Plazo'), ('cuotas', True, 'Cuotas de interés'),
        ('puntos_adicionales', True, 'Puntos adicionales'), ('indicador_lec', False, 'LEC'),
        ('nuevo', False, 'Productor nuevo'), ('tipo_cartera', False, 'Tipo de cartera'),
        ('tipo_productor', False, 'Tipo de productor'), ('periodicidad_tasa_indexacion', False, 'Periodicidad de indexación'),
        ('cadena', False, 'Cadena'), ('eslabon_cadena', False, 'Eslabón'), ('cod_destino', False, 'Destino'),
        ('codigo_dane_depto', False, 'Departamento')]
ref = B[B.particion == 'entrenamiento']
lin = ['\\begin{tabular}{l r r}', '\\toprule',
       '\\textbf{Variable} & \\textbf{Validación (2024Q2)} & \\textbf{Prueba (2024Q3)} \\\\', '\\midrule']
psis = []
for v, cont, nom in VARS:
    pv = psi_var(ref[v], B.loc[B.particion == 'validacion', v], cont)
    pt = psi_var(ref[v], B.loc[B.particion == 'prueba', v], cont)
    psis.append((nom, pv, pt))
for nom, pv, pt in sorted(psis, key=lambda z: -z[2]):
    lin.append(f'{nom} & {num(pv, 3)} & {num(pt, 3)} \\\\')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_psi_variables.tex', lin)
print('PSI por variable:', [(n, round(a, 3), round(b, 3)) for n, a, b in sorted(psis, key=lambda z: -z[2])])

# ---------------------------------------------------------------- figuras
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
te = B[B.particion == 'prueba']
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, m in zip(axs, ['M1', 'M2', 'M3']):
    v = 100 * te[f'{m}_p05']
    ax.hist(v.clip(upper=40), bins=80, color='#4c72b0', alpha=0.85)
    ax.axvline(v.mean(), color='black', lw=1, ls='--')
    ax.set_title(f'{m} (frecuencia del 5 %)')
    ax.set_xlabel('Probabilidad verdadera (%)')
    ax.xaxis.set_major_formatter(coma)
axs[0].set_ylabel('Créditos de prueba')
fig.text(0.5, -0.03, 'Línea punteada: media. Valores mayores de 40 % agrupados en el extremo derecho.',
         ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_p_distribucion.png', dpi=200, bbox_inches='tight', facecolor='white')

fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, s in zip(axs, ['M1_p05', 'M2_p05', 'M3_p05']):
    ax.plot([0, 100], [0, 100], color='grey', lw=0.8, ls='--')
    for m in MOD:
        gm = gan.loc[(s, m)]
        ax.plot([0] + [10 * k for k in range(1, 11)], [0] + [100 * gm[k] for k in range(1, 11)], 'o-', ms=3,
                color=COLOR[m], label=MET[m])
    ax.set_title(ET[s].replace('\\,\\%', ' %'))
    ax.set_xlabel('Créditos ordenados por PD estimada (%)')
    ax.xaxis.set_major_formatter(coma)
axs[0].set_ylabel('Eventos capturados (%)')
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_ganancia.png', dpi=200, bbox_inches='tight', facecolor='white')
# cascada de la poblacion (Figura 6.1 de la version revisada)
flujo = pd.read_csv(D / 'v3_e3_flujo.csv')
etapas = [('Desembolsos\n2023T1-2024T4', 928515), ('Período\n2023-01 a 2024-09', 835085),
          ('Sin normalización', 835085 - 85023), ('Sin cadenas\nno agropecuarias', 835085 - 85023 - 114187),
          ('Plazo mayor\nde 24 meses', 835085 - 85023 - 114187 - 227172), ('Población\nde estudio', 408667)]
fig, ax = plt.subplots(figsize=(10, 3.8))
vals = [v for _, v in etapas]
ax.bar(range(len(etapas)), vals, color=['#9aa5b1'] * 5 + ['#4c72b0'])
for i, v in enumerate(vals):
    ax.text(i, v + 12000, f'{v:,}'.replace(',', ' '), ha='center', fontsize=8)
ax.set_xticks(range(len(etapas)), [e for e, _ in etapas], fontsize=8)
ax.set_ylabel('Créditos')
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f} mil'))
fig.text(0.5, -0.04, 'Se excluyen además 36 créditos por calidad de covariables.', ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_cascada_v3.png', dpi=200, bbox_inches='tight', facecolor='white')

# linea de tiempo de cosechas y particiones (Figura 6.2 de la version revisada)
cos = sorted(B.cosecha.unique())
colp = {'entrenamiento': '#4c72b0', 'validacion': '#dd8452', 'prueba': '#c44e52'}
fig, ax = plt.subplots(figsize=(10, 2.6))
for i, c in enumerate(cos):
    pa = B.loc[B.cosecha == c, 'particion'].iloc[0]
    n = (B.cosecha == c).sum()
    ax.barh(0, 1, left=i, color=colp[pa], edgecolor='white')
    ax.text(i + 0.5, 0, f'{c}\n{n:,}'.replace(',', ' '), ha='center', va='center', color='white', fontsize=8)
for pa, nom in [('entrenamiento', 'Entrenamiento: ajuste de modelos e intercepto del generador'),
                ('validacion', 'Validación: hiperparámetros y parada temprana'),
                ('prueba', 'Prueba: evaluación (nunca se usa para decidir)')]:
    ax.barh(-10, 0, color=colp[pa], label=nom)
ax.set_ylim(-0.6, 0.6)
ax.set_xlim(0, len(cos))
ax.axis('off')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=1, frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_linea_tiempo_v3.png', dpi=200, bbox_inches='tight', facecolor='white')
# ---------------------------------------------------------------- descriptivos de las variables numericas
NUM = [('valor_credito', 'Valor del crédito (millones)', 1e6, 1), ('plazo', 'Plazo (meses)', 1, 0),
       ('cuotas', 'Cuotas de interés', 1, 0), ('puntos_adicionales', 'Puntos adicionales', 1, 1)]
lin = ['\\begin{tabular}{l l r r r r r r}', '\\toprule',
       '\\textbf{Variable} & \\textbf{Partición} & \\textbf{Media} & \\textbf{P5} & \\textbf{P25} & \\textbf{Mediana} & '
       '\\textbf{P75} & \\textbf{P95} \\\\', '\\midrule']
for k, (v, nom, esc, dec) in enumerate(NUM):
    for j, pa in enumerate(PART):
        s = B.loc[B.particion == pa, v] / esc
        q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values
        lin.append(f'{nom if j == 0 else ""} & {PET[pa]} & {num(s.mean(), 1)} & ' +
                   ' & '.join(num(x, dec) for x in q) + ' \\\\')
    if k < len(NUM) - 1:
        lin.append('\\midrule')
lin += ['\\bottomrule', '\\end{tabular}']
guardar('tab_descriptivos_num.tex', lin)

# composicion mensual de la cartera
M = B.assign(mes=B.fecha_credito.dt.to_period('M').dt.to_timestamp()).groupby('mes').agg(
    creditos=('id_credito', 'size'), nuevo=('nuevo', 'mean'), lec=('indicador_lec', 'mean'),
    sustit=('tipo_cartera', lambda s: (s == 'Sustitutiva').mean()), plazo=('plazo', 'median'),
    valor=('valor_credito', lambda s: s.median() / 1e6), puntos=('puntos_adicionales', 'median'))
inicio = {pa: B.loc[B.particion == pa, 'fecha_credito'].min().to_period('M').to_timestamp() for pa in PART}
paneles = [('creditos', 'Créditos desembolsados (miles)', 1e-3), ('nuevo', 'Productor nuevo (%)', 100),
           ('lec', 'Con LEC (%)', 100), ('sustit', 'Cartera sustitutiva (%)', 100),
           ('plazo', 'Plazo mediano (meses)', 1), ('valor', 'Valor mediano (millones)', 1),
           ('puntos', 'Puntos adicionales: mediana', 1)]
fig, axs = plt.subplots(2, 4, figsize=(10, 5.4), sharex=True)
for ax, (c, tit, f) in zip(axs.flat, paneles):
    ax.axvspan(inicio['validacion'] - pd.Timedelta(days=15), M.index.max() + pd.Timedelta(days=15),
               color='#dd8452', alpha=0.10, lw=0)
    ax.axvspan(inicio['prueba'] - pd.Timedelta(days=15), M.index.max() + pd.Timedelta(days=15),
               color='#c44e52', alpha=0.12, lw=0)
    ax.plot(M.index, f * M[c], 'o-', ms=2.5, color='#4c72b0')
    ax.set_title(tit, fontsize=10)
    ax.yaxis.set_major_formatter(coma)
    ax.tick_params(axis='y', labelsize=8.5)
    ax.tick_params(axis='x', rotation=90, labelsize=8.5)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%Y-%m'))
axs.flat[-1].axis('off')
axs.flat[-1].text(0.05, 0.5, 'Fondo blanco: entrenamiento\n(2023Q1–2024Q1)\nFondo naranja: validación (2024Q2)\n'
                  'Fondo rojo: prueba (2024Q3)', fontsize=9.5, va='center', transform=axs.flat[-1].transAxes)
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_composicion_mensual.png', dpi=200, bbox_inches='tight', facecolor='white')

print('Listo: tablas en resultados/tablas y figuras fig_p_distribucion.png, fig_ganancia.png, fig_cascada_v3.png, '
      'fig_linea_tiempo_v3.png, fig_composicion_mensual.png')
print(resumen.round(2).to_string(index=False))

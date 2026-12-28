# -*- coding: utf-8 -*-
"""
B6. Analisis de las replicas (protocolo E2, secciones 5 y 6).
=========================================================================
Lee las metricas por escenario, replica y modelo y produce:
  - tabla principal: media, desviacion entre replicas y error Monte Carlo (MCSE = DE / raiz(R))
    de cada medida, por escenario y modelo; error de recuperacion relativo a la referencia
    constante (1 - ER_modelo / ER_constante);
  - diferencias emparejadas por replica para los pares principales, con media, DE, MCSE,
    porcentaje de replicas en que gana cada modelo y lectura segun la regla del protocolo:
    "clara" si |media| supera el margen practico (AUC: 0,01; error de recuperacion: 2 puntos de
    la escala de la referencia constante, |dER| > 0,02 x ER_constante) y ademas |media| > 2 MCSE;
  - regla de precision: indica si algun MCSE de una diferencia principal supera la cuarta parte
    de su margen (en ese caso se amplia a 200 replicas);
  - figuras de recuperacion, diferencias y calibracion (coma decimal).
Uso:  python b6_analisis.py            (replicas finales: datos/v3_e5_metricas.csv)
      python b6_analisis.py piloto     (prueba del codigo con datos/v3_e4_piloto_prueba.csv)
Salidas: datos/v3_e5_tabla_principal{_piloto}.csv, datos/v3_e5_diferencias{_piloto}.csv,
         datos/v3_e5_precision{_piloto}.csv, fig_e5_recuperacion{_piloto}.png,
         fig_e5_diferencias{_piloto}.png, fig_e5_calibracion{_piloto}.png
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from configuracion import DATOS as D, FIGURAS
PILOTO = len(sys.argv) > 1 and sys.argv[1] == 'piloto'
SUF = '_piloto' if PILOTO else ''
ESC = ['M1_p05', 'M1_p10', 'M2_p05', 'M2_p10', 'M3_p05', 'M3_p10']
ESC_ET = {'M1_p05': 'M1, 5 %', 'M1_p10': 'M1, 10 %', 'M2_p05': 'M2, 5 %', 'M2_p10': 'M2, 10 %',
          'M3_p05': 'M3, 5 %', 'M3_p10': 'M3, 10 %'}
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
MOD_ET = {'glm_lineal': 'GLM lineal', 'glm_flexible': 'GLM flexible', 'rf': 'Random Forest', 'xgb': 'XGBoost',
          'constante': 'Constante'}
COLOR = {'glm_lineal': '#4c72b0', 'glm_flexible': '#55a868', 'rf': '#c44e52', 'xgb': '#8172b2'}
PARES = [('glm_flexible', 'glm_lineal'), ('rf', 'glm_flexible'), ('xgb', 'glm_flexible'), ('xgb', 'rf')]
MEDIDAS = ['error_recuperacion', 'brier', 'logloss', 'intercepto_pend1', 'intercepto', 'pendiente', 'auc',
           'captura10', 'media_ph', 'media_y', 'media_p', 'segundos']
coma = FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))

# ---------------------------------------------------------------- carga
if PILOTO:
    M = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else D / 'v3_e4_piloto_prueba.csv')
    M = M.rename(columns={c: c[:-7] for c in M.columns if c.endswith('_prueba')})
else:
    M = pd.read_csv(D / 'v3_e5_metricas.csv')
fallos = M[M.get('error', pd.Series('', index=M.index)).fillna('').astype(str) != ''] if 'error' in M else M.iloc[:0]
M = M[~M.index.isin(fallos.index)]
R = M.groupby('escenario').replica.nunique()
print('Replicas por escenario:', R.to_dict(), '| fallos registrados:', len(fallos))

# ---------------------------------------------------------------- tabla principal
if 'constante' in set(M.modelo):
    erc = M[M.modelo == 'constante'].set_index(['escenario', 'replica']).error_recuperacion
    M['er_relativo'] = 1 - M.error_recuperacion / M.set_index(['escenario', 'replica']).index.map(erc).values
    MEDIDAS.insert(1, 'er_relativo')
filas = []
for (s, m), x in M.groupby(['escenario', 'modelo']):
    f = dict(escenario=s, modelo=m, replicas=len(x))
    for med in MEDIDAS:
        if med in x:
            v = x[med].astype(float)
            f[f'{med}_media'] = v.mean()
            f[f'{med}_de'] = v.std(ddof=1)
            f[f'{med}_mcse'] = v.std(ddof=1) / np.sqrt(len(v))
    filas.append(f)
T = pd.DataFrame(filas)
T['orden'] = T.escenario.map({e: i for i, e in enumerate(ESC)}) * 10 + T.modelo.map(
    {m: i for i, m in enumerate(MOD + ['constante'])})
T = T.sort_values('orden').drop(columns='orden')
T.to_csv(D / f'v3_e5_tabla_principal{SUF}.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- diferencias emparejadas
W = M.pivot_table(index=['escenario', 'replica'], columns='modelo', values=['error_recuperacion', 'auc', 'brier'])
# escala del margen del error de recuperacion: ER medio de la referencia constante en el escenario
# (de las replicas; en el piloto, del diagnostico del generador en prueba)
if 'constante' in set(M.modelo):
    ER_CONST = M[M.modelo == 'constante'].groupby('escenario').error_recuperacion.mean().to_dict()
else:
    dg = pd.read_csv(D / 'v3_e4_diagnosticos.csv')
    ER_CONST = dg[dg.particion == 'prueba'].set_index('escenario').error_recuperacion_constante.to_dict()
filas = []
for s in ESC:
    if s not in W.index.get_level_values(0):
        continue
    w = W.loc[s]
    for a, b in PARES:
        for med, margen_fn, menor_mejor in [('error_recuperacion', lambda mb: 0.02 * ER_CONST[s], True),
                                            ('auc', lambda mb: 0.01, False), ('brier', None, True)]:
            if (med, a) not in w or (med, b) not in w:
                continue
            dlt = (w[(med, a)] - w[(med, b)]).dropna()
            n = len(dlt)
            mcse = dlt.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            gana_a = 100 * ((dlt < 0) if menor_mejor else (dlt > 0)).mean()
            margen = margen_fn(w[(med, b)].mean()) if margen_fn else np.nan
            if margen_fn is None:
                lectura = 'descriptiva'
            elif abs(dlt.mean()) > margen and abs(dlt.mean()) > 2 * mcse:
                mejor = a if ((dlt.mean() < 0) == menor_mejor) else b
                lectura = f'clara a favor de {MOD_ET[mejor]}'
            else:
                lectura = 'no clara'
            filas.append(dict(escenario=s, par=f'{MOD_ET[a]} - {MOD_ET[b]}', medida=med, replicas=n,
                              media_dif=dlt.mean(), de_dif=dlt.std(ddof=1), mcse=mcse, pct_gana_primero=gana_a,
                              margen=margen, mcse_sobre_margen=mcse / margen if margen_fn else np.nan,
                              lectura=lectura))
DF = pd.DataFrame(filas)
DF.to_csv(D / f'v3_e5_diferencias{SUF}.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- regla de precision
pr = DF[DF.medida.isin(['error_recuperacion', 'auc'])].copy()
pr['requiere_ampliar'] = pr.mcse_sobre_margen > 0.25
pr[['escenario', 'par', 'medida', 'replicas', 'mcse', 'margen', 'mcse_sobre_margen', 'requiere_ampliar']].to_csv(
    D / f'v3_e5_precision{SUF}.csv', index=False, encoding='utf-8-sig')
# replicas necesarias para que MCSE <= margen/4: R* = (4 DE / margen)^2
pr['replicas_necesarias'] = np.ceil((4 * pr.de_dif / pr.margen) ** 2)
print('\nRegla de precision: diferencias que requieren ampliar:', int(pr.requiere_ampliar.sum()), 'de', len(pr))
print('Replicas necesarias (maximo por medida):', pr.groupby('medida').replicas_necesarias.max().to_dict())

pd.set_option('display.width', 250)
cols = ['escenario', 'modelo', 'replicas', 'error_recuperacion_media', 'error_recuperacion_mcse', 'brier_media',
        'auc_media', 'pendiente_media', 'intercepto_pend1_media', 'captura10_media', 'segundos_media']
cols = [c for c in cols if c in T] + (['er_relativo_media'] if 'er_relativo_media' in T else [])
print('\nTabla principal:')
print(T[cols].round(5).to_string(index=False))
print('\nDiferencias emparejadas (error de recuperacion y AUC):')
print(DF[DF.medida != 'brier'][['escenario', 'par', 'medida', 'media_dif', 'mcse', 'pct_gana_primero', 'lectura']]
      .round(6).to_string(index=False))

# ---------------------------------------------------------------- figuras
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for k, ax in enumerate(axs):
    esc_k = [e for e in ESC if e.endswith('05' if k == 0 else '10')]
    xpos = np.arange(len(esc_k))
    for j, m in enumerate(MOD):
        t = T[(T.modelo == m)].set_index('escenario').reindex(esc_k)
        ax.errorbar(xpos + (j - 1.5) * 0.17, t.error_recuperacion_media * 1e3, yerr=2 * t.error_recuperacion_de * 1e3,
                    fmt='o', ms=5, capsize=2, color=COLOR[m], label=MOD_ET[m])
    ax.set_xticks(xpos, ['M1', 'M2', 'M3'])
    ax.set_title(f'Frecuencia del {"5" if k == 0 else "10"} %')
    ax.set_ylabel('Error de recuperación (× 1 000)')
    ax.yaxis.set_major_formatter(coma)
axs[0].legend(frameon=False, fontsize=8)
fig.text(0.5, -0.02, 'Puntos: media entre réplicas; barras: ± 2 desviaciones estándar entre réplicas.',
         ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / f'fig_e5_recuperacion{SUF}.png', dpi=200, bbox_inches='tight', facecolor='white')

d = DF[DF.medida == 'error_recuperacion'].copy()
fig, ax = plt.subplots(figsize=(9, 4.5))
pares = list(dict.fromkeys(d.par))
for j, pa in enumerate(pares):
    t = d[d.par == pa].set_index('escenario').reindex(ESC)
    escala = t.margen / 0.02                                   # ER de la referencia constante
    rel = 100 * t.media_dif / escala
    err = 100 * 2 * t.mcse / escala
    ax.errorbar(np.arange(len(ESC)) + (j - 1.5) * 0.17, rel, yerr=err, fmt='o', ms=5, capsize=2, label=pa)
ax.axhline(0, color='grey', lw=0.8)
for v in (-2, 2):
    ax.axhline(v, color='grey', lw=0.6, ls='--')
ax.set_xticks(np.arange(len(ESC)), [ESC_ET[e] for e in ESC])
ax.set_ylabel('Diferencia de error de recuperación\n(puntos, % del error de la constante)')
ax.yaxis.set_major_formatter(coma)
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.text(0.5, -0.02, 'Barras: ± 2 errores Monte Carlo. Líneas punteadas: margen práctico de ± 2 puntos. '
         'Valores negativos favorecen al primer modelo del par.', ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(FIGURAS / f'fig_e5_diferencias{SUF}.png', dpi=200, bbox_inches='tight', facecolor='white')

if not PILOTO and (D / 'v3_e5_calibracion.csv').exists():
    C = pd.read_csv(D / 'v3_e5_calibracion.csv')
    C = C.groupby(['escenario', 'modelo', 'decil'])[['media_ph', 'media_y', 'media_p']].mean().reset_index()
    fig, axs = plt.subplots(2, 3, figsize=(11, 7))
    for ax, s in zip(axs.T.flatten(), ESC):
        c = C[C.escenario == s]
        lim = max(c.media_ph.max(), c.media_y.max()) * 1.05
        ax.plot([0, lim], [0, lim], color='grey', lw=0.8, ls='--')
        for m in MOD:
            cm = c[c.modelo == m]
            ax.plot(cm.media_ph, cm.media_y, 'o-', ms=3, color=COLOR[m], label=MOD_ET[m])
        cp = c[c.modelo == MOD[0]]
        ax.plot(cp.media_ph, cp.media_p, 'x', color='black', ms=4, label='$p$ media del decil (GLM lineal)')
        ax.set_title(ESC_ET[s])
        ax.set_xlabel('PD estimada media del decil')
        ax.set_ylabel('Frecuencia simulada')
        ax.xaxis.set_major_formatter(coma)
        ax.yaxis.set_major_formatter(coma)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURAS / f'fig_e5_calibracion{SUF}.png', dpi=200, bbox_inches='tight', facecolor='white')
print('\nGuardado:', f'v3_e5_tabla_principal{SUF}.csv, v3_e5_diferencias{SUF}.csv, v3_e5_precision{SUF}.csv y figuras')

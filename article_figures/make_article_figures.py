# -*- coding: utf-8 -*-
"""
Article figures (English version), single-column width (3.5 in), decimal point, vector PDF.
Reads the verified outputs saved in paquete_reproducible/; it does not retrain anything.
  fig_a1_flujo.pdf          workflow of one replicate
  fig_a2_recuperacion.pdf   recovery rate by scenario and model (100 replicates)
  fig_a3_calibracion.pdf    decile calibration curves, 5 % scenarios
  fig_a4_backtesting.pdf    expanding-window validation (thesis table tab_e6_backtesting)
  fig_a5_sensibilidad.pdf   sensitivity to the generator assumptions
Usage: python make_article_figures.py   (from the article_figures/ folder)
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

RAIZ = Path(__file__).resolve().parent.parent
D = RAIZ / 'paquete_reproducible' / 'datos'
TEX = RAIZ / 'paquete_reproducible' / 'evidencia_original' / 'tablas_tesis'
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)

ANCHO = 3.5                       # column width (inches)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.0,
    'pdf.fonttype': 42, 'axes.formatter.use_locale': False,
})
num = FuncFormatter(lambda v, _: f'{v:g}')
MOD = ['glm_lineal', 'glm_flexible', 'rf', 'xgb']
MET = {'glm_lineal': 'Linear GLM', 'glm_flexible': 'Spline GLM', 'rf': 'Random forest', 'xgb': 'XGBoost'}
COLOR = {'glm_lineal': '#4c72b0', 'glm_flexible': '#55a868', 'rf': '#c44e52', 'xgb': '#8172b2'}
MARCA = {'glm_lineal': 'o', 'glm_flexible': 's', 'rf': '^', 'xgb': 'D'}


def leyenda_comun(fig, y=1.0, ncol=4):
    h = [plt.Line2D([], [], color=COLOR[m], marker=MARCA[m], ms=3.5, lw=1.0, label=MET[m]) for m in MOD]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               handlelength=1.6, columnspacing=1.0)


def guardar(fig, nombre):
    fig.savefig(OUT / nombre, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('ok', nombre)


# ============================================================ 1. workflow of one replicate
fig, ax = plt.subplots(figsize=(ANCHO, 1.95))
ax.set_xlim(0, 30)
ax.set_ylim(0, 19.5)
ax.axis('off')
FC = {'dato': '#dfe7f2', 'gen': '#fbe3cf', 'mod': '#e6def3', 'eval': '#dcefdc'}
EC = {'dato': '#4c72b0', 'gen': '#dd8452', 'mod': '#8172b2', 'eval': '#55a868'}
W, H = 8.6, 6.2
xs = [0.4, 10.7, 21.0]
y1, y2 = 12.4, 3.2


def caja(x, y, tipo, titulo, texto):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.2,rounding_size=0.5', fc=FC[tipo],
                                ec=EC[tipo], lw=0.8))
    ax.text(x + W / 2, y + H - 0.7, titulo, ha='center', va='top', fontsize=7, weight='bold')
    ax.text(x + W / 2, y + H - 2.6, texto, ha='center', va='top', fontsize=6.3, linespacing=1.25)


def flecha(p0, p1, color='#444444', ls='-'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7, lw=0.8, ls=ls, color=color,
                                 shrinkA=1, shrinkB=1))


caja(xs[0], y1, 'dato', '1. Real data', '408,667 loans\n13 covariates ($X$)')
caja(xs[1], y1, 'gen', '2. Generator', 'Mechanism M1–M3\nfrequency 5 or 10%\n$\\rightarrow$ true $p$')
caja(xs[2], y1, 'gen', '3. Draw', '$Y \\sim \\mathrm{Ber}(p)$\nsimulated default')
caja(xs[2], y2, 'mod', '4. Models', 'Two GLMs, RF\nand XGBoost\nlearn from $X$ and $Y$')
caja(xs[1], y2, 'mod', '5. Prediction', '$\\hat p$ on the test\ncohort (2024Q3)')
caja(xs[0], y2, 'eval', '6. Evaluation', '$\\hat p$ against $p$:\nrecovery,\ncalibration, AUC')
m1, m2 = y1 + H / 2, y2 + H / 2
flecha((xs[0] + W + 0.3, m1), (xs[1] - 0.3, m1))
flecha((xs[1] + W + 0.3, m1), (xs[2] - 0.3, m1))
flecha((xs[2] + W / 2, y1 - 0.3), (xs[2] + W / 2, y2 + H + 0.3))
flecha((xs[2] - 0.3, m2), (xs[1] + W + 0.3, m2))
flecha((xs[1] - 0.3, m2), (xs[0] + W + 0.3, m2))
flecha((xs[1] + 1.0, y1 - 0.3), (xs[0] + W - 1.0, y2 + H + 0.3), color=EC['gen'], ls=(0, (3, 2)))
ax.text(xs[0] + W / 2 + 0.6, (y1 + y2 + H) / 2, '$p$ is used only\nfor evaluation', ha='center', va='center',
        fontsize=6, color=EC['gen'], style='italic')
ax.text(15, 1.0, 'Steps 3 to 6 are repeated in 100 replicates per scenario', ha='center', va='center',
        fontsize=6.3, color='#333333')
guardar(fig, 'fig_a1_flujo.pdf')

# ============================================================ 2. recovery by scenario
T = pd.read_csv(D / 'v3_e5_tabla_principal.csv', encoding='utf-8-sig')
fig, axs = plt.subplots(1, 2, figsize=(ANCHO, 1.65), sharey=True)
for ax, frec in zip(axs, ['05', '10']):
    esc = [f'M{k}_p{frec}' for k in (1, 2, 3)]
    x = np.arange(3)
    for j, m in enumerate(MOD):
        t = T[T.modelo == m].set_index('escenario').reindex(esc)
        ax.errorbar(x + (j - 1.5) * 0.16, 100 * t.er_relativo_media, yerr=2 * 100 * t.er_relativo_de, fmt=MARCA[m],
                    ms=3, capsize=1.5, elinewidth=0.7, color=COLOR[m])
    ax.set_xticks(x, ['M1', 'M2', 'M3'])
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(f'Default frequency {int(frec)}%')
    ax.yaxis.set_major_formatter(num)
    ax.grid(axis='y', lw=0.3, color='#dddddd')
axs[0].set_ylabel('Recovery rate (%)')
axs[0].set_ylim(55, 101)
leyenda_comun(fig, y=0.97)
fig.tight_layout(pad=0.3, w_pad=0.6)
guardar(fig, 'fig_a2_recuperacion.pdf')

# ============================================================ 3. decile calibration (5 %)
C = pd.read_csv(D / 'v3_e5_calibracion.csv')
C = C.groupby(['escenario', 'modelo', 'decil'])[['media_ph', 'media_y', 'media_p']].mean().reset_index()
fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 1.55))
for ax, s in zip(axs, ['M1_p05', 'M2_p05', 'M3_p05']):
    c = C[C.escenario == s]
    lim = max(c.media_ph.max(), c.media_y.max()) * 1.06
    ax.plot([0, lim], [0, lim], color='grey', lw=0.6, ls='--')
    for m in MOD:
        cm = c[c.modelo == m]
        ax.plot(cm.media_ph, cm.media_y, marker=MARCA[m], ms=2.2, lw=0.8, color=COLOR[m])
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect('equal')
    ax.set_title(f'{s[:2]}, 5%')
    ax.locator_params(nbins=3)
    ax.xaxis.set_major_formatter(num)
    ax.yaxis.set_major_formatter(num)
    ax.set_xlabel('Estimated PD', labelpad=1)
axs[0].set_ylabel('Simulated frequency', labelpad=1)
leyenda_comun(fig, y=0.98)
fig.tight_layout(pad=0.3, w_pad=0.5)
guardar(fig, 'fig_a3_calibracion.pdf')

# ============================================================ 4. expanding-window validation
filas = []
mec = None
for lin in (TEX / 'tab_e6_backtesting.tex').read_text(encoding='utf-8').splitlines():
    if not re.search(r'20\d\dQ\d', lin):
        continue
    cel = [c.strip() for c in lin.rstrip('\\ ').split('&')]
    if cel[0]:
        mec = cel[0][:2]
    n = int(cel[2].replace('\\,', ''))
    rr = [float(v.replace(',', '.')) for v in cel[3:7]]
    filas.append(dict(mec=mec, corte=cel[1], n=n, **dict(zip(MOD, rr))))
B = pd.DataFrame(filas)
fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 1.55), sharey=True)
for ax, mc in zip(axs, ['M1', 'M2', 'M3']):
    b = B[B.mec == mc]
    for m in MOD:
        ax.plot(b.n / 1000, b[m], marker=MARCA[m], ms=2.5, color=COLOR[m])
    ax.set_title(f'{mc}, 5%')
    ax.set_xticks([125, 200, 300])
    ax.xaxis.set_major_formatter(num)
    ax.yaxis.set_major_formatter(num)
    ax.grid(axis='y', lw=0.3, color='#dddddd')
axs[1].set_xlabel('Training loans (thousands)', labelpad=1)
axs[0].set_ylabel('Recovery rate (%)')
axs[0].set_ylim(55, 101)
leyenda_comun(fig, y=0.97)
fig.tight_layout(pad=0.3, w_pad=0.4)
guardar(fig, 'fig_a4_backtesting.pdf')

# ============================================================ 5. sensitivity
S = pd.read_csv(D / 'v3_e6_sens_metricas.csv')
cs = S[S.modelo == 'constante'].set_index(['variante', 'replica']).error_recuperacion
S = S[S.modelo != 'constante'].copy()
S['rel'] = 100 * (1 - S.error_recuperacion.values /
                  cs.reindex(pd.MultiIndex.from_arrays([S.variante, S.replica])).values)
F5 = pd.read_csv(D / 'v3_e5_metricas.csv')
cf = F5[F5.modelo == 'constante'].set_index(['escenario', 'replica']).error_recuperacion
F5 = F5[F5.modelo != 'constante'].copy()
F5['rel'] = 100 * (1 - F5.error_recuperacion.values /
                   cf.reindex(pd.MultiIndex.from_arrays([F5.escenario, F5.replica])).values)
base = F5.groupby(['escenario', 'modelo']).rel.mean()
sens = S.groupby(['variante', 'modelo']).rel.mean()


def valor(mc, v, m):
    return base.loc[(f'{mc}_p05', m)] if v == 'base' else sens.loc[(f'{mc}_{v}', m)]


fig, axs = plt.subplots(2, 2, figsize=(ANCHO, 2.35), sharey='row')
for i, mc in enumerate(['M2', 'M3']):
    for j, (vs, xs_, xl) in enumerate([(['nl25_auc72', 'base', 'nl75_auc72'], [25, 50, 75],
                                        'Non-linear share of the index (%)'),
                                       (['nl50_auc65', 'base', 'nl50_auc80'], [0.65, 0.72, 0.80],
                                        'Ideal AUC')]):
        ax = axs[i, j]
        for m in MOD:
            ax.plot(xs_, [valor(mc, v, m) for v in vs], marker=MARCA[m], ms=2.8, color=COLOR[m])
        ax.set_xticks(xs_, [f'{v:.2f}' if j == 1 else str(v) for v in xs_])
        ax.yaxis.set_major_formatter(num)
        ax.set_title(f'{mc}, 5%')
        ax.grid(axis='y', lw=0.3, color='#dddddd')
        if i == 1:
            ax.set_xlabel(xl, labelpad=1)
    axs[i, 0].set_ylabel('Recovery rate (%)')
leyenda_comun(fig, y=0.985)
fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6)
guardar(fig, 'fig_a5_sensibilidad.pdf')

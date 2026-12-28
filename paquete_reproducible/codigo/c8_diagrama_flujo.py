# -*- coding: utf-8 -*-
"""
Diagrama del flujo del estudio semisintetico (Figura de la Seccion 6.1).
=======================================================================
Datos reales (X) -> generador (p) -> sorteo de Y -> cuatro modelos -> prediccion -> evaluacion frente a p,
repetido en cada replica. Salida: fig_flujo_estudio.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from configuracion import FIGURAS
C = {'dato': '#dfe7f2', 'gen': '#fbe3cf', 'mod': '#e6def3', 'eval': '#dcefdc'}
B = {'dato': '#4c72b0', 'gen': '#dd8452', 'mod': '#8172b2', 'eval': '#55a868'}

fig, ax = plt.subplots(figsize=(10, 6.2))
ax.set_xlim(0, 30)
ax.set_ylim(0, 19)
ax.axis('off')
W, H = 8.4, 5.0


def caja(x, y, tipo, titulo, texto):
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0.25,rounding_size=0.6', fc=C[tipo], ec=B[tipo],
                                lw=1.6))
    ax.text(x + W / 2, y + H - 0.85, titulo, ha='center', va='top', fontsize=11, weight='bold', color='#222222')
    ax.text(x + W / 2, y + H - 2.0, texto, ha='center', va='top', fontsize=9.3, color='#333333', linespacing=1.35)


def flecha(p0, p1, texto=None, estilo='-|>', ls='-', color='#444444', rad=0.0, dx=0.0, dy=0.0, fs=8.8, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=estilo, mutation_scale=16, lw=1.5, ls=ls, color=color,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))
    if texto:
        ax.text((p0[0] + p1[0]) / 2 + dx, (p0[1] + p1[1]) / 2 + dy, texto, ha='center', va='center', fontsize=fs,
                color=color, **kw)


# fila superior: de izquierda a derecha
y1, y2 = 12.6, 2.6
x = [0.6, 10.8, 21.0]
caja(x[0], y1, 'dato', '1. Datos reales (X)',
     '408 667 créditos FINAGRO\n2023Q1–2024Q3\n13 características del crédito\ny del productor')
caja(x[1], y1, 'gen', '2. Generador',
     'Fórmula de diseño (no se entrena)\nMecanismo M1, M2 o M3\nFrecuencia del 5 o del 10 %\n→ probabilidad verdadera $p$')
caja(x[2], y1, 'gen', '3. Sorteo del evento',
     'Cada crédito «lanza una moneda»\ncargada con su $p$:\n$Y \\sim \\mathrm{Bernoulli}(p)$\n→ incumplimiento simulado')
# fila inferior: de derecha a izquierda
caja(x[2], y2, 'mod', '4. Cuatro modelos',
     'GLM lineal · GLM flexible\nRandom Forest · XGBoost\nSe entrenan solo con X e Y\n(2023Q1–2024Q1)')
caja(x[1], y2, 'mod', '5. Predicción',
     'Cada modelo estima la PD ($\\hat p$)\nde los 51 166 créditos\nde prueba (2024Q3)')
caja(x[0], y2, 'eval', '6. Evaluación',
     'Se compara $\\hat p$ con $p$:\nerror de recuperación\nTambién calibración, AUC,\nKS y estabilidad')

ym1, ym2 = y1 + H / 2, y2 + H / 2
flecha((x[0] + W + 0.3, ym1), (x[1] - 0.3, ym1))
flecha((x[1] + W + 0.3, ym1), (x[2] - 0.3, ym1))
flecha((x[2] + W / 2, y1 - 0.3), (x[2] + W / 2, y2 + H + 0.3), 'Y', dx=0.5, fs=10, weight='bold')
flecha((x[2] - 0.3, ym2), (x[1] + W + 0.3, ym2))
flecha((x[1] - 0.3, ym2), (x[0] + W + 0.3, ym2))
# X tambien entra a los modelos
flecha((x[0] + W - 0.6, y1 - 0.3), (x[2] + 0.6, y2 + H + 0.3), 'X', color=B['dato'], dx=-1.0, dy=0.6, fs=10,
       weight='bold')
# p se reserva para la evaluacion (los modelos nunca la ven)
flecha((x[1] + 1.2, y1 - 0.3), (x[0] + W / 2 + 1.0, y2 + H + 0.3), estilo='-|>', ls=(0, (4, 3)), color=B['gen'],
       rad=0.0)
ax.text(3.6, 10.1, '$p$ se guarda solo\npara evaluar:\nlos modelos nunca\nla ven', ha='center', va='center',
        fontsize=8.8, color=B['gen'], style='italic')
# repeticion
ax.text(15, 0.55, 'Los pasos 3 a 6 se repiten en cada réplica (100 por escenario): nueva Y y nuevo entrenamiento '
        'de los cuatro modelos', ha='center', va='center', fontsize=9.3, color='#333333',
        bbox=dict(boxstyle='round,pad=0.4', fc='#f4f4f4', ec='#bbbbbb'))
fig.tight_layout()
fig.savefig(FIGURAS / 'fig_flujo_estudio.png', dpi=220, bbox_inches='tight', facecolor='white')
print('Listo: fig_flujo_estudio.png')

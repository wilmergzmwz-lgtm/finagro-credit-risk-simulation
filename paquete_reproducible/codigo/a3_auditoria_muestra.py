# -*- coding: utf-8 -*-
"""
A3. Revisión caso a caso de la auditoría (Sección 6.2 y Apéndice D.5-D.6).
==========================================================================
Entrada: datos/auditoria_creditos.parquet y datos/auditoria_panel7.parquet (script A2).

1. Muestra estratificada: siete estratos que cubren la población según el acuerdo entre R0 y R2,
   con 20 casos cada uno (semilla 20261025), más un estrato suplementario H, sin peso, de casos
   con atraso máximo entre 60 y 120 días con cualquiera de las tres reglas.
2. Clasificación de cada caso con criterios explícitos sobre su trayectoria:
     ED  error de medición demostrado con los propios registros;
     AR  atraso respaldado (pendientes y saldo sin cambio 90 días después del vencimiento, plan estable);
     IN  indeterminado (calendario no observado, modificación del plan, inconsistencia o sin vencimientos);
     SA  sin atraso observado.
3. Estimación ponderada a la población por regla, intervalos de Wilson por estrato e intervalo
   conservador de la proporción ponderada de errores demostrados entre los positivos de R0.

Los casos se identifican con un código (A-1, A-2, ...) en las salidas que se comparten.
Salidas: datos/auditoria_muestra.csv, datos/auditoria_resultados.csv, datos/auditoria_ejemplos.csv
Uso:  python a3_auditoria_muestra.py
"""
import numpy as np
import pandas as pd

from configuracion import DATOS

SEM, NE = 20261025, 20

pob = pd.read_parquet(DATOS / 'auditoria_creditos.parquet').sort_values('id_credito').set_index('id_credito')
w = pd.read_parquet(DATOS / 'auditoria_panel7.parquet').sort_values(['id_credito', 'k'])

# ---------------------------------------------------------------- 1. muestra estratificada
pob['tramo'] = ~np.isclose(pob.plazo / pob.cuotas, (pob.plazo / pob.cuotas).round(), atol=0.05)
condiciones = [
    (pob.R0 == 1) & (pob.R2 == 0) & pob.con_reinicio,
    (pob.R0 == 1) & (pob.R2 == 0) & ~pob.con_reinicio & pob.tramo,
    (pob.R0 == 1) & (pob.R2 == 0),
    (pob.R0 == 1) & (pob.R2 == 1),
    (pob.R0 == 0) & (pob.R2 == 1),
    (pob.R0 == 0) & (pob.R2 == 0) & ~pob.completo,
]
ESTRATOS = {'A': 'R0=1, R2=0, con reinicio', 'B': 'R0=1, R2=0, sin reinicio, periodicidad no entera',
            'C': 'R0=1, R2=0, resto', 'D': 'R0=1, R2=1', 'E': 'R0=0, R2=1',
            'F': 'R0=0, R2=0, sale antes del corte 7', 'G': 'R0=0, R2=0, observado siete cortes',
            'H': 'suplementario: atraso maximo de 60 a 120 dias (sin peso)'}
pob['estrato'] = np.select(condiciones, list('ABCDEF'), default='G')
tam = pob.estrato.value_counts().sort_index()
partes = []
for e in sorted(tam.index):
    x = pob[pob.estrato == e].reset_index()
    partes.append(x.sample(min(NE, len(x)), random_state=SEM))
M = pd.concat(partes).sort_values(['estrato', 'id_credito'])
M['peso'] = M.estrato.map(tam) / M.estrato.map(M.estrato.value_counts())
cerca = pob[pob[['mora_max', 'mora_max_rec', 'mora_max_venc']].max(axis=1).between(60, 120)
            & ~pob.index.isin(M.id_credito)]
H = cerca.reset_index().sample(NE, random_state=SEM).assign(estrato='H', peso=np.nan)
M = pd.concat([M, H.sort_values('id_credito')], ignore_index=True)
M['caso'] = M.estrato + '-' + (M.groupby('estrato').cumcount() + 1).astype(str)

# ---------------------------------------------------------------- 2. clasificación
tr = w[w.id_credito.isin(set(M.id_credito))]
info = M.set_index('id_credito')


def clasificar(cid):
    t = tr[tr.id_credito == cid].reset_index(drop=True)
    i = info.loc[cid]
    d = t.diff()
    modif = (d.plazo > 0).any() or (d.pend > 0).any() or (t.plazo.iloc[0] > i.plazo)
    inconsist = (i.cuotas <= 0) or (abs(t.cu.iloc[0] - i.cuotas) > max(2, 0.5 * i.cuotas))
    cambio_reg = (d.pag < 0) | (d.cu < 0)
    pago = (d.pend < 0) | (d.saldo < -1000)
    r0, r1, r2 = t.mora >= 90, t.mora_rec >= 90, t.mora_venc >= 90
    hay_venc = (t.venc_sig <= t.Mes_Relativo).any() or (d.pend < 0).any()
    if inconsist:
        return 'IN', 'IN-inc: cuotas del desembolso nulas o distintas de las del primer corte'
    if r0.any() and not r1.any():
        k0 = r0.idxmax()
        if cambio_reg.iloc[:k0 + 1].any():
            obs_pago = pago.iloc[cambio_reg.iloc[:k0 + 1].values.argmax():].any()
            tipo = 'reinicio del contador' if (d.pag.iloc[:k0 + 1] < 0).any() else 'baja de cuotas reportadas'
            return 'ED', f'ED: {tipo}; sin atraso con pendientes' + ('; pago observado' if obs_pago else '')
    if modif and (r0.any() or r1.any() or r2.any()):
        return 'IN', 'IN-mod: aumenta el plazo o las pendientes (posible reestructuracion)'
    if r2.any():
        k2 = r2.idxmax()
        dentro = (t.Mes_Relativo >= t.venc_sig.iloc[k2]) & (t.index <= k2)
        if not bool(pago[dentro].any()):
            return 'AR', 'AR: pendientes y saldo sin cambio 90 dias despues del vencimiento, plan estable'
        return 'ED', 'ED: pago observado despues del vencimiento calculado (cambia el registro de cuotas)'
    if r0.any() or r1.any():
        return 'IN', 'IN-cal: el atraso depende del calendario contractual no observado (tramos)'
    if not hay_venc or len(t) <= 2:
        return 'IN', 'IN-obs: sin vencimientos observados o salida temprana'
    return 'SA', 'SA: vencimientos observados con pendientes que bajan, sin atraso de 90 dias'


res = [clasificar(c) for c in M.id_credito]
M['clase'] = [r[0] for r in res]
M['motivo'] = [r[1] for r in res]
cols = ['caso', 'estrato', 'peso', 'trimestre_orig', 'plazo', 'cuotas', 'periodo_gracia', 'obs', 'completo', 'R0', 'R1',
        'R2', 'mora_max', 'mora_max_rec', 'mora_max_venc', 'p_reg', 'con_reinicio', 'clase', 'motivo']
M[cols].to_csv(DATOS / 'auditoria_muestra.csv', index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 3. estimaciones
def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


filas = []
rep = M[M.peso.notna()]
for r in ['R0', 'R1', 'R2']:
    for val, nom in [(1, 'positivos'), (0, 'negativos')]:
        x = rep[rep[r] == val]
        for cl in ['ED', 'AR', 'IN', 'SA']:
            est = (x.peso * (x.clase == cl)).sum()
            filas.append(dict(grupo=f'{nom} de {r} (ponderado)', clase=cl, casos=int((x.clase == cl).sum()), n=len(x),
                              creditos_estimados=round(est), pct=round(100 * est / x.peso.sum(), 1)))
for e, x in M.groupby('estrato'):
    for cl in ['ED', 'AR', 'IN', 'SA']:
        k = int((x.clase == cl).sum())
        lo, hi = wilson(k, len(x))
        filas.append(dict(grupo=f'estrato {e}', clase=cl, casos=k, n=len(x), pct=round(100 * k / len(x), 1),
                          ic95=f'{100 * lo:.1f}-{100 * hi:.1f}'))
# intervalo conservador del porcentaje de errores demostrados entre los positivos de R0: límites de
# Wilson de cada estrato con R0 = 1 (A-D), ponderados por el tamaño del estrato
pos = [e for e in 'ABCD']
tot = sum(tam[e] for e in pos)
lo = sum(tam[e] / tot * wilson(int((M[M.estrato == e].clase == 'ED').sum()), NE)[0] for e in pos)
hi = sum(tam[e] / tot * wilson(int((M[M.estrato == e].clase == 'ED').sum()), NE)[1] for e in pos)
filas.append(dict(grupo='positivos de R0: intervalo conservador de ED', clase='ED', pct=None,
                  ic95=f'{100 * lo:.1f}-{100 * hi:.1f}'))
pd.DataFrame(filas).to_csv(DATOS / 'auditoria_resultados.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- 4. ejemplos (Tabla D.5)
# un caso ilustrativo de cada patrón dominante: nuevo registro del plan (A-13), plan por tramos
# con gracia (B-5) y modificación del plan (D-1)
ej = []
for caso in ['A-13', 'B-5', 'D-1']:
    cid = M.loc[M.caso == caso, 'id_credito'].iloc[0]
    t = tr[tr.id_credito == cid][['k', 'Mes_Relativo', 'cu', 'pag', 'pend', 'saldo', 'periodo_gracia', 'plazo',
                                  'mora', 'mora_venc']].assign(caso=caso)
    ej.append(t)
pd.concat(ej).to_csv(DATOS / 'auditoria_ejemplos.csv', index=False, encoding='utf-8-sig')

print(pd.crosstab(M.estrato, M.clase, margins=True).to_string())
print(pd.DataFrame(filas)[lambda d: d.grupo.str.contains('ponderado|conservador')].to_string(index=False))

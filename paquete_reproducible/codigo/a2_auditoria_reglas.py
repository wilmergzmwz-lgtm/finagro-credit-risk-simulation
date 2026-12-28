# -*- coding: utf-8 -*-
"""
A2. Reglas de atraso y diagnósticos de la auditoría (Sección 6.2 y Apéndice D).
===============================================================================
Entrada: datos/auditoria_poblacion.parquet y datos/auditoria_panel.parquet (script A1).

Reglas, evaluadas sobre la misma población y los siete primeros cortes (Tabla 6.2):
  R0  calendario fijo del desembolso (periodicidad plazo/cuotas) y cuotas pagadas reportadas,
      limitadas a las vencidas;
  R1  el mismo calendario con las cuotas pagadas reconstruidas a partir de las pendientes:
      pagadas = cuotas del desembolso - (cuotas reportadas - cuotas pagadas reportadas);
  R2  cuotas pendientes con calendario anclado al vencimiento final: la siguiente cuota vence en
      plazo - (pendientes - 1) * p, con p la mayor periodicidad estándar compatible con el plazo.
  En las tres, el crédito se marca si el atraso calculado alcanza 90 días en algún corte.

Salidas (datos/):
  auditoria_creditos.parquet     una fila por crédito con las tres reglas y sus diagnósticos
  auditoria_panel7.parquet       primeros siete cortes de cada crédito con los atrasos calculados
  auditoria_conciliacion.csv     tasas y cruces entre reglas (Tablas 6.2 y D.2)
  auditoria_reinicios.csv        reinicios del contador de cuotas pagadas (Tabla D.3)
  auditoria_salidas.csv          créditos que dejan el reporte (Apéndice D.4)
  auditoria_complementos.csv     tope de pagadas, transiciones, variante de calendario y
                                 conciliación del 6,90 % frente al 7,15 % (Apéndice D)
  auditoria_sin_plazo.csv        indicadores sin plazo ni cuotas (Apéndice D.7)
  auditoria_concordancia.csv     cociente plazo/cuotas frente a la periodicidad de indexación
  auditoria_enlace.csv           enlace de las salidas con normalizaciones y placebo (Apéndice D.4)
Uso:  python a2_auditoria_reglas.py
"""
import numpy as np
import pandas as pd

from configuracion import CORTES_AUDITORIA, DATOS

N = CORTES_AUDITORIA
PER = np.array([1, 2, 3, 4, 6, 12])
ULTIMO_CORTE = pd.Timestamp('2026-06-30')

pob = pd.read_parquet(DATOS / 'auditoria_poblacion.parquet')
P = pd.read_parquet(DATOS / 'auditoria_panel.parquet')
for c in ['valor_saldo', 'plazo', 'periodo_gracia', 'cuotas', 'cuotas_pagadas']:
    P[c] = P[c].astype('float64')
idx = pob.set_index('id_credito')
complementos = []


def registrar(bloque, concepto, valor):
    complementos.append(dict(bloque=bloque, concepto=concepto, valor=valor))


# ================================================================ R0: calendario fijo del desembolso
def calendario(panel, tipo):
    """Atraso en días por corte. tipo 'D': periodicidad plazo/cuotas del desembolso y pagadas
    limitadas a las vencidas. tipo 'A': periodicidad plazo/cuotas de cada corte (variante)."""
    p = panel.copy()
    if tipo == 'D':
        p['pl0'] = p.id_credito.map(idx.plazo.astype('float64'))
        p['cu0'] = p.id_credito.map(idx.cuotas.astype('float64'))
        p['per'] = p.pl0 / p.cu0
        venc = np.floor(p.Mes_Relativo / p.per)
        pg = np.minimum(p.cuotas_pagadas, venc)
        p['mora'] = np.where(pg >= p.cu0, 0.0, np.maximum(0.0, p.Mes_Relativo - (pg + 1) * p.per) * 30)
    else:
        p['per'] = np.where(p.cuotas > 0, p.plazo / p.cuotas, np.nan)
        p['mora'] = np.where(p.cuotas_pagadas >= p.cuotas, 0.0,
                             np.maximum(0.0, p.Mes_Relativo - (p.cuotas_pagadas + 1) * p.per) * 30)
    p['esp'] = np.where(p.per > 0, np.floor(p.Mes_Relativo / p.per).clip(0, p.cuotas), 0)
    p = p[p.per.notna()].sort_values(['id_credito', 'fecha_saldos'])
    p['k'] = p.groupby('id_credito').cumcount() + 1
    return p


pD = calendario(P, 'D')
w = pD[pD.k <= N].copy().reset_index(drop=True)
g = w.groupby('id_credito').agg(obs=('k', 'max'), mora_max=('mora', 'max'), esp=('esp', 'max'),
                                per_y=('per', 'first'))
pob = pob.join(g, on='id_credito')
pob['obs'] = pob.obs.fillna(0).astype(int)
pob['completo'] = pob.obs >= N
pob['R0'] = (pob.mora_max >= 90).astype(int)
w['cu'] = w.cuotas
w['pag'] = w.cuotas_pagadas
w['saldo'] = w.valor_saldo

# ================================================================ R1: pagadas reconstruidas
w['pag_tot'] = (w.cu0 - w.cu) + w.pag
p0 = w.pl0 / w.cu0
venc = np.floor(w.Mes_Relativo / p0)
w['mora_rec'] = np.where(w.pag_tot >= w.cu0, 0.0,
                         np.maximum(0.0, w.Mes_Relativo - (np.maximum(w.pag_tot, 0) + 1) * p0) * 30)
w.loc[w.pag_tot >= venc, 'mora_rec'] = 0.0
pob = pob.join(w.groupby('id_credito').mora_rec.max().rename('mora_max_rec'), on='id_credito')
pob['R1'] = (pob.mora_max_rec >= 90).astype(int)


# ================================================================ R2: anclada al vencimiento final
def p_regular(plazo, cuotas):
    """Mayor periodicidad estándar que deja un primer periodo de al menos un mes:
    plazo - (cuotas - 1) * p >= 1."""
    r = np.where(cuotas > 1, (plazo - 1) / np.maximum(cuotas - 1, 1), 12.0)
    return PER[np.clip(np.searchsorted(PER, r + 1e-9, side='right') - 1, 0, None)]


pob['p_reg'] = p_regular(pob.plazo.values.astype(float), pob.cuotas.values.astype(float))
w['p'] = w.id_credito.map(pob.set_index('id_credito').p_reg)
w['pend'] = (w.cu - w.pag).clip(lower=0)
w['venc_sig'] = w.pl0 - (w.pend - 1) * w.p
w['mora_venc'] = np.where((w.pend > 0) & (w.saldo > 0), 30 * np.maximum(0, w.Mes_Relativo - w.venc_sig), 0.0)
pob = pob.join(w.groupby('id_credito').mora_venc.max().rename('mora_max_venc'), on='id_credito')
pob['R2'] = (pob.mora_max_venc >= 90).astype(int)

# ================================================================ conciliación de las reglas
filas = [dict(tabla='tasa', regla=r, creditos=len(pob), positivos=int(pob[r].sum()),
              tasa_pct=round(100 * pob[r].mean(), 3)) for r in ['R0', 'R1', 'R2']]
for a, b in [('R0', 'R1'), ('R1', 'R2'), ('R0', 'R2')]:
    t = pd.crosstab(pob[a], pob[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    filas.append(dict(tabla='cruce', regla=f'{a} vs {b}', creditos=len(pob), ambos_1=int(t.loc[1, 1]),
                      solo_primera=int(t.loc[1, 0]), solo_segunda=int(t.loc[0, 1]), ambos_0=int(t.loc[0, 0])))
pd.DataFrame(filas).to_csv(DATOS / 'auditoria_conciliacion.csv', index=False, encoding='utf-8-sig')

# ================================================================ reinicios del contador
gw = w.groupby('id_credito')
w['d_pag'] = gw.pag.diff()
w['d_pend'] = gw.pend.diff()
w['d_saldo'] = gw.saldo.diff()
w['d_gracia'] = gw.periodo_gracia.diff()
w['d_plazo'] = gw.plazo.diff()
w['reinicio'] = w.d_pag < 0
pob['con_reinicio'] = pob.id_credito.isin(set(w.loc[w.reinicio, 'id_credito']))
pri_ev = w[w.mora >= 90].groupby('id_credito').k.min()
pri_re = w[w.reinicio].groupby('id_credito').k.min()
pos0 = pob[pob.R0 == 1].set_index('id_credito')
tras = pri_ev.reindex(pos0.index) >= pri_re.reindex(pos0.index)
cr = w[w.reinicio & w.id_credito.isin(pos0.index)]
nr = w[w.d_pag.notna() & ~w.reinicio]
R = [('Positivos de R0 (denominador)', len(pos0), 100.0),
     ('Con al menos un reinicio del contador en los 7 cortes', int(pos0.con_reinicio.sum()),
      100 * pos0.con_reinicio.mean()),
     ('   y el evento de R0 ocurre en el corte del reinicio o despues', int(tras.sum()), 100 * tras.mean()),
     ('   y ademas R2 = 0', int((tras & (pos0.R2 == 0)).sum()), 100 * (tras & (pos0.R2 == 0)).mean()),
     ('Cortes con reinicio entre positivos de R0', len(cr), 100.0),
     ('   la gracia registrada cambia', int((cr.d_gracia != 0).sum()), 100 * (cr.d_gracia != 0).mean()),
     ('   el saldo de capital baja', int((cr.d_saldo < -1000).sum()), 100 * (cr.d_saldo < -1000).mean()),
     ('   las cuotas pendientes no aumentan', int((cr.d_pend <= 0).sum()), 100 * (cr.d_pend <= 0).mean()),
     ('   el plazo registrado aumenta', int((cr.d_plazo > 0).sum()), 100 * (cr.d_plazo > 0).mean()),
     ('Referencia: cortes sin reinicio (toda la poblacion)', len(nr), 100.0),
     ('   la gracia registrada cambia', int((nr.d_gracia != 0).sum()), 100 * (nr.d_gracia != 0).mean()),
     ('   el saldo de capital baja', int((nr.d_saldo < -1000).sum()), 100 * (nr.d_saldo < -1000).mean())]
pd.DataFrame(R, columns=['concepto', 'creditos', 'pct']).round(2).to_csv(
    DATOS / 'auditoria_reinicios.csv', index=False, encoding='utf-8-sig')

# ================================================================ salidas del reporte
ult, pri = gw.last(), gw.first()
pob = pob.set_index('id_credito')
pob['k_ultimo'] = ult.k
pob['saldo_rel_ult'] = ult.saldo / pri.saldo
pob['mora_ult'] = ult.mora
pob['mora_venc_ult'] = ult.mora_venc
sal = pob[~pob.completo]
pd.DataFrame([
    ('Creditos de la poblacion', len(pob)),
    ('Dejan el reporte antes del corte 7', len(sal)),
    ('   con mas del 50 % del saldo inicial en el ultimo corte', int((sal.saldo_rel_ult > 0.5).sum())),
    ('   con 5-50 % del saldo', int(sal.saldo_rel_ult.between(0.05, 0.5).sum())),
    ('   con menos del 5 % del saldo', int((sal.saldo_rel_ult < 0.05).sum())),
    ('   con atraso calculado (R2) > 0 en el ultimo corte', int((sal.mora_venc_ult > 0).sum())),
    ('   positivos de R0 entre ellos', int(sal.R0.sum())),
    ('   positivos de R2 entre ellos', int(sal.R2.sum())),
], columns=['concepto', 'creditos']).to_csv(DATOS / 'auditoria_salidas.csv', index=False, encoding='utf-8-sig')

# ================================================================ complementos
# 1. tope de las pagadas en las vencidas: no cambia el atraso calculado
venc = np.floor(w.Mes_Relativo / w.per)
sin_tope = np.where(w.pag >= w.cu0, 0.0, np.maximum(0.0, w.Mes_Relativo - (w.pag + 1) * w.per) * 30)
registrar('1 tope', 'cortes evaluados (primeros 7)', len(w))
registrar('1 tope', 'cortes donde el tope actua (pagadas > vencidas)', int((w.pag > venc).sum()))
registrar('1 tope', 'cortes donde la mora cambia por el tope', int((np.abs(sin_tope - w.mora) > 1e-9).sum()))
# 2. reinicios frente a cambios del plan registrado (sobre todos los cortes de saldos, siete primeros)
S = P.sort_values(['id_credito', 'fecha_saldos']).copy()
S['k'] = S.groupby('id_credito').cumcount() + 1
S = S[S.k <= N]
gs = S.groupby('id_credito')
d_pag = gs.cuotas_pagadas.diff()
cambio = (gs.plazo.diff() != 0) | (gs.periodo_gracia.diff() != 0) | (gs.cuotas.diff() != 0)
t = d_pag.notna()
rein = d_pag < 0
cat = pd.Series(np.select([rein & cambio, rein & ~cambio, ~rein & cambio],
                          ['reinicio con cambio de plan', 'reinicio sin cambio de plan', 'cambio de plan sin reinicio'],
                          'sin cambio')[t.values]).value_counts()
for c in ['sin cambio', 'cambio de plan sin reinicio', 'reinicio con cambio de plan', 'reinicio sin cambio de plan']:
    registrar('2 transiciones', c, int(cat.get(c, 0)))
# 3. variante con el calendario de cada corte sobre la subpoblación con siete cortes y cuotas vencidas


def subpoblacion(p):
    """Créditos con siete cortes, al menos una cuota vencida y periodicidad de hasta 18 meses."""
    q = p[p.k <= N].groupby('id_credito').agg(obs=('k', 'max'), mora_max=('mora', 'max'), esp=('esp', 'max'),
                                              per_y=('per', 'first'))
    q = q[(q.obs >= N) & (q.esp >= 1) & q.per_y.notna() & (q.per_y.round(0) <= 18)]
    return (q.mora_max >= 90).astype(int).rename('Y')


yD, yA = subpoblacion(pD), subpoblacion(calendario(P, 'A'))
m = pd.concat([yD.rename('Y_D'), yA.rename('Y_A')], axis=1)
comunes = m.dropna()
tt = pd.crosstab(comunes.Y_D, comunes.Y_A)
for concepto, valor in [('creditos con calendario del desembolso', len(yD)), ('creditos con calendario de cada corte', len(yA)),
                        ('tasa con calendario del desembolso (%)', round(100 * yD.mean(), 3)),
                        ('tasa con calendario de cada corte (%)', round(100 * yA.mean(), 3)),
                        ('solo con calendario de cada corte', int(m.Y_D.isna().sum())),
                        ('solo con calendario del desembolso', int(m.Y_A.isna().sum())),
                        ('incumplido solo con el calendario del desembolso', int(tt.loc[1, 0])),
                        ('incumplido solo con el calendario de cada corte', int(tt.loc[0, 1])),
                        ('incumplido con ambos', int(tt.loc[1, 1]))]:
    registrar('3 variante de calendario', concepto, valor)
# 4. eventos al salir frente a eventos en algún corte (6,90 % frente a 7,15 %)
comp = pob[pob.completo]
registrar('4 eventos y salidas', 'positivos entre los de 7 cortes', int(comp.R0.sum()))
registrar('4 eventos y salidas', 'salen antes con >= 90 dias en el ultimo corte', int((sal.mora_ult >= 90).sum()))
registrar('4 eventos y salidas', 'salen antes con >= 90 dias en algun corte', int(sal.R0.sum()))
registrar('4 eventos y salidas', 'tasa con eventos al salir (%)',
          round(100 * (comp.R0.sum() + (sal.mora_ult >= 90).sum()) / len(pob), 3))
registrar('4 eventos y salidas', 'tasa con eventos en algun corte (%)', round(100 * pob.R0.mean(), 3))
pd.DataFrame(complementos).to_csv(DATOS / 'auditoria_complementos.csv', index=False, encoding='utf-8-sig')

# ================================================================ indicadores sin plazo ni cuotas (D.7)


def estancado(base, L, tope, tras_pago=False):
    """El contador base no avanza durante L cortes con el crédito vigente y cuotas pendientes."""
    gg = w.groupby('id_credito')
    f = ((gg.k.shift(-L) == w.k + L) & (gg[base].shift(-L) <= w[base]) & (w[base] < w[tope])
         & (gg.saldo.shift(-L) > 0))
    if tras_pago:
        f &= w[base] > 0
    return f.groupby(w.id_credito).max().reindex(pob.index).fillna(False).astype(int)


pob['estanc9_contador'] = estancado('pag', 3, 'cu')
pob['estanc12_contador'] = estancado('pag', 4, 'cu')
pob['estanc9_pendientes'] = estancado('pag_tot', 3, 'cu0')
pob['estanc12_pendientes'] = estancado('pag_tot', 4, 'cu0')
pob['estanc9_pend_tras_pago'] = estancado('pag_tot', 3, 'cu0', tras_pago=True)


def kappa(a, b):
    t = pd.crosstab(a, b).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    n = len(a)
    po = (t.loc[1, 1] + t.loc[0, 0]) / n
    pe = (t.loc[1].sum() * t[1].sum() + t.loc[0].sum() * t[0].sum()) / n ** 2
    return 100 * po, (po - pe) / (1 - pe)


ac, kp = kappa(pob.R0, pob.estanc9_contador)
anual = pob.p_reg == 12
pd.DataFrame([
    ('contador sin avance 9 meses: tasa (%)', round(100 * pob.estanc9_contador.mean(), 3)),
    ('   acuerdo con R0 (%)', round(ac, 1)), ('   kappa con R0', round(kp, 2)),
    ('pendientes sin avance 9 meses: tasa (%)', round(100 * pob.estanc9_pendientes.mean(), 3)),
    ('   entre planes anuales (%)', round(100 * pob.loc[anual, 'estanc9_pendientes'].mean(), 1)),
    ('pendientes sin avance 12 meses: tasa (%)', round(100 * pob.estanc12_pendientes.mean(), 3)),
    ('pendientes sin avance 9 meses, despues del primer pago: tasa (%)',
     round(100 * pob.estanc9_pend_tras_pago.mean(), 3)),
], columns=['indicador', 'valor']).to_csv(DATOS / 'auditoria_sin_plazo.csv', index=False, encoding='utf-8-sig')

# ================================================================ concordancia con la periodicidad de indexación
REF = {'Mensual': 1.0, 'Trimestral': 3.0, 'Semestral': 6.0, 'Semanal': 0.25, 'Diaria': 1 / 30}
cc = pob[pob.completo & pob.per_y.notna()].copy()
cc['ref'] = cc.periodicidad_tasa_indexacion.map(REF)
pd.DataFrame([dict(periodicidad=n, creditos=len(x), sin_referencia=int(x.ref.isna().sum()),
                   concuerda_tol_0_5=round(100 * np.isclose(x.per_y, x.ref, atol=0.5).mean(), 1))
              for n, x in list(cc.groupby('periodicidad_tasa_indexacion')) + [('Total', cc)]]).to_csv(
    DATOS / 'auditoria_concordancia.csv', index=False, encoding='utf-8-sig')

# ================================================================ enlace de las salidas con normalizaciones
NOR = pd.read_parquet(DATOS / 'auditoria_normalizaciones.parquet')
CL = ['cod_municipio', 'tipo_cartera', 'tipo_intermediario', 'grupo_prod', 'tipo_persona', 'sexo', 'cadena']
for x in (NOR, pob):
    x['grupo_prod'] = x.tipo_productor.astype(str).str.replace(r'^Pequeño.*', 'Pequeño', regex=True)
todo = P.groupby('id_credito').agg(fecha_salida=('fecha_saldos', 'last'), saldo_salida=('valor_saldo', 'last'))
sale = todo[todo.fecha_salida < ULTIMO_CORTE]                     # salidas reales: no siguen en el último corte


def enlazar(cand):
    """Normalizaciones con los mismos atributos, desembolsadas entre dos meses antes y tres meses
    después de la salida y por un monto de 0,8 a 1,5 veces el último saldo."""
    m = cand.reset_index().merge(NOR[CL + ['id_credito', 'fecha_credito', 'valor_credito']]
                                 .rename(columns={'id_credito': 'id_norm'}), on=CL)
    ok = ((m.fecha_credito > m.fecha_salida - pd.DateOffset(months=2))
          & (m.fecha_credito <= m.fecha_salida + pd.DateOffset(months=3))
          & m.valor_credito.between(0.8 * m.saldo_salida, 1.5 * m.saldo_salida) & (m.id_norm != m.id_credito))
    return m[ok].groupby('id_credito').id_norm.nunique()


cand_sal = sale.join(pob[CL])
plc = P[P.id_credito.isin(todo.index[todo.fecha_salida >= ULTIMO_CORTE])].copy()
plc['k'] = plc.groupby('id_credito').cumcount() + 1
plc = plc[plc.k == 4].set_index('id_credito')[['fecha_saldos', 'valor_saldo']]
plc = plc.rename(columns={'fecha_saldos': 'fecha_salida', 'valor_saldo': 'saldo_salida'}).join(pob[CL])
filas = []
for nombre, cand in [('salidas del reporte', cand_sal),
                     ('   de ellas, antes del corte 7', cand_sal[cand_sal.index.isin(sal.index)]),
                     ('placebo: siguen en el reporte (salida ficticia en el corte 4)', plc)]:
    n = enlazar(cand)
    filas.append(dict(grupo=nombre, creditos=len(cand), con_enlace=len(n), pct=round(100 * len(n) / len(cand), 1)))
pd.DataFrame(filas).to_csv(DATOS / 'auditoria_enlace.csv', index=False, encoding='utf-8-sig')

# ================================================================ guardar
pob = pob.reset_index()
pob.to_parquet(DATOS / 'auditoria_creditos.parquet', index=False)
w[['id_credito', 'k', 'fecha_saldos', 'Mes_Relativo', 'cu', 'pag', 'pend', 'saldo', 'periodo_gracia', 'plazo', 'per',
   'venc_sig', 'mora', 'mora_rec', 'mora_venc']].to_parquet(DATOS / 'auditoria_panel7.parquet', index=False)
for f in ['conciliacion', 'reinicios', 'salidas', 'complementos', 'sin_plazo', 'concordancia', 'enlace']:
    print(f'\n== {f}')
    print(pd.read_csv(DATOS / f'auditoria_{f}.csv').to_string(index=False))

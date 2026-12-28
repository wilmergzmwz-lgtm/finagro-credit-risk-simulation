# -*- coding: utf-8 -*-
"""
A1. Datos de la auditoría de la variable respuesta (Sección 6.2 y Apéndice D).
==============================================================================
Construye, solo a partir de los archivos públicos de FINAGRO:

  datos/auditoria_poblacion.parquet   población de la auditoría: créditos desembolsados entre
                                      enero de 2023 y septiembre de 2024, sin normalizaciones ni
                                      cadenas no agropecuarias, con plazo mayor de 24 meses y con
                                      al menos un corte de saldos posterior al mes del desembolso
                                      (406 188)
  datos/auditoria_panel.parquet       cortes de saldos de esos créditos desde el primer cierre
                                      trimestral posterior al mes del desembolso, con el mes
                                      relativo al desembolso
  datos/auditoria_sin_cortes.csv      candidatos sin cortes evaluables y su motivo
  datos/auditoria_normalizaciones.parquet
                                      primera aparición en los saldos de cada operación de
                                      normalización de cartera desembolsada desde 2023 (para
                                      el enlace con las salidas del reporte)

La población se ordena por identificador de crédito: el sorteo de la muestra de casos
(script A3) depende de ese orden. Lectura de los 14 archivos de saldos: unos 15 minutos.
Uso:  python a1_auditoria_datos.py
"""
import pandas as pd

from configuracion import (CADENAS_EXCLUIDAS, DATOS, PERIODO, PLAZO_MINIMO, archivos_desembolsos,
                           archivos_saldos, leer_csv, trimestre)

ATRIBUTOS = ['cod_municipio', 'tipo_cartera', 'tipo_intermediario', 'tipo_productor', 'tipo_persona', 'sexo',
             'cadena']

# ---------------------------------------------------------------- candidatos desde los desembolsos
cols_d = ['id_credito', 'fecha_credito', 'linea_credito', 'cadena', 'plazo', 'cuotas', 'periodo_gracia',
          'periodicidad_tasa_indexacion'] + [c for c in ATRIBUTOS if c != 'cadena']
U = pd.concat([leer_csv(f, usecols=cols_d) for f in archivos_desembolsos()], ignore_index=True)
U['fecha_credito'] = pd.to_datetime(U.fecha_credito)
assert U.id_credito.is_unique, 'los archivos de desembolsos no deberían repetir identificadores'
c = U[(U.fecha_credito >= PERIODO[0]) & (U.fecha_credito <= PERIODO[1])]
c = c[~c.linea_credito.str.contains('Normaliz', na=False)]
c = c[~c.cadena.isin(CADENAS_EXCLUIDAS)]
c = c[c.plazo > PLAZO_MINIMO].copy()
print(f'Desembolsos: {len(U):,} | candidatos (período, sin normalización ni cadenas excluidas, '
      f'plazo > {PLAZO_MINIMO}): {len(c):,}', flush=True)
ids = set(c.id_credito)

# ---------------------------------------------------------------- saldos: panel y normalizaciones
cols_s = ['id_credito', 'fecha_credito', 'fecha_saldos', 'valor_saldo', 'plazo', 'periodo_gracia', 'cuotas',
          'cuotas_pagadas', 'linea_credito', 'valor_credito'] + ATRIBUTOS
panel, norm, vistos = [], [], set()
for f in archivos_saldos():
    for ch in leer_csv(f, usecols=cols_s, chunksize=1_000_000):
        panel.append(ch.loc[ch.id_credito.isin(ids), ['id_credito', 'fecha_credito', 'fecha_saldos', 'valor_saldo',
                                                      'plazo', 'periodo_gracia', 'cuotas', 'cuotas_pagadas']])
        n = ch[(ch.linea_credito == 'Normalización de Cartera') & (ch.fecha_credito >= '2023-01-01')
               & ~ch.id_credito.isin(vistos)].drop_duplicates('id_credito')
        vistos.update(n.id_credito)
        norm.append(n[['id_credito', 'fecha_credito', 'valor_credito'] + ATRIBUTOS])
    print(f'  {f.name}: {sum(len(p) for p in panel):,} registros de la población', flush=True)
P = pd.concat(panel, ignore_index=True)
P['fecha_credito'] = pd.to_datetime(P.fecha_credito)
P['fecha_saldos'] = pd.to_datetime(P.fecha_saldos)
P['Mes_Relativo'] = ((P.fecha_saldos.dt.year - P.fecha_credito.dt.year) * 12
                     + P.fecha_saldos.dt.month - P.fecha_credito.dt.month).astype('int32')
# Los cortes se cuentan desde el primer cierre trimestral posterior al mes del desembolso: en el
# cierre del mismo mes ninguna cuota ha vencido. Los créditos que solo aparecen en ese cierre no
# tienen cortes evaluables y quedan fuera de la población de la auditoría.
solo_mes0 = set(P.id_credito) - set(P.loc[P.Mes_Relativo >= 1, 'id_credito'])
nunca = ids - set(P.id_credito)
P = P[P.Mes_Relativo >= 1]
dup = P.duplicated(['id_credito', 'fecha_saldos']).sum()
assert dup == 0, f'{dup} registros repetidos por crédito y corte'
P = P.sort_values(['id_credito', 'fecha_saldos']).reset_index(drop=True)
P.drop(columns='fecha_credito').to_parquet(DATOS / 'auditoria_panel.parquet', index=False)

N = pd.concat(norm, ignore_index=True)
N['fecha_credito'] = pd.to_datetime(N.fecha_credito)
N.to_parquet(DATOS / 'auditoria_normalizaciones.parquet', index=False)

# ---------------------------------------------------------------- población de la auditoría
pob = c[c.id_credito.isin(set(P.id_credito))].copy()
pob['trimestre_orig'] = trimestre(pob.fecha_credito)
pob = pob.drop(columns=['linea_credito']).sort_values('id_credito').reset_index(drop=True)
pob.to_parquet(DATOS / 'auditoria_poblacion.parquet', index=False)
print(f'\nPoblación de la auditoría: {len(pob):,} créditos. Candidatos excluidos por falta de cortes '
      f'evaluables: {len(c) - len(pob):,} ({len(nunca):,} nunca aparecen en los saldos y {len(solo_mes0):,} solo '
      'en el cierre del mes del desembolso)')
pd.DataFrame({'id_credito': sorted(nunca | solo_mes0),
              'motivo': ['nunca en saldos' if i in nunca else 'solo en el cierre del mes del desembolso'
                         for i in sorted(nunca | solo_mes0)]}).to_csv(DATOS / 'auditoria_sin_cortes.csv', index=False)
print(f'Panel: {len(P):,} cortes; normalizaciones desde 2023: {len(N):,}')
print('Guardado: datos/auditoria_poblacion.parquet, datos/auditoria_panel.parquet, '
      'datos/auditoria_normalizaciones.parquet')

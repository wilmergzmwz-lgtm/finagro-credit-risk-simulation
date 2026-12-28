# -*- coding: utf-8 -*-
"""
B1. Base de análisis del estudio semisintético (Sección 6.3 y Apéndice C).
==========================================================================
La base se construye desde los archivos públicos de DESEMBOLSOS de FINAGRO, con una fila por
crédito. Como la respuesta se simula, no se exige que el crédito aparezca en el reporte de saldos.
Cada exclusión se justifica por alcance o por calidad de las covariables:

  P0  registros de los archivos de desembolsos 2023T1-2024T4
  P1  créditos únicos
  P2  período de estudio: desembolsos de 2023-01-01 a 2024-09-30
  F1  sin normalizaciones de cartera (novedad sobre una operación existente)
  F2  sin cadenas no agropecuarias (Microcrédito, Artesanías, Turismo Rural)
  E1  plazo mayor de 24 meses
  Q1  covariables válidas (valor > 0, plazo > 0, cuotas >= 1, sin faltantes)

Covariables (13): valor_credito, plazo, cuotas, puntos_adicionales, indicador_lec, nuevo,
tipo_cartera, tipo_productor (homologado), periodicidad_tasa_indexacion, cadena, eslabon_cadena,
cod_destino, codigo_dane_depto. Particiones por cosecha: entrenamiento 2023Q1-2024Q1,
validación 2024Q2 y prueba 2024Q3.

Salidas (datos/):
  v3_e3_base.parquet        base de análisis (identificador, cosecha, partición y 13 covariables)
  v3_e3_flujo.csv           flujo de la población (Tabla 6.3)
  v3_e3_composicion.csv     composición de lo retenido frente a lo excluido
  v3_e3_particiones.csv     fechas, tamaños y huella de los identificadores de cada partición
  v3_e3_productor.csv       tipo de productor por mes (cambio de taxonomía de febrero de 2023)
  v3_e3_relacion_auditoria.csv
                            relación por identificador con la población de la auditoría
  v3_e3_huellas.csv         SHA-256 de cada archivo fuente y de la base
Uso:  python b1_base.py
"""
import hashlib

import numpy as np
import pandas as pd

from configuracion import CADENAS_EXCLUIDAS, DATOS, PERIODO, PLAZO_MINIMO, archivos_desembolsos, leer_csv

D = DATOS
COV = ['valor_credito', 'plazo', 'cuotas', 'puntos_adicionales', 'indicador_lec', 'nuevo', 'tipo_cartera',
       'tipo_productor', 'periodicidad_tasa_indexacion', 'cadena', 'eslabon_cadena', 'cod_destino',
       'codigo_dane_depto']
PART = {'2023Q1': 'entrenamiento', '2023Q2': 'entrenamiento', '2023Q3': 'entrenamiento',
        '2023Q4': 'entrenamiento', '2024Q1': 'entrenamiento', '2024Q2': 'validacion', '2024Q3': 'prueba'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- lectura
partes, huellas = [], []
for f in archivos_desembolsos():
    x = leer_csv(f)
    x['archivo'] = f.name
    partes.append(x)
    huellas.append(dict(archivo=f.name, registros=len(x), sha256=sha(f)))
U = pd.concat(partes, ignore_index=True)
U['fecha_credito'] = pd.to_datetime(U.fecha_credito)
flujo = [('P0 registros en los archivos de desembolsos 2023T1-2024T4', len(U))]
U = U.sort_values(['id_credito', 'fecha_credito']).drop_duplicates('id_credito', keep='first')
flujo.append(('P1 creditos unicos', len(U)))
U = U[(U.fecha_credito >= PERIODO[0]) & (U.fecha_credito <= PERIODO[1])]
flujo.append(('P2 periodo 2023-01-01 a 2024-09-30', len(U)))
U['etapa'] = 'retenido'
U.loc[U.linea_credito.str.contains('Normaliz', na=False), 'etapa'] = 'F1 normalizacion'
U.loc[(U.etapa == 'retenido') & U.cadena.isin(CADENAS_EXCLUIDAS), 'etapa'] = 'F2 cadena no agropecuaria'
U.loc[(U.etapa == 'retenido') & (U.plazo <= PLAZO_MINIMO), 'etapa'] = 'E1 plazo <= 24 meses'

# covariables
U['codigo_dane_depto'] = (U.cod_municipio // 1000).astype('Int64')
U['tipo_productor_original'] = U.tipo_productor
U['tipo_productor'] = U.tipo_productor.astype(str).str.replace(r'^Pequeño.*', 'Pequeño', regex=True)
mala = (U.valor_credito <= 0) | (U.plazo <= 0) | (U.cuotas < 1) | U[COV].isna().any(axis=1)
U.loc[(U.etapa == 'retenido') & mala, 'etapa'] = 'Q1 calidad de covariables'
for e in ['F1 normalizacion', 'F2 cadena no agropecuaria', 'E1 plazo <= 24 meses', 'Q1 calidad de covariables']:
    flujo.append((f'   excluidos por {e}', int((U.etapa == e).sum())))
B = U[U.etapa == 'retenido'].copy()
flujo.append(('Poblacion de estudio', len(B)))
F = pd.DataFrame(flujo, columns=['etapa', 'creditos'])
F.to_csv(D / 'v3_e3_flujo.csv', index=False, encoding='utf-8-sig')
print(F.to_string(index=False))

# ---------------------------------------------------------------- tipo de productor por mes
pm = pd.crosstab(U.fecha_credito.dt.to_period('M'), U.tipo_productor_original, normalize='index').mul(100).round(1)
pm.to_csv(D / 'v3_e3_productor.csv', encoding='utf-8-sig')

# ---------------------------------------------------------------- cosecha y particiones
B['cosecha'] = B.fecha_credito.dt.to_period('Q').astype(str)
B['particion'] = B.cosecha.map(PART)
assert B.particion.notna().all()
B = B[['id_credito', 'fecha_credito', 'cosecha', 'particion'] + COV].sort_values('id_credito').reset_index(drop=True)
B.to_parquet(D / 'v3_e3_base.parquet', index=False)
huellas.append(dict(archivo='datos/v3_e3_base.parquet', registros=len(B), sha256=sha(D / 'v3_e3_base.parquet')))
P = []
for p, x in B.groupby('particion'):
    ids = ','.join(map(str, sorted(x.id_credito)))
    P.append(dict(particion=p, cosechas='-'.join(sorted(x.cosecha.unique())[::max(1, x.cosecha.nunique() - 1)]),
                  desde=x.fecha_credito.min().date(), hasta=x.fecha_credito.max().date(), creditos=len(x),
                  sha256_ids=hashlib.sha256(ids.encode()).hexdigest()))
pd.DataFrame(P).to_csv(D / 'v3_e3_particiones.csv', index=False, encoding='utf-8-sig')
print(B.groupby('cosecha').size().to_string())

# ---------------------------------------------------------------- composición de retenidos y excluidos
U['ret'] = (U.etapa == 'retenido').astype(int)
U['log_valor'] = np.log(U.valor_credito.clip(lower=1))
top = U.cadena.value_counts().index[:10]
U['cadena_g'] = np.where(U.cadena.isin(top), U.cadena, 'Otras')
filas = []
for var in ['tipo_cartera', 'tipo_productor', 'cadena_g']:
    for cat in U[var].dropna().unique():
        p1 = ((np.where(B.cadena.isin(top), B.cadena, 'Otras') == cat) if var == 'cadena_g'
              else B[var].isin([cat])).mean()
        p0 = (U.loc[U.ret == 0, var] == cat).mean()
        filas.append(dict(variable=var, categoria=cat, universo=int((U[var] == cat).sum()), pct_retenidos=100 * p1,
                          pct_excluidos=100 * p0,
                          dif_estandarizada=(p1 - p0) / np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
                          if 0 < p1 + p0 < 2 else np.nan))
for var in ['log_valor', 'plazo']:
    a = np.log(B.valor_credito) if var == 'log_valor' else B.plazo
    b = U.loc[U.ret == 0, var]
    filas.append(dict(variable=var, categoria='media', universo=len(U), pct_retenidos=a.mean(), pct_excluidos=b.mean(),
                      dif_estandarizada=(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)))
pd.DataFrame(filas).to_csv(D / 'v3_e3_composicion.csv', index=False, encoding='utf-8-sig')

# ---------------------------------------------------------------- relación con la población de la auditoría
fa = D / 'auditoria_poblacion.parquet'
if fa.exists():
    aud = set(pd.read_parquet(fa, columns=['id_credito']).id_credito)
    base = set(B.id_credito)
    sin = pd.read_csv(D / 'auditoria_sin_cortes.csv').set_index('id_credito').motivo
    solo_base = base - aud
    rel = [('Poblacion de estudio', len(base)), ('Poblacion de la auditoria', len(aud)),
           ('Comunes', len(base & aud)), ('Solo en la poblacion de estudio', len(solo_base)),
           ('   nunca aparecen en el reporte de saldos', int((sin.reindex(list(solo_base)) == 'nunca en saldos').sum())),
           ('   solo en el cierre del mes del desembolso',
            int((sin.reindex(list(solo_base)) == 'solo en el cierre del mes del desembolso').sum())),
           ('Solo en la auditoria (calidad de covariables)', len(aud - base))]
    pd.DataFrame(rel, columns=['concepto', 'creditos']).to_csv(D / 'v3_e3_relacion_auditoria.csv', index=False,
                                                                encoding='utf-8-sig')
    print(pd.DataFrame(rel, columns=['concepto', 'creditos']).to_string(index=False))
else:
    print('Aviso: falta datos/auditoria_poblacion.parquet (script A1); no se calcula la relación con la auditoría')
pd.DataFrame(huellas).to_csv(D / 'v3_e3_huellas.csv', index=False, encoding='utf-8-sig')

# -*- coding: utf-8 -*-
"""
B2. Diccionario corregido y tabla de transformaciones (tarea 3.14).
Lee la base congelada y documenta, por covariable: fuente, campo oficial, unidad, momento de
disponibilidad, significado, transformacion, datos con que se aprende y tratamiento de valores
nuevos. Salida: datos/v3_e3_diccionario.csv
"""
import sys

import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
from configuracion import DATOS as D
B = pd.read_parquet(D / 'v3_e3_base.parquet')
tr = B[B.particion == 'entrenamiento']

CAT_REGLA = ('One-hot aprendido en entrenamiento; categorias con menos de 50 creditos en entrenamiento y '
             'categorias nuevas en validacion o prueba se asignan a "otra"')
NUM_REGLA = 'Estandarizacion con media y desviacion de entrenamiento; en el GLM flexible, splines con nodos en cuantiles de entrenamiento'
filas = [
    ('valor_credito', 'v0115', 'Pesos (COP)', 'Desembolso', 'Valor del credito de la operacion financiada',
     'Logaritmo natural; ' + NUM_REGLA),
    ('plazo', 'v0117', 'Meses', 'Condicion negociada al aprobar', 'Plazo de la operacion', NUM_REGLA),
    ('cuotas', 'v0119', 'Numero', 'Condicion negociada al aprobar',
     'Cuotas pactadas en las que se cobran intereses. No se divide por el plazo: los planes pueden ser por tramos',
     NUM_REGLA),
    ('puntos_adicionales', 'v0123', 'Puntos porcentuales', 'Condicion negociada al aprobar',
     'Puntos adicionales a la tasa de indexacion', NUM_REGLA),
    ('indicador_lec', 'v0126', 'Indicador 0/1', 'Desembolso', 'Beneficiario de subsidio nacional del MADR (LEC)',
     'Se usa tal cual (0/1)'),
    ('nuevo', 'v0128', 'Indicador 0/1', 'Solicitud',
     'Primera operacion de credito del beneficiario desde el ano 2000 segun el registro de FINAGRO (no equivale a cliente nuevo del intermediario)',
     'Se usa tal cual (0/1)'),
    ('tipo_cartera', 'v0105', 'Categoria', 'Desembolso',
     'Origen de los recursos: redescuento (FINAGRO), sustitutiva o agropecuaria (recursos propios del intermediario)', CAT_REGLA),
    ('tipo_productor', 'v0107', 'Categoria', 'Solicitud',
     'Clasificacion de la Comision Nacional de Credito Agropecuario. Homologada: "Pequeno ppib" (vigente desde feb-2023) y "Pequeno" se agrupan en "Pequeno"',
     'Homologacion previa; ' + CAT_REGLA),
    ('periodicidad_tasa_indexacion', 'v0122', 'Categoria', 'Condicion negociada al aprobar',
     'Periodicidad de la tasa IBR a la que se indexa el credito. NO es la frecuencia de pago', CAT_REGLA),
    ('cadena', 'v0113', 'Categoria', 'Solicitud', 'Cadena productiva principal financiada', CAT_REGLA),
    ('eslabon_cadena', 'v0114', 'Categoria', 'Solicitud', 'Etapa de la cadena productiva', CAT_REGLA),
    ('cod_destino', 'v0111', 'Categoria (codigo)', 'Solicitud', 'Codigo del destino del credito', CAT_REGLA),
    ('codigo_dane_depto', 'v0104 (derivado)', 'Categoria (codigo DANE)', 'Solicitud',
     'Departamento: codigo DANE del municipio dividido entre 1 000', CAT_REGLA),
]
R = pd.DataFrame(filas, columns=['variable', 'campo_oficial', 'unidad', 'momento', 'significado', 'transformacion'])
R['fuente'] = 'Desembolsos de credito FINAGRO 2023T1-2024T3 (diccionario version 2025-01)'
R['aprendida_con'] = 'Entrenamiento (2023Q1-2024Q1)'
R['uso'] = 'Covariable de los cuatro modelos; candidata para el generador'
info = []
for v in R.variable:
    s = tr[v]
    if s.dtype == object or v in ('cod_destino', 'codigo_dane_depto', 'tipo_cartera'):
        vc = s.value_counts()
        info.append(f'{len(vc)} categorias en entrenamiento; {int((vc < 50).sum())} con menos de 50 creditos')
    else:
        info.append(f'min {s.min():,.2f}; mediana {s.median():,.2f}; max {s.max():,.2f}')
R['resumen_entrenamiento'] = info
R.to_csv(D / 'v3_e3_diccionario.csv', index=False, encoding='utf-8-sig')
print(R[['variable', 'momento', 'resumen_entrenamiento']].to_string(index=False))

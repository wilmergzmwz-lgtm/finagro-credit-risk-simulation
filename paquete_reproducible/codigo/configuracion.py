# -*- coding: utf-8 -*-
"""
Configuración común del paquete reproducible.
=============================================
Todas las rutas son relativas a la carpeta del paquete, de modo que el código corre en cualquier
equipo sin modificarse. Los archivos públicos de FINAGRO se buscan en la carpeta datos_finagro/
del paquete; si están en otro lugar, se indica con la variable de entorno FINAGRO_DATOS.

Estructura:
    paquete_reproducible/
        codigo/             scripts (este archivo incluido)
        datos_finagro/      archivos descargados de FINAGRO (no se redistribuyen)
        datos/              resultados intermedios y por réplica
        resultados/tablas/  tablas en LaTeX que usa la tesis
        resultados/figuras/ figuras que usa la tesis
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

RAIZ = Path(__file__).resolve().parent.parent
FINAGRO = Path(os.environ.get('FINAGRO_DATOS', RAIZ / 'datos_finagro'))
DATOS = RAIZ / 'datos'
TABLAS = RAIZ / 'resultados' / 'tablas'
FIGURAS = RAIZ / 'resultados' / 'figuras'
for _p in (DATOS, TABLAS, FIGURAS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- definiciones del estudio
PERIODO = ('2023-01-01', '2024-09-30')                 # siete cosechas trimestrales
CADENAS_EXCLUIDAS = ['Microcrédito', 'Artesanias', 'Artesanías', 'Turismo Rural']
PLAZO_MINIMO = 24                                      # plazo > 24 meses: mediano y largo plazo
CORTES_AUDITORIA = 7                                   # primeros siete cortes trimestrales (21 meses)
COSECHAS = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3']

# ---------------------------------------------------------------- archivos de FINAGRO

TRIM_DESEMBOLSOS = [f'{a}T{t}' for a in (2023, 2024) for t in (1, 2, 3, 4)]                    # 8 archivos
TRIM_SALDOS = [f'{a}T{t}' for a in (2023, 2024, 2025) for t in (1, 2, 3, 4)] + ['2026T1', '2026T2']  # 14
PORTAL = 'https://www.finagro.com.co/estadisticas/microdatos/credito'


def _archivos(prefijo, trimestres, nombre):
    """Busca un archivo por trimestre (p. ej. Desembolsos_Crédito_2023T1.csv) en FINAGRO y sus subcarpetas.
    No distingue mayúsculas, admite cualquier texto entre el prefijo y el trimestre e ignora los
    trimestres que el estudio no usa."""
    patron = re.compile(rf'^{prefijo}.*?(20\d\dT[1-4])\.csv$', re.IGNORECASE)
    hallados = {}
    if FINAGRO.is_dir():
        for p in sorted(FINAGRO.rglob('*')):
            m = patron.match(p.name)
            if p.is_file() and m and m.group(1).upper() in trimestres:
                hallados.setdefault(m.group(1).upper(), []).append(p)
    repetidos = {t: v for t, v in hallados.items() if len(v) > 1}
    if repetidos:
        raise FileExistsError(f'Hay más de un archivo de {nombre} para el mismo trimestre: '
                              + '; '.join(f'{t}: {", ".join(str(x) for x in v)}' for t, v in repetidos.items()))
    faltan = [t for t in trimestres if t not in hallados]
    if faltan:
        zips = sorted(p.name for p in FINAGRO.rglob('*.zip')) if FINAGRO.is_dir() else []
        raise FileNotFoundError(
            f'Faltan {len(faltan)} de {len(trimestres)} archivos de {nombre} en {FINAGRO}: {", ".join(faltan)}. '
            f'Descárguelos de {PORTAL} y colóquelos en datos_finagro/ (véase datos_finagro/LEEME.txt), '
            'o indique su ubicación con la variable de entorno FINAGRO_DATOS.'
            + (f' Hay archivos comprimidos sin descomprimir: {", ".join(zips)}.' if zips else ''))
    return [hallados[t][0] for t in trimestres]


def archivos_desembolsos():
    return _archivos('desembolsos', TRIM_DESEMBOLSOS, 'desembolsos')


def archivos_saldos():
    return _archivos('saldos', TRIM_SALDOS, 'saldos de cartera')


def hay_datos_finagro():
    """True si están los 22 archivos de FINAGRO; si no, imprime qué falta y cómo obtenerlo."""
    try:
        archivos_desembolsos()
        archivos_saldos()
        return True
    except (FileNotFoundError, FileExistsError) as e:
        print(e)
        return False


def codificacion(ruta):
    """Codificación de un archivo de FINAGRO. Los oficiales vienen en UTF-16; si un archivo se
    guardó de nuevo con otra codificación, se reconoce porque su encabezado incluye id_credito."""
    for cod in ('utf-16', 'utf-8-sig', 'latin-1'):
        try:
            if 'id_credito' in pd.read_csv(ruta, encoding=cod, nrows=5).columns:
                return cod
        except (UnicodeError, UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError(f'{ruta} no tiene la columna id_credito con las codificaciones UTF-16, UTF-8 ni Latin-1')


def leer_csv(ruta, **kw):
    """Lee un archivo de FINAGRO (admite usecols y chunksize)."""
    return pd.read_csv(ruta, encoding=codificacion(ruta), low_memory=False, **kw)


def trimestre(fechas):
    """Cosecha trimestral en el formato 2023Q1."""
    return pd.to_datetime(fechas).dt.to_period('Q').astype(str)

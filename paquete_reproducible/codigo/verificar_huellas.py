# -*- coding: utf-8 -*-
"""
Verificación del paquete en dos niveles (el tercero, re-entrenamiento, está en comprobacion_corta.py).
====================================================================================================
Nivel 1. INTEGRIDAD de lo recibido (huellas SHA-256; exige igualdad byte a byte):
  1a. los diez archivos del registro congelado antes de las réplicas finales (25-oct-2026 18:58):
      protocolo, cuatro archivos de datos y cinco scripts (evidencia_original/registro_congelado/);
  1b. cada archivo del paquete frente a su manifiesto (manifiesto_paquete.csv);
  1c. con --finagro, los 22 archivos descargados de FINAGRO frente a los que usó la tesis.
  Se aplica a los archivos TAL COMO SE RECIBEN. Un script que vuelve a escribir un archivo puede cambiar su huella
  sin cambiar su contenido (saltos de línea, representación de decimales); para eso está el nivel 2.

Nivel 2. EQUIVALENCIA NUMÉRICA de lo regenerado (--equivalencia):
  2a. cada archivo de datos/ frente a la copia de referencia (referencia_local/, creada con --referencia a partir de
      los archivos recibidos y solo si pasan el nivel 1): mismas columnas, mismo número de filas, igualdad exacta
      del contenido no numérico y valores numéricos dentro de las tolerancias RTOL y ATOL;
  2b. cada tabla de resultados/tablas/ frente a la que incluye la tesis (evidencia_original/tablas_tesis/): igualdad
      exacta del texto, sin contar las líneas de comentario de LaTeX (las que empiezan por %);
  2c. las figuras no se comparan (son imágenes).

Uso:  python verificar_huellas.py                   nivel 1 (1a y 1b)
      python verificar_huellas.py --finagro         nivel 1 con los archivos de FINAGRO (toma unos minutos)
      python verificar_huellas.py --referencia      guarda la copia de referencia de datos/ (si pasa el nivel 1)
      python verificar_huellas.py --equivalencia    nivel 2
      python verificar_huellas.py --crear           reescribe los manifiestos (solo para el autor)
"""
import hashlib
import json
import shutil
import sys

import numpy as np
import pandas as pd

from configuracion import DATOS, RAIZ, TABLAS, archivos_desembolsos, archivos_saldos, hay_datos_finagro

RTOL, ATOL = 1e-9, 1e-12                     # tolerancias relativa y absoluta del nivel 2
EVIDENCIA = RAIZ / 'evidencia_original'
REGISTRO = EVIDENCIA / 'registro_congelado' / 'v3_e5_registro.json'
MANIFIESTO = RAIZ / 'manifiesto_paquete.csv'
MANIFIESTO_FINAGRO = DATOS / 'finagro_sha256.csv'
REFERENCIA = RAIZ / 'referencia_local'
# no entran al manifiesto: lo que se regenera o se agrega al ejecutar, y el propio manifiesto
EXCLUIDOS = ('resultados/', 'registro/', 'referencia_local/', 'codigo/__pycache__/', 'datos_finagro/',
             'notebook_tesis_reproducible.ipynb', 'manifiesto_paquete.csv')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def archivos_paquete():
    for p in sorted(RAIZ.rglob('*')):
        rel = p.relative_to(RAIZ).as_posix()
        if p.is_file() and not rel.startswith(EXCLUIDOS) and '.ipynb_checkpoints' not in rel:
            yield rel, p


def clave_finagro(p):
    # 'desembolsos_2023T1' o 'saldos_2025T4', independiente de cómo se haya nombrado el archivo
    return ('desembolsos_' if p.name.lower().startswith('desembolsos') else 'saldos_') + p.stem[-6:].upper()


# ================================================================ nivel 1
def integridad(finagro=False):
    fallas = 0
    print('NIVEL 1. INTEGRIDAD (SHA-256, igualdad byte a byte)')
    print('1a. Registro congelado del 25-oct-2026 18:58 (antes de las réplicas finales)')
    for clave, h in json.load(open(REGISTRO, encoding='utf-8'))['huellas'].items():
        nombre = clave.split('/')[-1]
        ruta = DATOS / nombre if clave.startswith('data/') else EVIDENCIA / 'registro_congelado' / nombre
        ok = ruta.exists() and sha(ruta) == h
        fallas += not ok
        print(f'   {"identico" if ok else "DISTINTO"}  {ruta.relative_to(RAIZ).as_posix()}')
    print(f'1b. Archivos del paquete frente a {MANIFIESTO.name}')
    if MANIFIESTO.exists():
        m = pd.read_csv(MANIFIESTO)
        distintos = [r.archivo for r in m.itertuples()
                     if not (RAIZ / r.archivo).exists() or sha(RAIZ / r.archivo) != r.sha256]
        for a in distintos:
            print(f'   DISTINTO o FALTA  {a}')
        print(f'   {len(m) - len(distintos)} de {len(m)} identicos')
        if any(a.startswith('datos/') for a in distintos):
            print('   Nota: si ya ejecutó scripts que reescriben datos/, la huella puede cambiar sin que cambie el '
                  'contenido; compruébelo con --equivalencia.')
        fallas += len(distintos)
    else:
        print('   falta el manifiesto')
        fallas += 1
    if finagro:
        print('1c. Archivos de FINAGRO frente a los que usó la tesis')
        if hay_datos_finagro():
            ref = pd.read_csv(MANIFIESTO_FINAGRO).set_index('trimestre_archivo').sha256
            for p in archivos_desembolsos() + archivos_saldos():
                ok = sha(p) == ref.get(clave_finagro(p))
                fallas += not ok
                print(f'   {"identico" if ok else "DISTINTO"}  {clave_finagro(p)}  ({p.name})')
        else:
            fallas += 1
    print('Resultado nivel 1:', 'todo coincide' if fallas == 0 else f'{fallas} diferencias')
    return fallas


def crear_referencia():
    if REFERENCIA.exists():
        print(f'La referencia ya existe ({REFERENCIA.name}/); no se reemplaza.')
        return 0
    m = pd.read_csv(MANIFIESTO)
    datos = m[m.archivo.str.startswith('datos/')]
    distintos = [r.archivo for r in datos.itertuples() if sha(RAIZ / r.archivo) != r.sha256]
    if distintos:
        print('No se crea la referencia: estos archivos de datos/ no coinciden con el manifiesto:', ', '.join(distintos))
        return 1
    shutil.copytree(DATOS, REFERENCIA)
    print(f'Referencia creada en {REFERENCIA.name}/ con {len(datos)} archivos verificados en el nivel 1')
    return 0


# ================================================================ nivel 2
def _leer(p):
    if p.suffix == '.parquet':
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False)


def comparar_tabla(a, b):
    """(equivalente, detalle) para dos DataFrames: columnas, filas, contenido no numérico y numérico."""
    if list(a.columns) != list(b.columns):
        return False, 'columnas distintas'
    if len(a) != len(b):
        return False, f'filas {len(a)} frente a {len(b)}'
    dif_max = 0.0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) \
                and not pd.api.types.is_bool_dtype(x):
            x, y = x.to_numpy(float), y.to_numpy(float)
            if not np.allclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True):
                return False, f'columna {c}: diferencia máxima {np.nanmax(np.abs(x - y)):.3g}'
            if len(x):
                dif_max = max(dif_max, float(np.nanmax(np.abs(x - y), initial=0.0)))
        elif not (x.astype(str).where(x.notna(), '<NA>') == y.astype(str).where(y.notna(), '<NA>')).all():
            return False, f'columna {c}: contenido no numérico distinto'
    return True, f'diferencia numérica máxima {dif_max:.3g}'


def comparar_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(comparar_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(comparar_json(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return bool(np.isclose(a, b, rtol=RTOL, atol=ATOL))
    return a == b


def texto_tex(p):
    return [l.rstrip() for l in p.read_text(encoding='utf-8').replace('\r\n', '\n').split('\n')
            if not l.lstrip().startswith('%')]


def equivalencia():
    fallas = 0
    print(f'NIVEL 2. EQUIVALENCIA NUMÉRICA (tolerancia relativa {RTOL:g} y absoluta {ATOL:g})')
    print(f'2a. datos/ frente a la referencia ({REFERENCIA.name}/)')
    if not REFERENCIA.exists():
        print('   No hay referencia: ejecute primero  python verificar_huellas.py --referencia  (antes de regenerar)')
        fallas += 1
    else:
        n_bytes = n_equiv = 0
        for ref in sorted(REFERENCIA.iterdir()):
            nuevo = DATOS / ref.name
            if not nuevo.exists():
                print(f'   FALTA     {ref.name}')
                fallas += 1
            elif sha(nuevo) == sha(ref):
                n_bytes += 1
            elif ref.suffix in ('.csv', '.parquet'):
                ok, det = comparar_tabla(_leer(ref), _leer(nuevo))
                fallas += not ok
                n_equiv += ok
                print(f'   {"equivalente" if ok else "DISTINTO   "}  {ref.name}: {det}')
            elif ref.suffix == '.json':
                ok = comparar_json(json.load(open(ref, encoding='utf-8')), json.load(open(nuevo, encoding='utf-8')))
                fallas += not ok
                n_equiv += ok
                print(f'   {"equivalente" if ok else "DISTINTO   "}  {ref.name}')
            else:
                print(f'   DISTINTO   {ref.name}: el contenido cambió y no es un archivo de datos tabulares')
                fallas += 1
        print(f'   {n_bytes} idénticos byte a byte y {n_equiv} con huella distinta pero contenido equivalente')
    print('2b. Tablas regeneradas frente a las que incluye la tesis')
    n_ok = 0
    for ref in sorted((EVIDENCIA / 'tablas_tesis').glob('*.tex')):
        nuevo = TABLAS / ref.name
        if not nuevo.exists():
            print(f'   no regenerada  {ref.name}')
            continue
        ok = texto_tex(ref) == texto_tex(nuevo)
        n_ok += ok
        fallas += not ok
        if not ok:
            print(f'   DISTINTA  {ref.name}')
    print(f'   {n_ok} tablas iguales a las de la tesis')
    print('2c. Las figuras no se comparan (son imágenes)')
    print('Resultado nivel 2:', 'todo equivalente' if fallas == 0 else f'{fallas} diferencias')
    return fallas


def crear_manifiestos():
    filas = [dict(archivo=rel, bytes=p.stat().st_size, sha256=sha(p)) for rel, p in archivos_paquete()]
    pd.DataFrame(filas).to_csv(MANIFIESTO, index=False)
    print(f'{MANIFIESTO.name}: {len(filas)} archivos')
    if hay_datos_finagro():
        filas = [dict(trimestre_archivo=clave_finagro(p), archivo_original=p.name, bytes=p.stat().st_size,
                      sha256=sha(p)) for p in archivos_desembolsos() + archivos_saldos()]
        pd.DataFrame(filas).to_csv(MANIFIESTO_FINAGRO, index=False, encoding='utf-8-sig')
        print(f'{MANIFIESTO_FINAGRO.name}: {len(filas)} archivos de FINAGRO')


if __name__ == '__main__':
    if '--crear' in sys.argv:
        crear_manifiestos()
    elif '--referencia' in sys.argv:
        sys.exit(crear_referencia())
    elif '--equivalencia' in sys.argv:
        sys.exit(1 if equivalencia() else 0)
    else:
        sys.exit(1 if integridad('--finagro' in sys.argv) else 0)

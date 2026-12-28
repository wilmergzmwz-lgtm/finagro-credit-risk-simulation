# -*- coding: utf-8 -*-
"""
Comprobación corta del paquete, con registro de ejecución.
==========================================================
No repite el experimento. Ejecuta, en orden:
  1. nivel 1 de verificar_huellas.py (integridad de lo recibido) y la copia de referencia de datos/;
  2. la regeneración de tablas y figuras desde los resultados guardados (b6, b7, c1, c5 tabla, c6, c7, c8);
  3. el nivel 2 de verificar_huellas.py (equivalencia numérica de lo regenerado);
  4. nivel 3, RE-ENTRENAMIENTO: la réplica 1 de los escenarios indicados (por defecto M2 y M3 al 5 %) con los cuatro
     modelos, las semillas del protocolo (generación 1000 + r, algoritmo 5000 + r) y la configuración congelada, y
     compara el error de recuperación, el AUC y el número de árboles de XGBoost con los de las réplicas finales.
Escribe registro/registro_ejecucion_<fecha>_<sistema>.md y un CSV con la comparación del paso 4.

Las diferencias del paso 4 se informan, no se ocultan: el entrenamiento de XGBoost y Random Forest puede variar entre
entornos (versión de las librerías, sistema operativo, número de hilos) y este script no aísla la causa.
Uso:  python comprobacion_corta.py [escenarios]      p. ej.  python comprobacion_corta.py M2_p05 M3_p05   (~10 min)
"""
import datetime
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from configuracion import DATOS, RAIZ

CODIGO = RAIZ / 'codigo'
ESCENARIOS_COMPROBADOS = sys.argv[1:] or ['M2_p05', 'M3_p05']
REGENERAR = [['b6_analisis.py'], ['b7_tablas.py'], ['c1_descriptivos.py'], ['c5_prauc.py', 'tabla'],
             ['c6_complementario.py'], ['c7_destino_proxy.py'], ['c8_diagrama_flujo.py']]
inicio = datetime.datetime.now()
lineas, pasos = [], []


def correr(args):
    entorno = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, *args], cwd=CODIGO, env=entorno, capture_output=True, text=True,
                       encoding='utf-8', errors='replace')
    seg = time.perf_counter() - t0
    pasos.append(dict(comando='python ' + ' '.join(args), codigo_salida=r.returncode, segundos=round(seg, 1)))
    print(f'python {" ".join(args)}  ->  código {r.returncode} ({seg:.0f} s)', flush=True)
    return r


def versiones():
    import matplotlib
    import scipy
    import sklearn
    import xgboost
    return {'Python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
            'matplotlib': matplotlib.__version__}


# ---------------------------------------------------------------- 1. integridad y referencia
r1 = correr(['verificar_huellas.py'])
rref = correr(['verificar_huellas.py', '--referencia'])
# ---------------------------------------------------------------- 2. regeneración
for args in REGENERAR:
    correr(args)
# ---------------------------------------------------------------- 3. equivalencia
r2 = correr(['verificar_huellas.py', '--equivalencia'])

# ---------------------------------------------------------------- 4. re-entrenamiento
sys.path.insert(0, str(CODIGO))
from comun import ESCENARIOS, ajustar, cargar, metricas, simular_y  # noqa: E402

X, P, part = cargar()
tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
cong = json.load(open(DATOS / 'v3_e4_config_congelada.json'))['configuraciones']
final = pd.read_csv(DATOS / 'v3_e5_metricas.csv').set_index(['escenario', 'replica', 'modelo'])
filas = []
r = 1
for s in ESCENARIOS_COMPROBADOS:
    p = P[s].values
    y = simular_y(p, 1000 + r, ESCENARIOS.index(s))
    for m in ['glm_lineal', 'glm_flexible', 'rf', 'xgb']:
        mod, seg, n_arb = ajustar(m, cong[f'{s}|{m}'], 5000 + r, X[tr], y[tr], X[va], y[va])
        mt = metricas(mod.predict_proba(X[te])[:, 1], y[te], p[te])
        g = final.loc[(s, r, m)]
        er_ok = bool(np.isclose(mt['error_recuperacion'], g.error_recuperacion, rtol=1e-9, atol=1e-12))
        auc_ok = bool(np.isclose(mt['auc'], g.auc, rtol=1e-9))
        arb_ok = None if m != 'xgb' else int(n_arb) == int(g.n_arboles)
        filas.append(dict(escenario=s, replica=r, modelo=m, configuracion=json.dumps(cong[f'{s}|{m}']),
                          semilla_generacion=1000 + r, semilla_algoritmo=5000 + r,
                          er_guardado=g.error_recuperacion, er_reejecutado=mt['error_recuperacion'],
                          auc_guardado=g.auc, auc_reejecutado=mt['auc'],
                          arboles_guardados=None if m != 'xgb' else int(g.n_arboles),
                          arboles_reejecutados=None if m != 'xgb' else int(n_arb),
                          coincide=er_ok and auc_ok and arb_ok is not False, segundos=round(seg, 1)))
        print(f'{s} {m:<13} ER {g.error_recuperacion:.9f} / {mt["error_recuperacion"]:.9f}  '
              f'{"coincide" if filas[-1]["coincide"] else "DIFIERE"}', flush=True)
F = pd.DataFrame(filas)
# orden de los modelos por ER en cada escenario: guardado frente a re-ejecutado
orden = {s: (list(x.sort_values('er_guardado').modelo), list(x.sort_values('er_reejecutado').modelo))
         for s, x in F.groupby('escenario', sort=False)}

# ---------------------------------------------------------------- registro
REG = RAIZ / 'registro'
REG.mkdir(exist_ok=True)
etiqueta = f'{inicio:%Y%m%d_%H%M}_{platform.system().lower()}'
F.to_csv(REG / f'reentrenamiento_{etiqueta}.csv', index=False)
v = versiones()
L = lineas
L += ['# Registro de ejecución de la comprobación corta', '',
      f'- Fecha: {inicio:%Y-%m-%d %H:%M} (duración {(datetime.datetime.now() - inicio).seconds // 60} min)',
      f'- Sistema operativo: {platform.platform()}',
      f'- Procesador: {platform.processor() or platform.machine()}; núcleos lógicos: {os.cpu_count()}',
      '- Versiones: ' + '; '.join(f'{k} {x}' for k, x in v.items()),
      '- Versiones con que se obtuvieron los resultados de la tesis: Python 3.12.7; numpy 1.26.4; pandas 2.2.2; '
      'scipy 1.13.1; scikit-learn 1.5.2; xgboost 3.2.0; Windows 11',
      f'- Comando: `python comprobacion_corta.py {" ".join(ESCENARIOS_COMPROBADOS)}` desde `codigo/`', '',
      '## Pasos ejecutados', '', '| Comando | Código de salida | Segundos |', '|---|---|---|']
L += [f'| `{x["comando"]}` | {x["codigo_salida"]} | {x["segundos"]} |' for x in pasos]
L += ['', '## Nivel 1. Integridad', '', '```', r1.stdout.strip(), rref.stdout.strip(), '```',
      '', '## Nivel 2. Equivalencia numérica de lo regenerado', '', '```', r2.stdout.strip(), '```',
      '', '## Nivel 3. Re-entrenamiento de la réplica 1', '',
      'Semillas: generación 1000 + r y algoritmo 5000 + r, con r = 1. Configuraciones congeladas de '
      '`datos/v3_e4_config_congelada.json`. «Coincide» exige ER con tolerancia relativa 1e-9 y absoluta 1e-12, AUC con '
      'tolerancia relativa 1e-9 y, en XGBoost, el mismo número de árboles.', '',
      '| Escenario | Modelo | Configuración | ER guardado | ER re-ejecutado | AUC guardado | AUC re-ejecutado | '
      'Árboles guardados / re-ejecutados | Resultado |', '|---|---|---|---|---|---|---|---|---|']
for x in filas:
    arb = '—' if x['arboles_guardados'] is None else f'{x["arboles_guardados"]} / {x["arboles_reejecutados"]}'
    L.append(f'| {x["escenario"]} | {x["modelo"]} | `{x["configuracion"]}` | {x["er_guardado"]:.9f} | '
             f'{x["er_reejecutado"]:.9f} | {x["auc_guardado"]:.6f} | {x["auc_reejecutado"]:.6f} | {arb} | '
             f'{"coincide" if x["coincide"] else "difiere"} |')
L += ['']
for s, (a, b) in orden.items():
    L.append(f'- {s}: orden por ER guardado {" < ".join(a)}; re-ejecutado {" < ".join(b)} '
             f'({"igual" if a == b else "distinto"}).')
L += ['', '## Qué coincide, qué difiere y qué no se ejecutó', '',
      f'- Integridad (nivel 1): {"coincide" if r1.returncode == 0 else "con diferencias, véase arriba"}.',
      f'- Equivalencia de lo regenerado (nivel 2): {"todo equivalente" if r2.returncode == 0 else "con diferencias"}.',
      f'- Re-entrenamiento (nivel 3): {int(F.coincide.sum())} de {len(F)} ajustes coinciden. '
      'Una diferencia aquí no se atribuye a una causa: el script no la aísla.',
      '- No se ejecutó: la reconstrucción desde los archivos de FINAGRO (a1-a3, b1-b3), el piloto (b4), las 100 '
      'réplicas finales (b5) ni los análisis complementarios completos (c2-c4 y c5 con re-entrenamiento).']
(REG / f'registro_ejecucion_{etiqueta}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
print(f'\nRegistro: registro/registro_ejecucion_{etiqueta}.md')

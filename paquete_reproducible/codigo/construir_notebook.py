# -*- coding: utf-8 -*-
"""
Construye notebook_tesis_reproducible.ipynb en la carpeta del paquete.
======================================================================
El notebook no contiene lógica propia del estudio: ejecuta los scripts de codigo/ en orden y
muestra, para cada tabla y figura de la tesis, el archivo que la produce. Solo agrega dos
comprobaciones a la vista (la probabilidad verdadera de un escenario calculada con la fórmula y
una réplica re-entrenada) que confirman que los resultados guardados se obtienen del código.

Uso:  python construir_notebook.py            -> escribe el notebook
      python construir_notebook.py ejecutar   -> además lo ejecuta en modo 'cargar' y guarda las salidas
"""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from configuracion import RAIZ

NB = RAIZ / 'notebook_tesis_reproducible.ipynb'
C = []


def md(s):
    C.append(new_markdown_cell(s.strip('\n')))


def code(s):
    C.append(new_code_cell(s.strip('\n')))


# ============================================================================================ 0
md("""
# Notebook de reproducibilidad

**Comparación de modelos de riesgo crediticio mediante simulación de incumplimiento sobre covariables
reales de créditos FINAGRO.** Wilmer German Zambrano Murillo · Maestría en Analítica Aplicada,
Universidad de La Sabana · Director: Camilo Rengifo Gutierrez.

Cada celda indica la tabla o figura de la tesis que reproduce (por su título y su etiqueta en LaTeX) y
el script de `codigo/` que la calcula. Las secciones siguen el orden del documento.

**Modos de ejecución** (celda 0.1):

| Opción | Qué hace | Requiere los datos de FINAGRO | Tiempo |
|---|---|---|---|
| `MODO = 'cargar'` (por defecto) | Lee los resultados guardados en `datos/` y regenera todas las tablas y figuras | No | ~5 min |
| `MODO = 'recalcular'` | Además reconstruye la auditoría, la base y el generador desde los archivos de FINAGRO y compara el resultado con lo guardado | Sí (22 archivos) | ~10 min |
| `RECALCULAR_PESADO = True` | Además repite el piloto y los análisis complementarios | Sí | ~18 h |
| `REPLICAS_FINALES = True` | Además repite las 100 réplicas finales (6 escenarios × 4 modelos) | Sí | ~18 h |

Si se elige `'recalcular'` y faltan archivos de FINAGRO, el notebook indica cuáles faltan y cómo
descargarlos, y continúa en modo `'cargar'`. La descarga se explica en `datos_finagro/LEEME.txt`.

**Tres niveles de verificación** (Apéndice A de la tesis):
1. *Integridad* (celda 0.2): huellas SHA-256 de los archivos tal como se reciben, frente al registro
   previo a las réplicas finales y al manifiesto del paquete. Después guarda una copia de referencia
   de `datos/` en `referencia_local/`.
2. *Equivalencia numérica* (sección 6): compara lo regenerado con esa referencia (tolerancias relativa
   1e-9 y absoluta 1e-12) y las tablas con las de la tesis. Un archivo regenerado en otro sistema
   puede cambiar de huella (saltos de línea, decimales) sin cambiar de contenido.
3. *Re-entrenamiento* (sección 4): vuelve a entrenar la réplica 1 de M2 y M3 al 5 % y compara con lo
   guardado. En otro entorno XGBoost puede dar resultados distintos; el notebook lo muestra y sigue.

Para una comprobación corta con registro de ejecución, sin abrir el notebook:
`python comprobacion_corta.py` desde `codigo/`.
""")
code(r"""
# ── 0.1  Configuración ─────────────────────────────────────────────────────────
MODO = 'cargar'              # 'cargar' | 'recalcular'
RECALCULAR_PESADO = False    # True: repite el piloto y los análisis complementarios (~18 h)
REPLICAS_FINALES = False     # True: repite las 100 réplicas finales (~18 h)
EJEMPLO_REPLICA = True       # re-entrena la réplica 1 de M2 y M3 al 5 % y compara con lo guardado (~6 min)

import contextlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

# carpeta del paquete: la del notebook o una superior (por si se abrió desde codigo/)
RAIZ = Path.cwd().resolve()
while not (RAIZ / 'codigo' / 'configuracion.py').exists():
    if RAIZ.parent == RAIZ:
        raise FileNotFoundError('Abra el notebook desde la carpeta paquete_reproducible/')
    RAIZ = RAIZ.parent
CODIGO = RAIZ / 'codigo'
sys.path.insert(0, str(CODIGO))
from configuracion import DATOS, FIGURAS, FINAGRO, TABLAS, hay_datos_finagro

with contextlib.redirect_stdout(io.StringIO()) as aviso:
    HAY_FINAGRO = hay_datos_finagro()
if MODO == 'recalcular' and not HAY_FINAGRO:
    print(aviso.getvalue())
    print('Sin los archivos de FINAGRO no se puede recalcular: el notebook continúa en modo cargar.')
    MODO, RECALCULAR_PESADO, REPLICAS_FINALES = 'cargar', False, False
RECALCULAR = MODO == 'recalcular'
RECALCULAR_PESADO = RECALCULAR and RECALCULAR_PESADO
REPLICAS_FINALES = RECALCULAR and REPLICAS_FINALES
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)
pd.set_option('display.max_colwidth', 90)


def correr(script, *args, detener=True):
    # Ejecuta un script de codigo/ en un proceso aparte y muestra el final de su salida.
    # Con detener=False (verificaciones) informa las diferencias y deja seguir al notebook.
    entorno = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', FINAGRO_DATOS=str(FINAGRO))
    r = subprocess.run([sys.executable, script, *map(str, args)], cwd=CODIGO, env=entorno,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
        if detener:
            raise RuntimeError(f'{script} terminó con error (véase el mensaje anterior)')
        print(f'>>> {script}: hay diferencias; quedan registradas arriba.')


def tabla_tex(nombre):
    # Muestra como DataFrame una tabla LaTeX de resultados/tablas/ (la misma que incluye la tesis).
    t = (TABLAS / nombre).read_text(encoding='utf-8')
    t = (t.replace('\\,', ' ').replace('$-$', '-').replace('\\%', '%').replace('$\\pm$', '±')
         .replace('\\textendash', '-').replace('~', ' ').replace('\\times', '×').replace('\\Delta', 'Δ'))
    t = re.sub(r'\\multicolumn\{\d+\}\{[^}]*\}', '', t)          # conserva solo el texto del encabezado
    t = re.sub(r'\\(cmidrule|rowcolor)(\([^)]*\))?(\{[^}]*\})+', '', t)
    filas = [l for l in t.split('\n') if l.strip().endswith('\\\\') and '&' in l]
    def limpiar(c):
        previo = None
        while previo != c:                     # quita comandos de formato, de adentro hacia afuera
            previo, c = c, re.sub(r'\\[a-zA-Z]+\{([^{}]*)\}', r'\1', c)
        c = re.sub(r'\\[a-zA-Z]+', '', c)
        return c.replace('{', '').replace('}', '').replace('$', '').replace('\\', '').strip()
    filas = [[limpiar(c) for c in l.strip()[:-2].split('&')] for l in filas]
    n = max(len(f) for f in filas)
    filas = [f + [''] * (n - len(f)) for f in filas]
    if '' in filas[0] and len(filas) > 2:     # fila de grupos de columnas: el encabezado es la siguiente
        filas = filas[1:]
    display(pd.DataFrame(filas[1:], columns=filas[0]))


def figura(nombre, ancho=850):
    display(Image(filename=str(FIGURAS / nombre), width=ancho))


def csv(nombre, **kw):
    return pd.read_csv(DATOS / nombre, **kw)


print('Paquete:', RAIZ)
print('Datos de FINAGRO:', FINAGRO, '->', 'encontrados (22 archivos)' if HAY_FINAGRO
      else 'no encontrados (no se necesitan en modo cargar)')
print('MODO =', MODO, '| RECALCULAR_PESADO =', RECALCULAR_PESADO, '| REPLICAS_FINALES =', REPLICAS_FINALES)
""")
code(r"""
# ── 0.2  Entorno, integridad de lo recibido y copia de referencia ──────────────
import numpy, scipy, sklearn, xgboost
print('Python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pd.__version__, '| scipy',
      scipy.__version__, '| scikit-learn', sklearn.__version__, '| xgboost', xgboost.__version__)
print('Versiones con que se obtuvieron los resultados: Python 3.12.7 | numpy 1.26.4 | pandas 2.2.2 | '
      'scipy 1.13.1 | scikit-learn 1.5.2 | xgboost 3.2.0\n')
correr('verificar_huellas.py', detener=False)            # nivel 1: integridad (SHA-256)
correr('verificar_huellas.py', '--referencia', detener=False)   # copia de referencia de datos/
""")
md("""
### Figura: Flujo del estudio semisintético (`fig:flujo_estudio`)
Script: `c8_diagrama_flujo.py`.
""")
code(r"""
correr('c8_diagrama_flujo.py')
figura('fig_flujo_estudio.png', 700)
""")

# ============================================================================================ 1
md("""
---
## 1. Auditoría de la variable respuesta (Sección 6.2 y Apéndice D)

Se reconstruye el atraso de los créditos con plazo mayor de 24 meses en sus primeros siete cortes
trimestrales con tres reglas (R0, R1 y R2), se comparan las tasas que producen y se revisa una muestra
estratificada caso a caso. Scripts:

- `a1_auditoria_datos.py`: población y panel de cortes desde los 8 archivos de desembolsos y los 14 de
  saldos (lee unos 7,7 GB);
- `a2_auditoria_reglas.py`: las tres reglas, sus cruces, reinicios del contador, salidas del reporte y
  comprobaciones complementarias;
- `a3_auditoria_muestra.py`: muestra estratificada (semilla 20261025), clasificación de cada caso e
  intervalos.

En las salidas que se comparten los casos se identifican con un código (A-1, A-2, …), no con el
identificador del crédito.
""")
code(r"""
# ── Recalcular la auditoría (solo en modo 'recalcular'; ~4 min) ──────────────────────
if RECALCULAR:
    correr('a1_auditoria_datos.py')
    correr('a2_auditoria_reglas.py')
    correr('a3_auditoria_muestra.py')
""")
code(r"""
# ── Población de la auditoría ───────────────────────────────────────────────────
pob = pd.read_parquet(DATOS / 'auditoria_poblacion.parquet', columns=['id_credito', 'trimestre_orig'])
sin = csv('auditoria_sin_cortes.csv')
print(f'Población de la auditoría: {len(pob):,} créditos con al menos un corte posterior al mes del desembolso')
display(sin.motivo.value_counts().rename('candidatos excluidos').to_frame())
""")
code(r"""
# ── Tabla: Reglas de atraso auditadas y tasa que producen (tab:reglas_auditoria)
#    y Apéndice D: Cruces entre las reglas (tab:cruces_auditoria) ──────────────
c = csv('auditoria_conciliacion.csv')
display(c[c.tabla == 'tasa'][['regla', 'creditos', 'positivos', 'tasa_pct']])
display(c[c.tabla == 'cruce'][['regla', 'ambos_1', 'solo_primera', 'solo_segunda', 'ambos_0']])
""")
code(r"""
# ── Apéndice D: Reinicios del contador (tab:reinicios_auditoria) ──────────────
display(csv('auditoria_reinicios.csv'))
w = pd.read_parquet(DATOS / 'auditoria_panel7.parquet', columns=['id_credito', 'k', 'pag', 'pend'])
d = w.sort_values(['id_credito', 'k']).groupby('id_credito')[['pag', 'pend']].diff()
print(f'Cortes evaluados: {len(w):,} | con reinicio (las pagadas bajan): {int((d.pag < 0).sum()):,}'
      f' | en que las pendientes aumentan: {int((d.pend > 0).sum()):,}')
""")
code(r"""
# ── Apéndice D: Salidas del reporte, comprobaciones complementarias y concordancia del calendario ──
display(csv('auditoria_salidas.csv'))
display(csv('auditoria_complementos.csv'))
display(csv('auditoria_concordancia.csv'))
""")
code(r"""
# ── Apéndice D: Definiciones sin plazo de 90 días y enlace con las normalizaciones de cartera ──
display(csv('auditoria_sin_plazo.csv'))
display(csv('auditoria_enlace.csv'))
""")
code(r"""
# ── Apéndice D: Muestra de auditoría y clasificación por estrato (tab:muestra_auditoria) ──
r = csv('auditoria_resultados.csv')
display(r[r.grupo.str.startswith('estrato')].pivot_table(index='grupo', columns='clase', values='casos',
                                                          aggfunc='first').fillna(0).astype(int))
display(r[r.grupo.str.contains('ponderado')][['grupo', 'clase', 'casos', 'n', 'creditos_estimados', 'pct']])
display(r[r.grupo.str.contains('conservador')][['grupo', 'clase', 'ic95']])
display(csv('auditoria_muestra.csv').head(10))
""")
code(r"""
# ── Apéndice D: Trayectorias de ejemplo (tab:ejemplos_auditoria) ───────────────
ej = csv('auditoria_ejemplos.csv')
for caso, t in ej.groupby('caso', sort=False):
    display(Markdown(f'**Caso {caso}**'))
    display(t.drop(columns='caso').rename(columns={'Mes_Relativo': 'mes', 'cu': 'cuotas', 'pag': 'pagadas',
                                                   'pend': 'pendientes', 'mora': 'atraso_R0',
                                                   'mora_venc': 'atraso_R2'}))
""")

# ============================================================================================ 2
md("""
---
## 2. Población de estudio y covariables (Sección 6.3 y Apéndice C)

La base se construye solo con los archivos de desembolsos (`b1_base.py`); el diccionario de las
covariables lo escribe `b2_diccionario.py` y las tablas y figuras descriptivas, `c1_descriptivos.py`.
En modo `'recalcular'` la base se reconstruye y la sección 6 la compara con la que usaron las
réplicas (por su contenido y, si coincide byte a byte, también por su huella).
""")
code(r"""
# ── Recalcular la base y el diccionario (solo en modo 'recalcular'; ~15 s) ────
if RECALCULAR:
    correr('b1_base.py')
    correr('b2_diccionario.py')
""")
code(r"""
# ── Tabla: Flujo de la población de estudio (tab:flujo_v3) y Figura: Cascada (fig:cascada_v3) ──
correr('c1_descriptivos.py')          # tablas y figuras descriptivas (~1 min)
display(csv('v3_e3_flujo.csv'))
figura('fig_cascada_v3.png')
""")
code(r"""
# ── Relación de la población de estudio con la población de la auditoría (Apéndice C) ──
display(csv('v3_e3_relacion_auditoria.csv'))
""")
code(r"""
# ── Tabla: Créditos por cosecha y partición (tab:cosechas) y Figura: Línea de tiempo (fig:linea_tiempo) ──
tabla_tex('tab_cosechas.tex')
display(csv('v3_e3_particiones.csv'))
figura('fig_linea_tiempo_v3.png')
""")
code(r"""
# ── Tabla: Composición de la población por partición (tab:caracterizacion) ────
tabla_tex('tab_caracterizacion.tex')
""")
code(r"""
# ── Apéndice C: Diccionario de las covariables (tab:diccionario_cov) ───────────
display(csv('v3_e3_diccionario.csv')[['variable', 'campo_oficial', 'momento', 'transformacion', 'resumen_entrenamiento']])
""")
code(r"""
# ── Apéndice C: Tipo de productor por mes (cambio de taxonomía de febrero de 2023) ──
display(csv('v3_e3_productor.csv').head(6))
""")
code(r"""
# ── Apéndice C: Covariables numéricas por partición (tab:descriptivos_num), Composición mensual
#    (fig:composicion_mensual) e Índice de estabilidad por covariable (tab:psi_variables) ──
tabla_tex('tab_descriptivos_num.tex')
figura('fig_composicion_mensual.png')
tabla_tex('tab_psi_variables.tex')
""")

# ============================================================================================ 3
md("""
---
## 3. Generador de incumplimiento (Sección 6.4)

`b3_generador.py` calcula las probabilidades verdaderas de los seis escenarios
(p = expit(α + ω·f), con f = L + k·N). En el archivo `v3_e4_generador.json` la escala ω se guarda con
la clave `eta`, el nombre que tenía cuando se congeló el protocolo; el archivo no se renombra porque su
huella forma parte del registro.
""")
code(r"""
# ── Recalcular el generador (solo en modo 'recalcular'; ~35 s) ────────────────
if RECALCULAR:
    correr('b3_generador.py')
G = json.load(open(DATOS / 'v3_e4_generador.json', encoding='utf-8'))
""")
code(r"""
# ── Tabla: Variables y coeficientes de la parte lineal del generador (tab:coef_generador) ──
display(pd.Series(G['beta'], name='coeficiente').to_frame())
print('Efecto por cadena: N(0; %.2f^2), semilla %d' % (G['sd_cadena'], G['semilla_cadena']))
print('Proporción no lineal en entrenamiento:',
      {m: round(v.get('participacion_no_lineal', 0), 3) for m, v in G['mecanismos'].items()})
""")
code(r"""
# ── Tabla: Diagnóstico de los seis escenarios del generador (tab:diag_generador) ──
esc = pd.DataFrame(G['escenarios']).T[['eta', 'alpha']].rename(columns={'eta': 'omega'})
g = csv('v3_e4_diagnosticos.csv')
pr = (g[g.particion == 'prueba'].set_index('escenario')[['media_p', 'auc_esperado_oraculo', 'brecha_lineal']]
      .rename(columns={'auc_esperado_oraculo': 'auc_ideal'}))
display(esc.join(pr).astype(float).round(4))
""")
code(r"""
# ── Comprobación a la vista: probabilidad verdadera de M2 al 5 % con la fórmula de la sección 6.4 ──
from scipy.special import expit
base = pd.read_parquet(DATOS / 'v3_e3_base.parquet')
z = {}
for k, v in {'valor': np.log(base.valor_credito.astype(float)), 'plazo': base.plazo.astype(float)}.items():
    a = G['acotamiento'][k]
    z[k] = ((v.clip(a['p005'], a['p995']) - a['media']) / a['de']).values
nuevo = base.nuevo.values.astype(float)
pequeno = (base.tipo_productor == 'Pequeño').values.astype(float)
sustit = (base.tipo_cartera == 'Sustitutiva').values.astype(float)
L = (G['beta']['z_valor'] * z['valor'] + G['beta']['z_plazo'] * z['plazo'] + G['beta']['nuevo'] * nuevo
     + G['beta']['pequeno'] * pequeno + G['beta']['sustit'] * sustit
     + base.cadena.map(G['efecto_cadena']).fillna(0.0).values)                   # parte lineal L
N = z['plazo'] ** 2 + np.logaddexp(0, -2 * (z['valor'] + 0.5))                    # curvas de M2
cad = sorted(G['efecto_cadena'])
Dm = pd.concat([pd.Series(1.0, index=base.index, name='const'),
                pd.DataFrame({'z_valor': z['valor'], 'z_plazo': z['plazo'], 'nuevo': nuevo, 'pequeno': pequeno,
                              'sustit': sustit}, index=base.index),
                pd.get_dummies(base.cadena.where(base.cadena.isin(cad), 'otra'), prefix='cad', drop_first=True,
                               dtype=float)], axis=1)
coef = pd.Series(G['mecanismos']['M2']['coef_residualizacion'])
N_res = N - Dm[coef.index].values @ coef.values                                   # parte no lineal pura
f = L + G['mecanismos']['M2']['k'] * N_res
e = G['escenarios']['M2_p05']
p_vista = expit(e['alpha'] + e['eta'] * f)                                         # eta = omega
p_guardada = pd.read_parquet(DATOS / 'v3_e4_p.parquet').M2_p05.values
tr = (base.particion == 'entrenamiento').values
print('Diferencia máxima con la probabilidad que usaron las réplicas:', float(np.abs(p_vista - p_guardada).max()))
print('Media de p en entrenamiento:', round(p_vista[tr].mean(), 5))
""")
code(r"""
# ── Tabla: Probabilidad verdadera de cuatro créditos de prueba (tab:ejemplo_p) ──
B = base.merge(pd.read_parquet(DATOS / 'v3_e4_p.parquet').drop(columns='particion', errors='ignore'), on='id_credito')
T = B[B.particion == 'prueba']
q = T.M1_p05.quantile([0.1, 0.5, 0.97])
ej = pd.concat([T.iloc[(T.M1_p05 - v).abs().argsort()[:1]] for v in q]
               + [T[(T.nuevo == 1) & (T.tipo_productor == 'Pequeño')].sort_values('M3_p05').tail(1)])
ej = ej[['valor_credito', 'plazo', 'nuevo', 'tipo_productor', 'cadena', 'M1_p05', 'M2_p05', 'M3_p05']].copy()
ej['valor_credito'] = (ej.valor_credito / 1e6).round(1)
ej[['M1_p05', 'M2_p05', 'M3_p05']] = (100 * ej[['M1_p05', 'M2_p05', 'M3_p05']]).round(1)
display(ej.reset_index(drop=True))
""")
code(r"""
# ── Tabla: Probabilidad verdadera media por cosecha (tab:p_cosecha), Figura: Distribución de la
#    probabilidad verdadera (fig:p_distribucion) y Tabla: Probabilidad media por segmento (tab:p_segmentos) ──
tabla_tex('tab_p_cosecha.tex')
figura('fig_p_distribucion.png')
tabla_tex('tab_p_segmentos.tex')
""")

# ============================================================================================ 4
md("""
---
## 4. Modelos y configuraciones congeladas (Sección 6.5 y Apéndice A)

Los cuatro modelos y su preprocesamiento están en `comun.py`. El piloto (`b4_piloto.py completo`,
réplicas 1 a 5, unas 5 horas) eligió la configuración de cada modelo y escenario por el menor Brier
medio en validación; solo se repite con `RECALCULAR_PESADO = True`.
""")
code(r"""
# ── Recalcular el piloto (solo con RECALCULAR_PESADO; ~5 h) ─────────────────────
if RECALCULAR_PESADO:
    correr('b4_piloto.py', 'completo')
cong = json.load(open(DATOS / 'v3_e4_config_congelada.json'))
""")
code(r"""
# ── Apéndice A: Configuraciones congeladas (tab:config_congelada) y Tabla: Brier de validación
#    por configuración en el piloto (tab:piloto) ────────────────────────────────
display(pd.DataFrame([dict(escenario=k.split('|')[0], modelo=k.split('|')[1], configuracion=json.dumps(v))
                      for k, v in cong['configuraciones'].items()])
        .pivot(index='escenario', columns='modelo', values='configuracion'))
print('Árboles de XGBoost (mediana en el piloto):', cong['xgb_arboles_mediana'])
tabla_tex('tab_piloto.tex')
""")
code(r"""
# ── Nivel 3, re-entrenamiento: réplica 1 de M2 y M3 al 5 % frente a lo guardado ──
# Coincide si el ER cumple tolerancia relativa 1e-9 y absoluta 1e-12, el AUC relativa 1e-9 y, en XGBoost,
# el número de árboles es el mismo. Una diferencia se informa; su causa no se aísla aquí.
if EJEMPLO_REPLICA:
    from comun import ESCENARIOS, ajustar, cargar, metricas, simular_y
    X, P, part = cargar()
    tr, va, te = part == 'entrenamiento', part == 'validacion', part == 'prueba'
    final = csv('v3_e5_metricas.csv').set_index(['escenario', 'replica', 'modelo'])
    filas, r = [], 1
    for s in ['M2_p05', 'M3_p05']:
        p = P[s].values
        y = simular_y(p, 1000 + r, ESCENARIOS.index(s))      # Y ~ Bernoulli(p), semilla de generación 1000 + r
        for m in ['glm_lineal', 'glm_flexible', 'rf', 'xgb']:
            mod, seg, n_arb = ajustar(m, cong['configuraciones'][f'{s}|{m}'], 5000 + r, X[tr], y[tr], X[va], y[va])
            mt = metricas(mod.predict_proba(X[te])[:, 1], y[te], p[te])
            g = final.loc[(s, r, m)]
            ok = (np.isclose(mt['error_recuperacion'], g.error_recuperacion, rtol=1e-9, atol=1e-12)
                  and np.isclose(mt['auc'], g.auc, rtol=1e-9) and (m != 'xgb' or int(n_arb) == int(g.n_arboles)))
            filas.append(dict(escenario=s, modelo=m, ER_guardado=g.error_recuperacion, ER=mt['error_recuperacion'],
                              AUC_guardado=g.auc, AUC=mt['auc'],
                              arboles_guardados=g.n_arboles if m == 'xgb' else None,
                              arboles=n_arb if m == 'xgb' else None,
                              resultado='coincide' if ok else 'difiere', segundos=round(seg, 1)))
    display(pd.DataFrame(filas))
""")

# ============================================================================================ 5
md("""
---
## 5. Resultados (Capítulo 7)

Las 100 réplicas finales se calcularon una sola vez con `b5_replicas.py 100` y el protocolo congelado
(semillas de generación 1000 + r y de algoritmo 5000 + r). `b6_analisis.py` y `b7_tablas.py` solo leen
`datos/v3_e5_metricas.csv`. Para repetir las réplicas desde cero hay que borrar ese archivo, porque el
script retoma donde quedó y no repite réplicas ya calculadas.
""")
code(r"""
# ── Réplicas finales (solo con REPLICAS_FINALES; ~18 h) y análisis (~1 min) ─────
if REPLICAS_FINALES:
    correr('b5_replicas.py', 100)
m = csv('v3_e5_metricas.csv')
print('Réplicas por escenario:', m.groupby('escenario').replica.nunique().to_dict(),
      '| ajustes con error:', int(m.error.fillna('').astype(str).ne('').sum()))
correr('b6_analisis.py')
correr('b7_tablas.py')
""")
code(r"""
# ── Tabla: Frecuencia del evento simulado en la cosecha de prueba (tab:frecuencia_sim) ──
tabla_tex('tab_e5_frecuencia.tex')
""")
code(r"""
# ── Tabla: Desempeño de los modelos por escenario (tab:principal_sim) y Figura: Error de recuperación (fig:recuperacion) ──
tabla_tex('tab_e5_principal.tex')
figura('fig_e5_recuperacion.png')
""")
code(r"""
# ── Tabla: Diferencias emparejadas (tab:diferencias_sim) y Figura (fig:diferencias) ──
tabla_tex('tab_e5_diferencias.tex')
figura('fig_e5_diferencias.png')
display(csv('v3_e5_precision.csv'))          # error Monte Carlo y regla de precisión
""")
code(r"""
# ── Figura: Curvas de calibración por deciles (fig:calibracion_sim) ────────────
figura('fig_e5_calibracion.png')
""")
code(r"""
# ── Tabla: Concentración de eventos por decil (tab:ganancia) y Figura: Curvas de ganancia (fig:ganancia) ──
tabla_tex('tab_ganancia.tex')
figura('fig_ganancia.png')
""")
md("""
### Análisis complementarios (Secciones 7.5 a 7.10 y Apéndice E)

Corrieron después de las réplicas finales y sin modificarlas:

- `c2_diagnostico.py 10` (~2,5 h): re-entrena las réplicas 1 a 10 con las mismas semillas; da AUC, Gini
  y KS por partición, curvas ROC, calibración y PSI por cosecha, importancia por permutación y la
  prueba de reproducibilidad;
- `c3_temporal.py 5` (~3,5 h): ventana creciente, distancia entre validación y prueba, y partición
  aleatoria frente a temporal;
- `c4_sensibilidad.py 20` (~6,5 h): variantes del generador (proporción no lineal y AUC ideal);
- `c5_prauc.py 3` (~20 min): precisión promedio (AP) y captura del 5 %.

Sus tablas y figuras las producen `c5_prauc.py tabla` y `c6_complementario.py` a partir de lo
guardado; se ejecutan siempre.
""")
code(r"""
# ── Recalcular los análisis complementarios (solo con RECALCULAR_PESADO; ~13 h) ──
if RECALCULAR_PESADO:
    correr('c2_diagnostico.py', 10)
    correr('c3_temporal.py', 5)
    correr('c4_sensibilidad.py', 20)
    correr('c5_prauc.py', 3)
correr('c5_prauc.py', 'tabla')
correr('c6_complementario.py')
""")
code(r"""
# ── Tabla: Discriminación por partición: AUC, Gini y KS (tab:discriminacion), Figura: Curvas ROC (fig:roc)
#    y Apéndice E: precisión promedio (AP) y captura del 5 % (tab:prauc) ─────────
tabla_tex('tab_e6_discriminacion.tex')
figura('fig_e6_roc.png')
tabla_tex('tab_e6_prauc.tex')
""")
code(r"""
# ── Tabla: Calibración por cosecha (tab:calibracion_cosecha) ───────────────────
tabla_tex('tab_e6_calibracion_cosecha.tex')
""")
code(r"""
# ── Tablas: Backtesting de ventana creciente (tab:backtesting), distancia (tab:distancia)
#    y partición aleatoria frente a temporal (tab:aleatoria) ────────────────────
for t in ['tab_e6_backtesting.tex', 'tab_e6_distancia.tex', 'tab_e6_aleatoria.tex']:
    display(Markdown(f'**{t}**'))
    tabla_tex(t)
""")
code(r"""
# ── Tabla: PSI del puntaje por cosecha (tab:psi_cosecha) y Figura (fig:psi_cosecha) ──
tabla_tex('tab_e6_psi_cosecha.tex')
figura('fig_e6_psi.png')
""")
code(r"""
# ── Figura: Importancia por permutación (fig:importancia) y parte no lineal de M2 que explica el destino ──
figura('fig_e6_importancia.png')
correr('c7_destino_proxy.py')
""")
code(r"""
# ── Tabla: Sensibilidad a los supuestos del generador (tab:sensibilidad) y Figura (fig:sensibilidad) ──
tabla_tex('tab_e6_sensibilidad.tex')
figura('fig_e6_sensibilidad.png')
""")

# ============================================================================================ 6
md("""
---
## 6. Comprobación final de reproducibilidad

1. La re-ejecución diagnóstica de la tesis volvió a entrenar las réplicas 1 a 10 de cada escenario con
   las mismas semillas (240 ajustes: 10 réplicas × 6 escenarios × 4 modelos). El indicador `identico`
   compara solo el error de recuperación (tolerancia relativa 1e-9 y absoluta 1e-12) y el AUC (relativa
   1e-9) en el entorno del autor; no certifica la identidad de toda la ejecución.
2. Nivel 2, equivalencia numérica: lo regenerado se compara con la copia de referencia guardada en la
   celda 0.2, y las tablas con las de la tesis. Después de `RECALCULAR_PESADO` o `REPLICAS_FINALES`
   difieren los archivos que guardan tiempos de cómputo y, posiblemente, los resultados de XGBoost.
3. Con los archivos de FINAGRO presentes se comprueba además, por su huella, que son los mismos que
   usó la tesis.
""")
code(r"""
# ── Re-ejecución diagnóstica de la tesis (entorno del autor) ────────────────────
rep = csv('v3_e6_diag_reproducibilidad.csv')
print(f'{int(rep.identico.sum())} de {len(rep)} ajustes (10 réplicas × 6 escenarios × 4 modelos) con ER y AUC '
      'iguales a las réplicas finales dentro de las tolerancias')
display(rep.groupby(['escenario', 'modelo']).identico.mean().unstack())
""")
code(r"""
# ── Nivel 2: equivalencia numérica de lo regenerado ─────────────────────────────
correr('verificar_huellas.py', '--equivalencia', detener=False)
if HAY_FINAGRO:                                           # nivel 1 sobre los archivos de FINAGRO
    correr('verificar_huellas.py', '--finagro', detener=False)
""")

nb = new_notebook(cells=C)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nb.metadata['language_info'] = {'name': 'python'}
nbformat.write(nb, NB)
print(f'Escrito {NB.name} con {len(C)} celdas')

if len(sys.argv) > 1 and sys.argv[1] == 'ejecutar':
    from nbclient import NotebookClient
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=7200, kernel_name='python3', resources={'metadata': {'path': str(RAIZ)}}).execute()
    nbformat.write(nb, NB)
    print('Notebook ejecutado y guardado con sus salidas')

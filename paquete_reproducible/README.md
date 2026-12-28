# Paquete reproducible de la tesis

**Comparación de modelos de riesgo crediticio mediante simulación de incumplimiento sobre covariables
reales de créditos FINAGRO.** Wilmer German Zambrano Murillo · Maestría en Analítica Aplicada,
Universidad de La Sabana · Director: Camilo Rengifo Gutierrez.

**Versión del paquete:** 19 de noviembre de 2026 (cierre para el aval). La versión anterior se entregó el
2 de noviembre de 2026; su manifiesto se conserva en `evidencia_original/manifiesto_entrega_2026_11_02.csv`.

Este paquete regenera las cifras, tablas y figuras de la tesis a partir de los resultados guardados y,
con los microdatos públicos de FINAGRO, reconstruye la auditoría, la base y el generador. Es
autocontenido: todas las rutas se resuelven desde la carpeta del paquete (`codigo/configuracion.py`).

## Inicio rápido

```bash
pip install -r requirements.txt
cd codigo
python comprobacion_corta.py          # comprobación corta con registro de ejecución (~10 min)
```

O bien abra `notebook_tesis_reproducible.ipynb` (Jupyter, VS Code o JupyterLab). Con la configuración
por defecto (`MODO = 'cargar'`) lee los resultados guardados en `datos/` y regenera cada tabla y figura
de la tesis. No requiere descargar los datos de FINAGRO.

## Estructura

```
paquete_reproducible/
├── README.md                          este archivo
├── requirements.txt                   versiones de las librerías
├── manifiesto_paquete.csv             huella SHA-256 de cada archivo entregado
├── notebook_tesis_reproducible.ipynb  recorre la tesis en orden y ejecuta los scripts
├── codigo/                            scripts (se ejecutan desde esta carpeta)
├── datos/                             resultados intermedios y por réplica
├── datos_finagro/                     aquí van los 22 archivos de FINAGRO (véase LEEME.txt)
├── docs/
│   └── cronologia_decisiones.md       cronología de las decisiones del diseño (reconstrucción retrospectiva)
├── evidencia_original/
│   ├── registro_congelado/            protocolo, cinco scripts y registro de huellas del 25-oct-2026, sin modificar
│   ├── piloto_antes_de_acotar/        resultados del piloto antes de acotar las variables de los GLM
│   ├── tablas_tesis/                  tablas en LaTeX que incluye la tesis (referencia del nivel 2)
│   ├── manifiesto_entrega_2026_11_02.csv
│   └── protocolo_E2_con_registro_de_cambios_posterior.md
├── registro/                          registros de ejecución de la comprobación corta
└── resultados/                        tablas y figuras regeneradas (se crean al ejecutar)
```

## Tres niveles de verificación

Responden preguntas distintas y no deben confundirse:

1. **Integridad** (`python verificar_huellas.py`). Comprueba con huellas SHA-256, byte a byte, que los
   archivos recibidos son los entregados:
   - los diez archivos del registro congelado antes de las réplicas finales (25-oct-2026 18:58): el
     protocolo, cuatro archivos de datos y cinco scripts;
   - cada archivo del paquete frente a `manifiesto_paquete.csv`;
   - con `--finagro`, los 22 archivos de FINAGRO frente a los que usó la tesis.

   Se aplica a los archivos **tal como se reciben**. Un script que vuelve a escribir un archivo puede
   cambiar su huella sin cambiar su contenido, por ejemplo por los saltos de línea o por la
   representación de los decimales en otro sistema operativo.
2. **Equivalencia numérica** (`python verificar_huellas.py --equivalencia`). Compara lo regenerado con
   una copia de referencia de `datos/`. La copia se guarda con `--referencia` y solo si los archivos
   pasan el nivel 1. Exige:
   - las mismas columnas y el mismo número de filas;
   - igualdad exacta del contenido no numérico;
   - valores numéricos dentro de una **tolerancia relativa de 1e-9 y absoluta de 1e-12**.

   Las tablas regeneradas se comparan con las de la tesis (`evidencia_original/tablas_tesis/`), sin
   contar las líneas de comentario de LaTeX. Las figuras no se comparan.
3. **Re-entrenamiento** (`python comprobacion_corta.py`). Vuelve a entrenar la réplica 1 de M2 y M3 al
   5 % con los cuatro modelos, las semillas del protocolo y la configuración congelada. Compara el
   error de recuperación (ER), el AUC y el número de árboles de XGBoost con los guardados.

### Lo comprobado y lo observado en otro entorno

- **En el entorno del autor** (Windows 11; Python 3.12.7, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1,
  scikit-learn 1.5.2, xgboost 3.2.0), los tres niveles coinciden. El registro está en `registro/`.
- **En la revisión del director**, hecha en otro entorno:
  - las tablas se reprodujeron;
  - tres CSV regenerados cambiaron de huella por los saltos de línea y la representación numérica
    (diferencia máxima 5,33e-15); el nivel 2 los reconoce como equivalentes;
  - XGBoost cambió sus métricas y su número de árboles. En la réplica 1, M2 al 5 % pasó de un ER de
    0,000137531 con 358 árboles a 0,000124271 con 527, y M3 al 5 % de 0,000100967 con 314 árboles a
    0,000103981 con 252. El orden de los modelos por ER se mantuvo en esas dos celdas.
- **Limitación de portabilidad.** La causa de esa diferencia no se aisló, y no se atribuye al sistema
  operativo ni al paralelismo. No se exige ni se afirma que XGBoost dé resultados idénticos en todos
  los sistemas. Como el experimento completo no se repitió en otro entorno, no se sabe si las medias
  de las cien réplicas coincidirían entre plataformas.
- **El indicador `identico`** de la re-ejecución diagnóstica (`c2_diagnostico.py`, 240 ajustes: 10
  réplicas × 6 escenarios × 4 modelos) compara solo el ER (tolerancia relativa 1e-9 y absoluta 1e-12)
  y el AUC (relativa 1e-9) en el entorno del autor. No certifica la identidad de toda la ejecución.

## Protocolo y cronología

`evidencia_original/registro_congelado/` contiene, **sin modificar**, el protocolo y los cinco scripts
cuyas huellas quedaron en el registro del 25-oct-2026 18:58 (`v3_e5_registro.json`). Los cuatro
archivos de datos registrados están en `datos/`. El nivel 1 comprueba los diez.

Una huella demuestra el contenido, no la fecha de creación de un archivo. La cronología de las
decisiones (`docs/cronologia_decisiones.md`) es una **reconstrucción retrospectiva** que cita el soporte
de cada decisión. Declara, en particular, que el acotamiento de las variables de los GLM y el margen
del error de recuperación se decidieron después de consultar las métricas de prueba de las réplicas
piloto, antes de congelar el protocolo.

Los scripts de `codigo/` son los registrados con dos cambios: rutas relativas y nombres que siguen el
orden de ejecución. Por eso sus huellas difieren de las registradas, aunque producen los mismos
archivos de datos. El piloto original se corrió en dos pasos: todos los modelos y, después de acotar,
de nuevo los GLM. `b4_piloto.py completo` lo hace en una sola corrida con el acotamiento incorporado;
esa corrida no se repitió para esta entrega.

## Scripts y orden de ejecución

Cada script lee lo que escribió el anterior en `datos/`. Los tiempos son aproximados y se midieron en
el equipo del autor (Windows 11, 16 núcleos lógicos y 16 GB de memoria).

| Script | Sección de la tesis | Qué hace | Tiempo |
|---|---|---|---|
| `configuracion.py` | — | Rutas, definiciones del estudio y lectura robusta de los archivos de FINAGRO | — |
| `a1_auditoria_datos.py` | 6.2, Ap. D | Población de la auditoría y panel de cortes desde desembolsos y saldos | ~3,5 min |
| `a2_auditoria_reglas.py` | 6.2, Ap. D | Reglas R0, R1 y R2, cruces, reinicios, salidas y comprobaciones | ~40 s |
| `a3_auditoria_muestra.py` | 6.2, Ap. D | Muestra estratificada, clasificación caso a caso e intervalos | segundos |
| `b1_base.py` | 6.3, Ap. C | Base de análisis (408 667 créditos), flujo, particiones y composición | ~15 s |
| `b2_diccionario.py` | Ap. C | Diccionario de las covariables | segundos |
| `b3_generador.py` | 6.4 | Generador: probabilidades verdaderas de los 6 escenarios y brecha lineal | ~35 s |
| `comun.py` | 6.5 | Preprocesamiento, los cuatro modelos, simulación de Y y métricas | — |
| `b4_piloto.py completo` | 6.5, Ap. A | Piloto (réplicas 1 a 5) y configuraciones congeladas | ~5 h |
| `b5_replicas.py 100` | 7 | Réplicas finales: 100 × 6 escenarios × 4 modelos | ~18 h |
| `b6_analisis.py` | 7 | Tabla principal, diferencias emparejadas, error Monte Carlo y figuras | ~1 min |
| `b7_tablas.py` | 7 | Tablas en LaTeX y cifras del Capítulo 7 | segundos |
| `c1_descriptivos.py` | 6.3, 7, Ap. C | Tablas y figuras descriptivas, piloto y concentración de eventos | ~1 min |
| `c2_diagnostico.py 10` | 7.5-7.8 | Réplicas 1 a 10 re-entrenadas: discriminación, calibración, PSI, importancia, indicador `identico` | ~2,5 h |
| `c3_temporal.py 5` | 7.7 | Ventana creciente, distancia y partición aleatoria | ~3,5 h |
| `c4_sensibilidad.py 20` | 7.10 | Variantes del generador | ~6,5 h |
| `c5_prauc.py 3` | Ap. E | Precisión promedio (AP) y captura del 5 % (`c5_prauc.py tabla` solo rehace la tabla) | ~20 min |
| `c6_complementario.py` | 7.5-7.10 | Tablas y figuras de los análisis complementarios | ~1 min |
| `c7_destino_proxy.py` | 7.9 | Parte no lineal de M2 que explica el destino del crédito | segundos |
| `c8_diagrama_flujo.py` | 6.1 | Diagrama del flujo del estudio | segundos |
| `verificar_huellas.py` | Ap. A | Niveles 1 (integridad) y 2 (equivalencia numérica) | segundos (minutos con `--finagro`) |
| `comprobacion_corta.py` | Ap. A | Niveles 1 a 3 con registro de ejecución en `registro/` | ~10 min |
| `construir_notebook.py` | — | Escribe el notebook (y lo ejecuta con `ejecutar`) | — |

Los scripts `b4`, `b5` y `c2` a `c5` re-entrenan modelos y se ejecutaron una sola vez para la tesis;
sus resultados están en `datos/`. El notebook solo los repite si se activan `RECALCULAR_PESADO` o
`REPLICAS_FINALES`. `b5_replicas.py` retoma donde quedó: para repetir las réplicas desde cero hay que
borrar antes `datos/v3_e5_metricas.csv`.

## Datos de FINAGRO

Solo se necesitan para el modo `'recalcular'`. La descarga y la forma de colocarlos se explican en
`datos_finagro/LEEME.txt`. En resumen:
- se necesitan los 8 archivos de desembolsos (2023T1-2024T4) y los 14 de saldos de cartera
  (2023T1-2026T2) de <https://www.finagro.com.co/estadisticas/microdatos/credito>;
- van en `datos_finagro/`, o en la carpeta que indique la variable de entorno `FINAGRO_DATOS`;
- si falta alguno, los scripts y el notebook dicen cuál, en lugar de fallar con un error de lectura.

## Semillas

- Efectos por cadena del generador: semilla 2026.
- Piloto: semillas de generación 1 a 5 y de algoritmo 9000 + r.
- Réplicas finales: semilla de generación 1000 + r y de algoritmo 5000 + r, r = 1, …, 100.
- Muestra de la auditoría: semilla 20261025.

Las réplicas finales son nuevas realizaciones de la respuesta simulada Y sobre las mismas covariables.
No son una muestra externa de créditos.

## Comprobaciones hechas antes de esta entrega

1. **Comprobación corta en una copia limpia** (19-nov-2026; registro en `registro/`):
   - los 10 archivos del registro y todos los del manifiesto conservan su huella;
   - 20 de 20 tablas regeneradas son iguales a las de la tesis;
   - 8 de 8 ajustes re-entrenados reproducen el ER, el AUC y el número de árboles guardados.
2. **Nivel 2 frente a un cambio de plataforma simulado.** Se reescribieron los tres CSV de `b6` con
   saltos de línea LF y una perturbación relativa de 5e-15: se reconocen como equivalentes. Un cambio
   real de 1e-4 en otro archivo se detecta como distinto.
3. **Reconstrucción desde FINAGRO** (2-nov-2026, entorno del autor). Con los archivos de FINAGRO,
   `a1` a `a3` y `b1` a `b3` reconstruyeron la auditoría, la base y el generador, y las 29 salidas
   coincidieron byte a byte con las del paquete.

## Privacidad

Los microdatos de FINAGRO son públicos y anonimizados: `id_credito` es un identificador del reporte,
no un dato personal. Aun así, las salidas de la auditoría que se muestran en la tesis y en el notebook
identifican los casos con un código (A-1, A-2, …).

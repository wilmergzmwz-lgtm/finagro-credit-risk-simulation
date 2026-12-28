# Cronología de decisiones del diseño

Este documento reconstruye, con la evidencia disponible, cuándo y por qué cambió el diseño del estudio y qué resultados
se habían consultado en cada decisión. Se escribió el 19 de noviembre de 2026, de forma **retrospectiva**: no es un
registro contemporáneo, salvo los archivos que se citan como soporte.

**Sobre la evidencia.** Hay tres tipos de soporte:

- **Huella registrada.** El registro `evidencia_original/registro_congelado/v3_e5_registro.json` tiene fecha del
  25-oct-2026 18:58:27 y contiene las huellas SHA-256 de diez archivos: el protocolo, cuatro archivos de datos y
  cinco scripts. Los diez se entregan sin modificar y `verificar_huellas.py` comprueba que coinciden. Una huella
  demuestra que el contenido es el registrado; **no acredita por sí sola cuándo se creó el archivo**.
- **Marca de tiempo del sistema de archivos.** Es la fecha de última modificación que guarda el equipo del autor. Es
  un indicio, no una prueba: puede cambiar al copiar o editar un archivo.
- **Reconstrucción del autor.** Proviene de la memoria del trabajo y de las notas del proyecto; se indica como tal.

**Fases.** (A) antes del piloto; (B) después del piloto y antes de las réplicas finales; (C) después de las réplicas
finales.

| # | Fecha y fase | Decisión | Motivo | Información consultada | Soporte |
|---|---|---|---|---|---|
| 1 | 15-oct-2026 (antes del diseño semisintético) | Se abandona la variable respuesta observada | La auditoría muestra que la regla de atraso marca sobre todo errores de medición (Apéndice D) | Reportes de saldos de FINAGRO; ningún modelo entrenado con la nueva respuesta | Marcas de tiempo de los scripts de auditoría de esa fecha; Apéndice D |
| 2 | 21 a 25-oct-2026 (A) | Diseño semisintético: tres mecanismos, frecuencias de 5 y 10 %, 100 réplicas, error de recuperación como medida principal | Plan de trabajo del director del 21-oct-2026 | Ninguna métrica de modelos | Plan del director; protocolo registrado |
| 3 | 25-oct-2026, 15:54 (A) | Población de 408 667 créditos desde los desembolsos y particiones por cosecha | Alcance del estudio | Solo covariables, de todas las cosechas (incluida 2024Q3) | Huella de la base en el registro; marca de tiempo de la base |
| 4 | 25-oct-2026, antes de las 16:05 (A) | Cuatro modelos (se agrega el GLM flexible); parte no lineal del 50 % de la varianza del índice; AUC ideal de 0,72; ajuste conjunto del intercepto α y de la escala ω (el plan preveía solo α) | Separar la ganancia de modelar curvas de la de pasar a árboles; igualar la dificultad entre mecanismos | Probabilidades del generador (p) en entrenamiento; ninguna respuesta Y simulada ni métrica de modelos | Protocolo registrado; huella del generador |
| 5 | 25-oct-2026, antes de las 16:05 (A) | Se retiran `puntos_adicionales` e `indicador_lec` del generador | Cambio de régimen de esas variables entre 2023 y 2024 | Distribución de las covariables por cosecha, incluidas validación y prueba; ninguna métrica de modelos | Registro de cambios del protocolo; huella del generador |
| 6 | 25-oct-2026, 16:18 (A) | Presupuesto de Random Forest: 200 árboles, submuestreo del 50 % y hojas de 200 y 500 créditos | Tiempo de ajuste (hasta 321 s por ajuste con la rejilla original) | Tiempos de una réplica de M1 al 5 % (semilla 1). Esa corrida también calculó métricas de validación y de prueba; la decisión se basó en los tiempos | Archivos `v3_e4_*_tiempo` (marca 16:18) |
| 7 | 25-oct-2026, desde las 16:18 (piloto) | Selección de configuraciones por el menor Brier medio de **validación** | Regla del protocolo | `b4_piloto.py` calcula métricas de validación y de prueba para todas las configuraciones, pero **selecciona solo con el Brier de validación** | Código del piloto (registrado); `v3_e4_piloto_validacion.csv` |
| 8 | 25-oct-2026, 17:45 a 18:40 (B) | Acotamiento de las variables continuas en los dos GLM (percentiles 0,5 y 99,5 de entrenamiento) y repetición de la parte GLM del piloto | Sin acotar, la extrapolación de los splines hacía que el GLM flexible tuviera en M2 un error de recuperación 3,3 veces el de XGBoost (0,000294 frente a 0,000089) | **Métricas de prueba de las réplicas piloto 1 a 5** (tabla del piloto parcial, con M1 al 5 y al 10 % y M2 al 5 %, `v3_e5_tabla_principal_piloto.csv`, 17:45), además de las de validación. Las respuestas del piloto (semillas 1-5) son distintas de las de las réplicas finales (semillas 1000 + r) | `evidencia_original/piloto_antes_de_acotar/` (marcas 17:45 y 18:41) |
| 9 | 25-oct-2026, 17:45 a 18:55 (B) | Margen del error de recuperación: de 10 % relativo a 0,02 × error de la referencia constante | Con el margen relativo, diferencias de 0,00001 entre modelos casi perfectos de M1 se leían como claras | La misma tabla del piloto parcial, con métricas de prueba de las réplicas piloto | Registro de cambios del protocolo |
| 10 | 25-oct-2026, 18:55 (B) | Configuraciones congeladas. Tras acotar cambiaron cinco configuraciones de los GLM, elegidas de nuevo por el Brier de validación; las de Random Forest y XGBoost no cambiaron | Repetición del piloto de los GLM | Brier de validación | `v3_e4_config_congelada.json` (en el registro) y `..._sin_acotar.json` |
| 11 | 25-oct-2026, 18:58 (B) | Registro del protocolo con las huellas de diez archivos | Congelar el diseño antes del cómputo final | — | `v3_e5_registro.json` |
| 12 | 25-oct-2026, 19:00, a 26-oct-2026, 17:28 (C) | 100 réplicas finales por escenario, sin cambios de diseño | Protocolo | Ninguna: los resultados se leyeron al terminar | `v3_e5_metricas.csv` (marca 26-oct 17:28) |
| 13 | 26 y 27-oct-2026 (C) | Análisis complementarios: re-ejecución de las réplicas 1-10, sensibilidad del generador, validación temporal y precisión promedio | Responder observaciones del director; no modifican las réplicas finales | Resultados finales ya conocidos | Fila del 26-oct en el registro de cambios del protocolo; marcas de tiempo de los archivos `v3_e6_*` |
| 14 | 27-oct-2026 en adelante (C) | Cambios de redacción y notación: la escala del generador pasa de η a ω y «oráculo» a «modelo ideal» | Claridad; η designa el predictor del GLM | — | Tesis; el protocolo registrado conserva la notación original |
| 15 | 19-nov-2026 (C) | Ajustes para el aval: verificación por niveles, cronología, precisiones de redacción; la etiqueta «PR-AUC» de `tab_e6_prauc.tex` pasa a «AP» (precisión promedio), sin cambiar sus valores | Reporte de cierre del director (16-nov-2026) | Resultados ya conocidos; ningún resultado se recalcula | Esta versión del paquete; la del 2-nov se identifica por `evidencia_original/manifiesto_entrega_2026_11_02.csv` |

**Independencia de la evaluación.** La partición de prueba (cosecha 2024Q3) no se usó para seleccionar
configuraciones: la selección usa solo el Brier de validación. Sin embargo, las métricas de prueba de las réplicas
piloto sí se consultaron antes de congelar el protocolo y motivaron dos cambios: el acotamiento de los GLM y el margen
del error de recuperación (filas 8 y 9). Las réplicas finales usan realizaciones nuevas de la respuesta simulada
(semillas 1000 + r) sobre **las mismas covariables**: son nuevas realizaciones de Y, no una muestra externa de
créditos.

**Versión revisada del protocolo.** `evidencia_original/protocolo_E2_con_registro_de_cambios_posterior.md` es el
protocolo registrado con una fila adicional en su registro de cambios (análisis complementarios, 26-oct-2026). Por
esa fila su huella ya no coincide con la registrada; el original, sin modificar, es
`evidencia_original/registro_congelado/protocolo_E2.md`.

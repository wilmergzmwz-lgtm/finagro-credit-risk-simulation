# Protocolo E2 del estudio semisintético

*Borrador del 25 de octubre de 2026. Se congela con fecha y huella antes del cómputo final; los cambios posteriores van al registro de la sección 9.*

## Formulación

**Título.** Comparación de modelos de riesgo crediticio mediante simulación de incumplimiento sobre covariables reales de créditos FINAGRO.

El título no nombra los modelos; se nombran en el resumen y en los objetivos (respuesta a E07).

**Pregunta.** ¿Cómo cambia el desempeño de GLM, Random Forest y XGBoost al estimar probabilidades de incumplimiento simuladas, bajo distintas relaciones entre las características de los créditos y el evento y bajo distintas frecuencias del evento?

**Objetivo general.** Comparar estos modelos mediante un experimento semisintético reproducible, con covariables reales de créditos FINAGRO y probabilidades generadoras conocidas, evaluando la recuperación de probabilidades, la calibración y la discriminación.

**Objetivos específicos.**
1. Documentar las limitaciones de medición de la variable respuesta observable en los microdatos públicos y delimitar la población y las covariables utilizables (anexo E1).
2. Diseñar e implementar mecanismos de simulación transparentes y escenarios de frecuencia del evento.
3. Comparar el desempeño y la variabilidad de los modelos, y explicar los límites de transferencia de los resultados a una aplicación real.

## 1. Alcance

| Elemento | Acuerdo |
|---|---|
| Unidad de análisis | Crédito (una fila por crédito) |
| Población | V3: 408 667 créditos agropecuarios de plazo mayor de 24 meses desembolsados entre 2023Q1 y 2024Q3, construidos desde los archivos de desembolsos (E3), **sin exigir registro ni permanencia en el reporte de saldos**. Las exclusiones (normalización, cadenas no agropecuarias, plazo de 24 meses o menos, calidad de covariables) se justifican por alcance o calidad, no por la etiqueta |
| Momento de predicción | Desembolso: solo características conocidas en esa fecha |
| Evento hipotético | Y = 1 representa «incumplimiento de 90 días o más durante los primeros 21 meses». Es una **respuesta simulada**; no se observa en los datos |
| Qué es real y qué es simulado | X: características reales de los créditos. p: probabilidad fijada por el generador. Y: realización simulada. p̂: estimación del modelo |

## 2. Datos

**Covariables.** Las variables conocidas al desembolso de la especificación anterior, con estas correcciones:
- `periodicidad_tasa_indexacion`: se conserva con su significado correcto (periodicidad de la tasa IBR).
- `tipo_productor`: categorías homologadas por el cambio de taxonomía de febrero de 2023.
- `nuevo`: primera operación del beneficiario desde 2000, según FINAGRO.
- Se retiran `quintil_vc` (no es un campo oficial y repite `valor_credito`) y `region_agricola` (se deriva del departamento). Quedan **13 covariables**: `valor_credito`, `plazo`, `cuotas`, `puntos_adicionales`, `indicador_lec`, `nuevo`, `tipo_cartera`, `tipo_productor`, `periodicidad_tasa_indexacion`, `cadena`, `eslabon_cadena`, `cod_destino` y `codigo_dane_depto`.

**Particiones** (por cosecha de desembolso; se congelan en E3):

| Conjunto | Cosechas | Uso |
|---|---|---|
| Entrenamiento | 2023Q1-2024Q1 | Ajuste de modelos y del intercepto del generador |
| Validación | 2024Q2 | Hiperparámetros (Brier) y parada temprana |
| Prueba | 2024Q3 | Evaluación; nunca se usa para decidir nada |

Con un generador fijo, la partición temporal estudia el efecto de los cambios de composición entre cosechas. **No valida incumplimientos reales.** Las versiones anteriores del trabajo ya habían examinado 2024Q3 con la etiqueta real. Aquí la Y de prueba es nueva en cada réplica y el generador no usa esa etiqueta, de modo que la exposición previa solo alcanza a las covariables. El preprocesamiento (one-hot, categorías infrecuentes y nuevas, escalamiento) se aprende solo con entrenamiento. Sin identificador de deudor no se puede separar por productor; se declara como limitación.

## 3. Generador

p<sub>i,s</sub> = 1 / [1 + exp(−(α<sub>s</sub> + η · f<sub>m</sub>(X<sub>i</sub>)))] · Y<sub>i,s,r</sub> ~ Bernoulli(p<sub>i,s</sub>), independientes condicionadas a X

| Mecanismo | f<sub>m</sub>(X) | Propósito |
|---|---|---|
| **M1** lineal | Suma de efectos de las variables continuas estandarizadas y de indicadores de categorías | Estructura compatible con un GLM logístico |
| **M2** no lineal suave | Mismas variables con curvaturas y saturaciones explícitas (por ejemplo, efecto en U del plazo, saturación del monto) | Qué pasa cuando la forma lineal es insuficiente |
| **M3** interacciones | M1 más interacciones y umbrales fijados de antemano (por ejemplo, productor nuevo × pequeño, plazo largo × tipo de cartera) | Recuperación de estructuras que dependen de varios atributos |

- **Variables del generador:** un subconjunto pequeño (6 a 8) **de las 13 covariables de los modelos**, con la misma codificación (por ejemplo, `tipo_productor` homologado), para que ningún modelo enfrente una señal que no puede ver. Cada variable lleva su signo y su apoyo en la literatura cuando exista. Los coeficientes se declaran como **decisiones de diseño**, no como efectos crediticios estimados. No se usan la etiqueta invalidada, las salidas del reporte ni las señales de dificultad del reporte.
- **Estructura:** el índice es f<sub>m</sub> = L + N<sub>m</sub>, con L la parte lineal común. En M1, N = 0. En M2 (curvas) y M3 (interacciones y umbrales), la parte no lineal N<sub>m</sub> se escala para aportar el **50 % de la varianza del índice** en entrenamiento. Así M2 y M3 se separan de M1 en una medida declarada y no por una magnitud arbitraria. Como diagnóstico se reporta la **brecha lineal**: el AUC del oráculo menos el AUC de la mejor aproximación logística lineal de p.
- **Frecuencias:** π = 5 % y 10 %. La media de p en entrenamiento se fija en π mediante α<sub>s</sub>. La misma función se aplica en validación y prueba, sin reajustar.
- **Dificultad:** se igualan los tres mecanismos con el **AUC esperado del oráculo**, calculado exactamente con p (sin depender de una realización de Y), con un objetivo de 0,72. Para cada combinación de mecanismo y frecuencia se resuelven juntos η y α<sub>s</sub> en entrenamiento, porque el AUC también depende de la frecuencia. El valor de 0,72 se justifica con el rango de discriminación reportado en la literatura de scoring de crédito, no con resultados anteriores de este trabajo, que dependían de la etiqueta invalidada.
- **Simplificaciones declaradas:** respuestas independientes condicionadas a X, sin choques comunes ni dependencia por productor o por período.
- **Comprobaciones:** p en (0, 1) y su dispersión documentada; la misma semilla reproduce Y; ningún modelo recibe p.

Escenarios: 3 mecanismos × 2 frecuencias = **6**.

## 4. Modelos

| Modelo | Especificación | Ajuste |
|---|---|---|
| GLM lineal | Regresión logística con variables continuas estandarizadas e indicadores de categorías, con penalización L2 | Fuerza de la penalización elegida en el piloto por Brier en validación y luego congelada |
| GLM flexible | La misma logística con B-splines cúbicos con extrapolación lineal en las cuatro variables continuas (nodos en cuantiles de entrenamiento) y penalización L2 | Número de nodos y penalización elegidos en el piloto por Brier en validación y luego congelados |
| Random Forest | Bosque de clasificación | Rejilla pequeña en el piloto, elegida por Brier en validación y luego congelada |
| XGBoost | Árboles potenciados | Rejilla pequeña en el piloto; parada temprana en validación |
| Referencia | Probabilidad constante igual a la frecuencia de entrenamiento | — |

El GLM flexible separa dos fuentes de ventaja: cuánto se gana al permitir curvas dentro de la familia logística y cuánto al pasar a árboles. No incluye interacciones, así que en M3 se espera que solo los árboles las capturen. Las categorías con menos de 50 créditos en entrenamiento se agrupan en «otra» (por ejemplo, las periodicidades diaria y semanal, con 25 y 2 créditos, y los destinos infrecuentes de los 259 códigos), y las categorías nuevas de validación o prueba se asignan a «otra». Sin sobremuestreo ni ponderación de clases; las probabilidades se usan sin recalibrar. En cada réplica todos los modelos se vuelven a entrenar con exactamente las mismas Y.

## 5. Evaluación (en prueba)

| Medida | Definición | Papel |
|---|---|---|
| **Error de recuperación** | Media de (p̂ − p)². Se reporta también relativo a la referencia constante (1 − error del modelo / error de la referencia), porque su escala cambia con la frecuencia | **Principal** |
| Brier | Media de (p̂ − Y)² | Secundaria |
| Calibración | Intercepto con pendiente fijada en 1 e intercepto y pendiente estimados conjuntamente (logística de Y sobre logit p̂); curva por deciles con tamaño de grupo y p media | Secundaria |
| AUC | Ordenamiento de positivos y negativos simulados | Secundaria |
| Captura del 10 % | Fracción de positivos en el 10 % de mayor p̂; empates por orden aleatorio con semilla | Secundaria |
| Costo | Tiempo de entrenamiento en el mismo equipo | Descriptiva |

**Comparación.** Diferencias emparejadas por réplica (GLM flexible − GLM lineal, RF − GLM flexible, XGBoost − GLM flexible y XGBoost − RF): media, desviación estándar entre réplicas, MCSE = DE/√R y porcentaje de réplicas en que gana cada modelo. Una diferencia se lee como **clara** solo si supera el margen práctico (AUC: 1 punto; error de recuperación: 2 puntos en la escala de la referencia constante, es decir |ΔER| > 0,02 × ER de la constante) y su media es mayor que dos MCSE. Una diferencia pequeña o incierta no es superioridad.

## 6. Réplicas

- Piloto: 5 réplicas por escenario, con semillas 1-5 que **se excluyen** del análisis final. El piloto fija hiperparámetros, presupuesto y tiempos.
- Final: R = 100 por escenario, ampliable hasta 200 si el MCSE de alguna diferencia principal supera la cuarta parte de su margen práctico. La tolerancia se liga al margen y no al valor de la diferencia, para que un empate no obligue a ampliar sin fin. Si se llega a 200 sin esa precisión, se informa.
- Semillas separadas: generación de Y = 1000 + r; algoritmos = 5000 + r. Se registran todas.
- Si el costo lo exige, se usa una muestra fija de créditos, elegida antes de la evaluación, y se declara.
- Los fallos de ajuste y las métricas no definidas se registran; no se eliminan.

## 7. Interpretación

**Conclusiones permitidas:** del tipo «bajo el mecanismo M2 y la frecuencia del 5 %, el modelo X presentó menor error de recuperación, con esta diferencia y esta precisión Monte Carlo». Cada ventaja se liga al mecanismo y a la configuración evaluada.

**Conclusiones no permitidas:**
- que algún modelo estime el riesgo real de los productores de FINAGRO;
- que sirva para otorgar crédito;
- que un algoritmo sea superior en general.

**Trabajo futuro:** componente macroeconómico y climático; escenarios de cartera; validación con eventos reales (requiere datos internos de las entidades).

## 8. Entrega

- Base congelada con su huella (E3); ficha del generador y reporte del piloto (E4).
- Métricas por réplica, escenario y modelo; tiempos y fallos (E5).
- Tabla principal, figura de recuperación o calibración y figura de diferencias.
- Scripts con semillas y un comando por tabla y figura.
- Comprobación de reproducibilidad: rehacer una réplica completa por escenario.

## 9. Registro de cambios

| Fecha | Cambio | Motivo |
|---|---|---|
| 25-oct-2026 | Borrador inicial | — |
| 25-oct-2026 | Título del asesor; tres modelos sin GLM flexible; dificultad igualada (AUC del oráculo de 0,72); se retiran quintil_vc y region_agricola | Decisiones del autor |
| 26-oct-2026 | Análisis complementarios posteriores a las réplicas finales, sin modificarlas: (1) re-ejecución diagnóstica de las réplicas 1 a 10 con las mismas semillas para obtener KS, curvas ROC, PSI, desempeño en 2024Q2 e importancia por permutación, y comprobar la reproducibilidad (`v3_e6_diagnostico.py`); (2) sensibilidad a los supuestos del generador en M2 y M3 al 5 %: proporción no lineal del 25 % y 75 % y AUC del oráculo de 0,65 y 0,80, con 20 réplicas, semillas 3000 + r y 7000 + r y configuraciones del escenario base sin reajustar (`v3_e6_sensibilidad.py`) | Comparación con la versión revisada y condición de P p. 3 |
| 25-oct-2026 | **Protocolo congelado** antes de las réplicas finales: configuraciones del piloto (menor Brier medio en validación; Random Forest con 30 % de variables por partición y hojas de 200; XGBoost con profundidad 3, salvo M3 al 10 % con 5; GLM según `data/v3_e4_config_congelada.json`). Huellas en `data/v3_e5_registro.json` | Cierre de E4 |
| 25-oct-2026 | (1) Las continuas se acotan en los percentiles 0,5 y 99,5 de entrenamiento en los dos GLM, como en el generador: sin acotar, la extrapolación lineal de los splines en los extremos (créditos desde 3 680 pesos) duplicaba el error del GLM flexible en M2; los árboles no dependen de la escala y no se modifican. Se repite la parte GLM del piloto. (2) El margen del error de recuperación pasa del 10 % del error del segundo modelo a 0,02 × ER de la constante: con el 10 % relativo, diferencias de 0,00001 entre modelos casi perfectos (M1) se leían como claras | Prueba del análisis con el piloto parcial (E4/E5), antes del cómputo final |
| 25-oct-2026 | Generador sin `puntos_adicionales` ni `indicador_lec`: el margen pasa de una mediana de 1,9-4,3 puntos (2023) a 6,7 (2024Q2-Q3) por cambio de régimen de precios, y la LEC depende del presupuesto anual; en el generador convertirían esos cambios en saltos del riesgo simulado. Quedan 6 variables (monto, plazo, nuevo, pequeño, sustitutiva, cadena) | Diagnóstico del generador (E4) |
| 25-oct-2026 | Presupuesto de Random Forest: 200 árboles, submuestreo del 50 % por árbol, rejilla de hojas de 200 y 500 créditos (antes 50 y 200). Un ajuste con la rejilla original tardaba hasta 321 s; el cambio mantiene los datos completos y las 100 réplicas | Medición de tiempos del piloto (E4) |
| 25-oct-2026 | Población V3 (408 667) construida en E3 desde los desembolsos; particiones de 305 165 / 52 336 / 51 166 créditos | Entregable E3 |
| 25-oct-2026 | Revisión de auditoría: se incluye el GLM flexible (cuatro modelos); parte no lineal fijada en el 50 % de la varianza del índice y brecha lineal como diagnóstico; GLM con L2 y agrupación de categorías infrecuentes; AUC esperado del oráculo resuelto por escenario; regla de ampliación de réplicas ligada al margen; error de recuperación relativo; plazo > 24 como alcance; modelos nombrados en el resumen | Revisión de auditoría y decisión del autor |

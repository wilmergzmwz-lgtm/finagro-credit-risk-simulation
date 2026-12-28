# Registro de ejecución de la comprobación corta

- Fecha: 2026-11-19 13:26 (duración 7 min)
- Sistema operativo: Windows-11-10.0.26200-SP0
- Procesador: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel; núcleos lógicos: 16
- Versiones: Python 3.12.7; numpy 1.26.4; pandas 2.2.2; scipy 1.13.1; scikit-learn 1.5.2; xgboost 3.2.0; matplotlib 3.9.2
- Versiones con que se obtuvieron los resultados de la tesis: Python 3.12.7; numpy 1.26.4; pandas 2.2.2; scipy 1.13.1; scikit-learn 1.5.2; xgboost 3.2.0; Windows 11
- Comando: `python comprobacion_corta.py M2_p05 M3_p05` desde `codigo/`

## Pasos ejecutados

| Comando | Código de salida | Segundos |
|---|---|---|
| `python verificar_huellas.py` | 0 | 2.4 |
| `python verificar_huellas.py --referencia` | 0 | 2.4 |
| `python b6_analisis.py` | 0 | 7.6 |
| `python b7_tablas.py` | 0 | 2.3 |
| `python c1_descriptivos.py` | 0 | 17.6 |
| `python c5_prauc.py tabla` | 0 | 5.3 |
| `python c6_complementario.py` | 0 | 22.6 |
| `python c7_destino_proxy.py` | 0 | 23.0 |
| `python c8_diagrama_flujo.py` | 0 | 5.3 |
| `python verificar_huellas.py --equivalencia` | 0 | 5.0 |

## Nivel 1. Integridad

```
NIVEL 1. INTEGRIDAD (SHA-256, igualdad byte a byte)
1a. Registro congelado del 25-oct-2026 18:58 (antes de las réplicas finales)
   identico  evidencia_original/registro_congelado/protocolo_E2.md
   identico  datos/v3_e4_config_congelada.json
   identico  datos/v3_e3_base.parquet
   identico  datos/v3_e4_p.parquet
   identico  datos/v3_e4_generador.json
   identico  evidencia_original/registro_congelado/v3_sim_comun.py
   identico  evidencia_original/registro_congelado/v3_e4_generador.py
   identico  evidencia_original/registro_congelado/v3_e4_piloto.py
   identico  evidencia_original/registro_congelado/v3_e5_replicas.py
   identico  evidencia_original/registro_congelado/v3_e5_analisis.py
1b. Archivos del paquete frente a manifiesto_paquete.csv
   106 de 106 identicos
Resultado nivel 1: todo coincide
Referencia creada en referencia_local/ con 47 archivos verificados en el nivel 1
```

## Nivel 2. Equivalencia numérica de lo regenerado

```
NIVEL 2. EQUIVALENCIA NUMÉRICA (tolerancia relativa 1e-09 y absoluta 1e-12)
2a. datos/ frente a la referencia (referencia_local/)
   47 idénticos byte a byte y 0 con huella distinta pero contenido equivalente
2b. Tablas regeneradas frente a las que incluye la tesis
   20 tablas iguales a las de la tesis
2c. Las figuras no se comparan (son imágenes)
Resultado nivel 2: todo equivalente
```

## Nivel 3. Re-entrenamiento de la réplica 1

Semillas: generación 1000 + r y algoritmo 5000 + r, con r = 1. Configuraciones congeladas de `datos/v3_e4_config_congelada.json`. «Coincide» exige ER con tolerancia relativa 1e-9 y absoluta 1e-12, AUC con tolerancia relativa 1e-9 y, en XGBoost, el mismo número de árboles.

| Escenario | Modelo | Configuración | ER guardado | ER re-ejecutado | AUC guardado | AUC re-ejecutado | Árboles guardados / re-ejecutados | Resultado |
|---|---|---|---|---|---|---|---|---|
| M2_p05 | glm_lineal | `{"C": 1.0}` | 0.000664122 | 0.000664122 | 0.723725 | 0.723725 | — | coincide |
| M2_p05 | glm_flexible | `{"n_knots": 8, "C": 1.0}` | 0.000163886 | 0.000163886 | 0.739655 | 0.739655 | — | coincide |
| M2_p05 | rf | `{"max_features": 0.3, "min_samples_leaf": 200}` | 0.000366500 | 0.000366500 | 0.732106 | 0.732106 | — | coincide |
| M2_p05 | xgb | `{"max_depth": 3}` | 0.000137531 | 0.000137531 | 0.737598 | 0.737598 | 358 / 358 | coincide |
| M3_p05 | glm_lineal | `{"C": 0.1}` | 0.001407048 | 0.001407048 | 0.687251 | 0.687251 | — | coincide |
| M3_p05 | glm_flexible | `{"n_knots": 8, "C": 1.0}` | 0.001272362 | 0.001272362 | 0.689944 | 0.689944 | — | coincide |
| M3_p05 | rf | `{"max_features": 0.3, "min_samples_leaf": 200}` | 0.000335480 | 0.000335480 | 0.720711 | 0.720711 | — | coincide |
| M3_p05 | xgb | `{"max_depth": 3}` | 0.000100967 | 0.000100967 | 0.726565 | 0.726565 | 314 / 314 | coincide |

- M2_p05: orden por ER guardado xgb < glm_flexible < rf < glm_lineal; re-ejecutado xgb < glm_flexible < rf < glm_lineal (igual).
- M3_p05: orden por ER guardado xgb < rf < glm_flexible < glm_lineal; re-ejecutado xgb < rf < glm_flexible < glm_lineal (igual).

## Qué coincide, qué difiere y qué no se ejecutó

- Integridad (nivel 1): coincide.
- Equivalencia de lo regenerado (nivel 2): todo equivalente.
- Re-entrenamiento (nivel 3): 8 de 8 ajustes coinciden. Una diferencia aquí no se atribuye a una causa: el script no la aísla.
- No se ejecutó: la reconstrucción desde los archivos de FINAGRO (a1-a3, b1-b3), el piloto (b4), las 100 réplicas finales (b5) ni los análisis complementarios completos (c2-c4 y c5 con re-entrenamiento).

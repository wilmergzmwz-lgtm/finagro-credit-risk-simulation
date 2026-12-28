# Comparing Credit Risk Models Through Default Simulation on Real Covariates of FINAGRO Agricultural Loans

Code and derived data for the article of the same title by **Wilmer German Zambrano Murillo** and
**Camilo Rengifo Gutierrez** (Faculty of Engineering, Universidad de La Sabana, Chía, Colombia).
The article is derived from the first author's master's thesis in Applied Analytics.

> **Status:** manuscript under preparation. The citation will be added here once it is published.

## What the study does

Public loan-level microdata from Colombia's Fund for the Financing of the Agricultural Sector (FINAGRO)
do not allow a reliable default label to be built. The study therefore keeps the **real covariates of
408,667 medium- and long-term agricultural loans** (2023Q1–2024Q3) and **simulates default** with three
known mechanisms (linear, smooth non-linear and interactions) at frequencies of 5% and 10%. Over 100
replicates per scenario, it compares how well four models recover the known probabilities: a linear
logistic regression, a spline logistic regression, a random forest and XGBoost.

## Repository structure

```
finagro-credit-risk-simulation/
├── README.md                  this file
├── LICENSE
├── article_figures/
│   ├── make_article_figures.py    draws Figs. 1-5 of the article from the saved results
│   └── figures/                   the five figures (vector PDF)
└── paquete_reproducible/      full reproducible package of the study (documented in Spanish)
    ├── README.md                  detailed instructions, verification levels and seeds
    ├── requirements.txt           exact library versions
    ├── notebook_tesis_reproducible.ipynb
    ├── codigo/                    scripts, numbered in execution order
    ├── datos/                     intermediate results and per-replicate metrics
    ├── datos_finagro/             place for the raw FINAGRO files (see LEEME.txt)
    ├── docs/                      chronology of design decisions
    ├── evidencia_original/        frozen protocol, scripts and hashes registered before the final replicates
    └── registro/                  execution logs of the short check
```

The reproducible package was written for the thesis, so its documentation, file names and code
comments are in Spanish. Its contents are kept unchanged so that the integrity checks
(SHA-256 manifest) still pass.

## Quick start

Python 3.12 was used. Install the exact versions and redraw the article figures:

```bash
pip install -r paquete_reproducible/requirements.txt
cd article_figures
python make_article_figures.py
```

To regenerate the tables of the study from the saved results and run the short verification
(integrity, numerical equivalence and retraining of replicate 1 of M2 and M3 at 5%, about 10 minutes):

```bash
cd paquete_reproducible/codigo
python comprobacion_corta.py
```

Neither step requires the raw FINAGRO files.

## Where each result of the article comes from

Scripts are in `paquete_reproducible/codigo/` and their outputs in `paquete_reproducible/datos/`.

| Article | Script | Main output |
|---|---|---|
| Audit of the response variable (Sec. II-C) | `a1_auditoria_datos.py`, `a2_auditoria_reglas.py`, `a3_auditoria_muestra.py` | `auditoria_*.csv` |
| Data and population (Sec. III-B) | `b1_base.py`, `b2_diccionario.py` | `v3_e3_base.parquet`, `v3_e3_flujo.csv` |
| Generator, Tables I and II | `b3_generador.py` | `v3_e4_generador.json`, `v3_e4_diagnosticos.csv` |
| Pilot and frozen configurations, Table III | `b4_piloto.py` | `v3_e4_config_congelada.json` |
| Final replicates (100 × 6 scenarios × 4 models) | `b5_replicas.py` | `v3_e5_metricas.csv` |
| Tables IV and V, Figs. 2 and 3, Monte Carlo errors | `b6_analisis.py` | `v3_e5_tabla_principal.csv`, `v3_e5_diferencias.csv`, `v3_e5_calibracion.csv` |
| Average precision and top-5% capture | `c5_prauc.py` | `v3_e6_prauc.csv` |
| Permutation importance | `c2_diagnostico.py` | `v3_e6_diag_importancia.csv` |
| Expanding-window validation and random split, Fig. 4 | `c3_temporal.py` | `v3_e6_temporal.csv` |
| Sensitivity analysis, Fig. 5 | `c4_sensibilidad.py` | `v3_e6_sens_metricas.csv` |

Scripts that retrain models (`b4`, `b5`, `c2`–`c5`) were run once; their results are saved in `datos/`.
Running them again takes hours (about 18 h for the final replicates on a 16-thread machine).

## Data

The raw data are FINAGRO's open-access credit microdata (quarterly disbursement and balance files),
available at <https://www.finagro.com.co/estadisticas/microdatos/credito>. They are not included
because of their size (about 8 GB). `paquete_reproducible/datos_finagro/LEEME.txt` lists the 22 files
needed, and `paquete_reproducible/datos/finagro_sha256.csv` holds their SHA-256 hashes. The microdata are anonymized: `id_credito` is a report identifier,
not personal data.

## Seeds

Chain effects of the generator: 2026. Final replicates: generation seed 1000 + r and algorithm seed
5000 + r, for r = 1, …, 100. Pilot: generation seeds 1–5 and algorithm seed 9000 + r. Audit sample:
20261025.

## License

The code is released under the MIT License (see `LICENSE`). The derived data come from FINAGRO's
public microdata; please cite FINAGRO as the original source.

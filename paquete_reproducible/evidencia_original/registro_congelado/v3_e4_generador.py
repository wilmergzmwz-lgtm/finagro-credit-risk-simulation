# -*- coding: utf-8 -*-
"""
Entregable E4 - Generador de incumplimiento simulado (protocolo E2, seccion 3).
==============================================================================
Separa tres objetos: X (caracteristicas reales de los creditos, base E3), p (probabilidad
fijada por el generador) e Y (realizacion simulada). Los modelos solo veran X e Y; p se
reserva para evaluar.

    p_i,s = 1 / (1 + exp(-(alpha_s + eta_s * f_m(X_i))))      Y_i,s,r ~ Bernoulli(p_i,s)

Variables del generador (6 de las 13 covariables de los modelos, misma codificacion). Los
coeficientes son DECISIONES DE DISENO, no efectos crediticios estimados:
  z_valor  log(valor_credito) estandarizado        beta = -0.35  creditos mas grandes, menor riesgo
  z_plazo  plazo estandarizado                     beta = +0.30  mayor horizonte, mas incertidumbre
  nuevo   primera operacion desde 2000            beta = +0.40  sin historial crediticio previo
  pequeno  tipo_productor homologado = Pequeno     beta = +0.30  menor capacidad de absorber choques
  sustit   tipo_cartera = Sustitutiva              beta = +0.20  efecto de diseno
  u_cadena efecto por cadena ~ N(0, 0.35^2), sorteado una sola vez (semilla 2026); cadenas no
           vistas en entrenamiento reciben 0
No se usa puntos_adicionales: su mediana pasa de 1,9-4,3 puntos en 2023 a 6,7 en 2024Q2-Q3 (cambio
de regimen de precios, no de riesgo del productor); en el generador convertiria un cambio de tarifa
en un salto del incumplimiento simulado. Tampoco indicador_lec, que depende del presupuesto anual
de subsidios. Ambas siguen como covariables de los modelos.
Las variables continuas se acotan en los percentiles 0,5 y 99,5 de entrenamiento y se
estandarizan con media y desviacion de entrenamiento.

Mecanismos (f = L + k*N; L = parte lineal comun):
  M1  f = L
  M2  N = curvas: z_plazo^2 + softplus(-2 (z_valor + 0.5))  (riesgo que sube con fuerza en
          los montos pequenos y efecto en U del plazo)
  M3  N = interacciones y umbrales: 1.2 nuevo*pequeno + 1.0 [plazo > 84]*(1 - pequeno)
          + 0.8 z_plazo*nuevo + 0.8 [z_valor < -1]*[u_cadena > 0]
  N se residualiza (minimos cuadrados en entrenamiento) sobre el diseno lineal del generador
  (constante, variables continuas, indicadores y dummies de cadena), de modo que es la parte
  puramente no lineal; k = DE(L)/DE(N) en entrenamiento, para que N aporte el 50 % de la
  varianza del indice.
Calibracion por escenario (mecanismo x frecuencia pi en {5 %, 10 %}): se resuelven juntos eta
y alpha en entrenamiento para que la media de p sea pi y el AUC esperado del oraculo sea 0,72.

Salidas (data/):
  v3_e4_p.parquet            id_credito, particion y p de los 6 escenarios
  v3_e4_generador.json       especificacion completa (coeficientes, efectos de cadena,
                             residualizacion, k, eta, alpha)
  v3_e4_diagnosticos.csv     media, dispersion y percentiles de p; AUC esperado por particion;
                             brecha lineal
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
D = Path(r'C:/Users/wilme/OneDrive/Documentos/Analitica Aplicada/Tesis/Finagro/data')
BETA = dict(z_valor=-0.35, z_plazo=0.30, nuevo=0.40, pequeno=0.30, sustit=0.20)
SD_CADENA, SEM_CADENA = 0.35, 2026
AUC_OBJ, FRECS = 0.72, [0.05, 0.10]


def auc_esperado(score, p):
    """AUC esperado de un puntaje cuando el evento de cada credito ocurre con probabilidad p:
    sum_{i != j} p_i (1 - p_j) [s_i > s_j] (+1/2 empates) / sum_{i != j} p_i (1 - p_j)."""
    o = np.argsort(score, kind='mergesort')
    s, pp = np.asarray(score)[o], np.asarray(p)[o]
    q = 1 - pp
    # agrupar empates de puntaje
    _, inicio, cuenta = np.unique(s, return_index=True, return_counts=True)
    P = np.add.reduceat(pp, inicio)
    Q = np.add.reduceat(q, inicio)
    PQ = np.add.reduceat(pp * q, inicio)
    q_antes = np.concatenate([[0], np.cumsum(Q)[:-1]])
    num = (P * q_antes).sum() + 0.5 * ((P * Q).sum() - PQ.sum())
    den = pp.sum() * q.sum() - (pp * q).sum()
    return num / den


B = pd.read_parquet(D / 'v3_e3_base.parquet')
tr = (B.particion == 'entrenamiento').values
lv = np.log(B.valor_credito.astype(float))
crudo = dict(valor=lv, plazo=B.plazo.astype(float))
acot = {}
X = pd.DataFrame(index=B.index)
for k_, v in crudo.items():
    lo, hi = np.percentile(v[tr], [0.5, 99.5])
    vc = v.clip(lo, hi)
    mu, sd = vc[tr].mean(), vc[tr].std()
    X[f'z_{k_}'] = (vc - mu) / sd
    acot[k_] = dict(p005=float(lo), p995=float(hi), media=float(mu), de=float(sd))
X['nuevo'] = B.nuevo.astype(float)
X['pequeno'] = (B.tipo_productor == 'Pequeño').astype(float)
X['sustit'] = (B.tipo_cartera == 'Sustitutiva').astype(float)
cad_tr = sorted(B.cadena[tr].unique())
rng = np.random.default_rng(SEM_CADENA)
efecto = dict(zip(cad_tr, rng.normal(0, SD_CADENA, len(cad_tr))))
X['u_cadena'] = B.cadena.map(efecto).fillna(0.0)

L = sum(BETA[c] * X[c] for c in BETA) + X.u_cadena
N_raw = {
    'M2': X.z_plazo ** 2 + np.logaddexp(0, -2 * (X.z_valor + 0.5)),
    'M3': (1.2 * X.nuevo * X.pequeno + 1.0 * (B.plazo > 84).astype(float) * (1 - X.pequeno)
           + 0.8 * X.z_plazo * X.nuevo + 0.8 * (X.z_valor < -1).astype(float) * (X.u_cadena > 0).astype(float)),
}
# diseno lineal del generador para residualizar
Dm = pd.concat([pd.Series(1.0, index=B.index, name='const'), X[['z_valor', 'z_plazo', 'nuevo', 'pequeno',
                                                                 'sustit']],
                pd.get_dummies(B.cadena.where(B.cadena.isin(cad_tr), 'otra'), prefix='cad', drop_first=True,
                               dtype=float)], axis=1)
F, spec_mec = {'M1': L.values}, {'M1': dict(k=0.0)}
for m, n in N_raw.items():
    coef, *_ = np.linalg.lstsq(Dm.values[tr], n.values[tr], rcond=None)
    res = n.values - Dm.values @ coef
    k = L.values[tr].std() / res[tr].std()
    f = L.values + k * res
    share = np.var(k * res[tr]) / np.var(f[tr])
    corr = np.corrcoef(L.values[tr], res[tr])[0, 1]
    F[m] = f
    spec_mec[m] = dict(k=float(k), participacion_no_lineal=float(share), corr_L_N=float(corr),
                       coef_residualizacion=dict(zip(Dm.columns, map(float, coef))))
    print(f'{m}: k = {k:.3f}; participacion no lineal en entrenamiento = {share:.3f}; corr(L, N) = {corr:.2e}')


def calibrar(f, pi):
    def alfa(eta):
        return brentq(lambda a: expit(a + eta * f[tr]).mean() - pi, -30, 30)

    def brecha(eta):
        a = alfa(eta)
        p = expit(a + eta * f[tr])
        return auc_esperado(f[tr], p) - AUC_OBJ
    eta = brentq(brecha, 0.05, 10, xtol=1e-6)
    return eta, alfa(eta)


P = B[['id_credito', 'particion']].copy()
diag, esc = [], {}
part = B.particion.values
for m, f in F.items():
    for pi in FRECS:
        eta, a = calibrar(f, pi)
        p = expit(a + eta * f)
        s = f'{m}_p{int(pi * 100):02d}'
        P[s] = p
        esc[s] = dict(mecanismo=m, frecuencia=pi, eta=float(eta), alpha=float(a))
        for pa in ['entrenamiento', 'validacion', 'prueba']:
            w = part == pa
            q = np.percentile(p[w], [1, 50, 99])
            diag.append(dict(escenario=s, particion=pa, creditos=int(w.sum()), media_p=p[w].mean(), de_p=p[w].std(),
                             p01=q[0], p50=q[1], p99=q[2], max_p=p[w].max(), pct_p_mayor_05=100 * (p[w] > 0.5).mean(),
                             auc_esperado_oraculo=auc_esperado(p[w], p[w])))
        print(f'{s}: eta = {eta:.4f}, alpha = {a:.4f}')
Dg = pd.DataFrame(diag)

# brecha lineal: mejor aproximacion logistica lineal de p con las 13 covariables (blanda: pesos p y 1-p)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ['log_valor', 'plazo', 'cuotas', 'puntos_adicionales', 'indicador_lec', 'nuevo']
CAT = ['tipo_cartera', 'tipo_productor', 'periodicidad_tasa_indexacion', 'cadena', 'eslabon_cadena', 'cod_destino',
       'codigo_dane_depto']
Xm = B.assign(log_valor=lv)[NUM + CAT].copy()
Xm[CAT] = Xm[CAT].astype(str)
ct = ColumnTransformer([('num', StandardScaler(), NUM),
                        ('cat', OneHotEncoder(min_frequency=50, handle_unknown='infrequent_if_exist'), CAT)])
brechas = []
idx_tr = np.where(tr)[0]
sub = np.random.default_rng(1).choice(idx_tr, 120000, replace=False)     # submuestra para el ajuste blando
te = part == 'prueba'
for s in esc:
    p = P[s].values
    Xs = pd.concat([Xm.iloc[sub], Xm.iloc[sub]])
    ys = np.r_[np.ones(len(sub)), np.zeros(len(sub))]
    ws = np.r_[p[sub], 1 - p[sub]]
    mod = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
    mod.fit(Xs, ys, logisticregression__sample_weight=ws)
    pl = mod.predict_proba(Xm[te])[:, 1]
    brechas.append(dict(escenario=s, auc_oraculo_prueba=auc_esperado(p[te], p[te]),
                        auc_lineal_prueba=auc_esperado(pl, p[te]),
                        brecha_lineal=auc_esperado(p[te], p[te]) - auc_esperado(pl, p[te]),
                        error_recuperacion_lineal=float(np.mean((pl - p[te]) ** 2)),
                        error_recuperacion_constante=float(np.mean((p[tr].mean() - p[te]) ** 2))))
Bl = pd.DataFrame(brechas)
Dg = Dg.merge(Bl, on='escenario', how='left')
Dg.loc[Dg.particion != 'prueba', Bl.columns.drop('escenario')] = np.nan
Dg.to_csv(D / 'v3_e4_diagnosticos.csv', index=False, encoding='utf-8-sig')
P.to_parquet(D / 'v3_e4_p.parquet', index=False)
json.dump(dict(beta=BETA, sd_cadena=SD_CADENA, semilla_cadena=SEM_CADENA,
               efecto_cadena={k: float(v) for k, v in efecto.items()}, acotamiento=acot, mecanismos=spec_mec,
               escenarios=esc, auc_objetivo=AUC_OBJ),
          open(D / 'v3_e4_generador.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
pd.set_option('display.width', 250)
print('\n', Dg[['escenario', 'particion', 'media_p', 'de_p', 'p01', 'p50', 'p99', 'pct_p_mayor_05',
                'auc_esperado_oraculo']].round(4).to_string(index=False))
print('\n', Bl.round(5).to_string(index=False))

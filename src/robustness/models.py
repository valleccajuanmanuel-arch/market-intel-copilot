"""Zoo de modelos de la Fase 1. Todos devuelven pronosticos de VARIANZA.

Decisiones que afectan la comparabilidad y quedan declaradas:

* **Imputacion.** Las features de texto tienen 8,6%-29,3% de NaN (dias sin noticias).
  Dropearlas haria que el modelo base y el de FinBERT se evaluen sobre filas distintas y
  romperia el test pareado de Diebold-Mariano. Se imputan con la media del TRAIN de cada fold
  (sin fuga). `m3` recibe los NaN crudos: HistGradientBoosting los maneja nativo, igual que en
  lo publicado. Las variantes `*_mi` agregan, ADEMAS de la imputacion, un indicador binario de
  faltante por feature de texto, para separar el efecto del texto del efecto de imputar
  (PREREGISTRO.md 11.6; sensibilidad, no primaria).

* **Niveles vs logs.** PREREGISTRO.md 11.1-11.2: la comparacion primaria va en LOGS, porque
  QLIKE = ln(h) + s/h no esta definida con h <= 0 y un OLS en niveles no restringe el signo
  del pronostico. En los modelos en logs los componentes HAR entran en logaritmo y el bloque
  FinBERT en niveles: los puntajes de sentimiento no son varianzas y pueden ser negativos.

* **Elegibilidad para QLIKE.** PREREGISTRO.md 11.4: se cuenta, sobre el pronostico CRUDO
  (antes de cualquier piso), cuantos salieron <= 0 y cuantos no finitos. Un modelo con al
  menos uno no positivo no es elegible para decidir con QLIKE. La regla descalifica, no
  promueve. `fit_predict` devuelve el crudo junto con el pisado para que el evaluador pueda
  aplicarla y medir la sensibilidad al piso.

* **Piso del pronostico.** Red de seguridad numerica, en `FLOOR_FRAC` x media del target en el
  train. Se reporta cuantos se pisaron. No sustituye a la regla de elegibilidad.

* **log-HAR.** Volver de logs con exp() subestima la media. Se corrige con el estimador de
  smearing de Duan calculado con los residuos del train de cada fold:
  `h = exp(X b) * mean(exp(residuos_train))`. Sin eso QLIKE lo penaliza por quedarse corto.

* **GARCH(1,1).** Se estima con `arch` sobre el train de cada fold (retornos x100 por
  estabilidad numerica) y despues se FILTRA hacia adelante con los parametros fijos, sin
  reestimar. El filtrado corre sobre la serie COMPLETA del activo (h[t] solo usa retornos
  hasta t-1, asi que no hay fuga) para que el pronostico de una fecha no dependa de que filas
  quedaron en la muestra de evaluacion. En T2 el pronostico es acumulado a 5 pasos, suma de
  las varianzas de t+1 a t+5, no 5 veces la de un paso. En T0, cuyo target es una varianza de
  ventana de 5 dias ya conocida en 4/5 al cierre de t, se usa la combinacion natural: media de
  las cuatro desviaciones cuadradas conocidas y el pronostico de un paso.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FLOOR_FRAC = 1e-3
GARCH_SCALE = 100.0
# Grilla de pisos para la sensibilidad descriptiva de los modelos en niveles (11.5).
FLOOR_GRID = (1e-3, 1e-2, 5e-2)

_PRICE = ["vol_t", "abs_ret_t", "ret_t", "vol_lag5", "abs_ret_lag1"]
_HAR = ["rv_d", "rv_w", "rv_m"]
_FB = {
    "energia": ["finbert_title_mean", "finbert_body_mean", "finbert_body_std",
                "body_pos_minus_neg_ratio", "abs_body"],
    "tech": ["finbert_title_mean"],
    "biotech": ["finbert_title_mean"],
    "financials": [],
}

# log: HAR en logaritmo y target en logaritmo con Duan. extra "fb" = bloque FinBERT.
_SPEC = {
    "har":           dict(log=False, extra=(),              mi=False),
    "har_vol":       dict(log=False, extra=("n_articles",), mi=False),
    "har_fb":        dict(log=False, extra="fb",            mi=False),
    "har_fb_mi":     dict(log=False, extra="fb",            mi=True),
    "har_log":       dict(log=True,  extra=(),              mi=False),
    "har_log_vol":   dict(log=True,  extra=("n_articles",), mi=False),
    "har_log_fb":    dict(log=True,  extra="fb",            mi=False),
    "har_log_fb_mi": dict(log=True,  extra="fb",            mi=True),
}

LEVEL_MODELS = ("har", "har_vol", "har_fb", "har_fb_mi")
LOG_MODELS = ("har_log", "har_log_vol", "har_log_fb", "har_log_fb_mi")
MODELS = ("rw", "ma5") + LEVEL_MODELS + LOG_MODELS + ("garch", "m3", "combo")

# Modelos que necesitan el bloque FinBERT: se saltean en universos que no lo tienen.
NEEDS_FB = ("har_fb", "har_fb_mi", "har_log_fb", "har_log_fb_mi")

# Comparaciones, segun PREREGISTRO.md 11.1, 11.5 y 11.6.
PRIMARY = ("har_log", "har_log_fb")        # primaria, QLIKE, T1 y T2
SENS_MI = ("har_log", "har_log_fb_mi")     # sensibilidad, no primaria
LEVELS_PAIR = ("har", "har_fb")            # descriptiva: MSE, Clark-West, piso


def feature_sets(universe: str) -> dict[str, list[str]]:
    fb = _FB[universe]
    return {
        "har": list(_HAR),
        "har_vol": _HAR + ["n_articles"],
        "har_fb": _HAR + fb,
        "m3": _PRICE + ["n_articles", "eodhd_mean"] + fb,
    }


def has_finbert(universe: str) -> bool:
    return bool(_FB[universe])


def _extra_cols(universe: str, spec: dict) -> list[str]:
    return list(_FB[universe]) if spec["extra"] == "fb" else list(spec["extra"])


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _impute(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str]):
    """Matrices de diseno con media del train; columnas constantes quedan en 0."""
    mu = tr[cols].mean().fillna(0.0)
    return tr[cols].fillna(mu).to_numpy(float), te[cols].fillna(mu).to_numpy(float)


def _mi_cols(tr: pd.DataFrame, cols: list[str]) -> list[str]:
    """Columnas con faltantes Y variacion en el train: un indicador constante es colineal."""
    out = []
    for c in cols:
        n_na = int(tr[c].isna().sum())
        if 0 < n_na < len(tr):
            out.append(c)
    return out


def _design(tr, te, log_cols, level_cols, mi_cols, eps):
    """Bloques en orden log -> niveles -> indicadores, con los nombres alineados."""
    btr, bte, names = [], [], []
    if log_cols:
        A, B = _impute(tr, te, log_cols)
        btr.append(np.log(np.maximum(A, eps)))
        bte.append(np.log(np.maximum(B, eps)))
        names += [f"log_{c}" for c in log_cols]
    if level_cols:
        A, B = _impute(tr, te, level_cols)
        btr.append(A)
        bte.append(B)
        names += list(level_cols)
    if mi_cols:
        btr.append(tr[mi_cols].isna().to_numpy(float))
        bte.append(te[mi_cols].isna().to_numpy(float))
        names += [f"na_{c}" for c in mi_cols]
    return np.column_stack(btr), np.column_stack(bte), names


def _ols(X: np.ndarray, y: np.ndarray):
    """OLS con intercepto. Devuelve (coeficientes, funcion de prediccion)."""
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta, lambda Z: np.column_stack([np.ones(len(Z)), Z]) @ beta


def _pos(x: np.ndarray, floor: float) -> np.ndarray:
    """Piso sobre el pronostico. Red de seguridad numerica, no sustituye a 11.4."""
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, floor)
    return np.maximum(x, floor)


# --------------------------------------------------------------------------- #
# GARCH(1,1): estimacion por fold/activo, filtrado hacia adelante
# --------------------------------------------------------------------------- #
def _garch_params(returns: np.ndarray):
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1,
                         dist="normal", rescale=False).fit(disp="off", show_warning=False)
    p = res.params
    return dict(mu=float(p["mu"]), omega=float(p["omega"]),
                alpha=float(p["alpha[1]"]), beta=float(p["beta[1]"]))


def _garch_filter(r_full: np.ndarray, par: dict) -> np.ndarray:
    """h[t] = varianza condicional pronosticada para t, usando retornos hasta t-1."""
    mu, w, a, b = par["mu"], par["omega"], par["alpha"], par["beta"]
    n = len(r_full)
    h = np.empty(n + 1)
    denom = 1.0 - a - b
    h[0] = w / denom if denom > 1e-8 else np.nanvar(r_full)
    for t in range(n):
        e = r_full[t] - mu
        h[t + 1] = w + a * e * e + b * h[t]
    return h


def _garch_multistep(h_next: float, par: dict, steps: int) -> float:
    """Suma de las varianzas pronosticadas a 1..steps pasos."""
    a, b, w = par["alpha"], par["beta"], par["omega"]
    pers = a + b
    unc = w / (1 - pers) if (1 - pers) > 1e-8 else h_next
    tot, hk = 0.0, h_next
    for _ in range(steps):
        tot += hk
        hk = unc + pers * (hk - unc)
    return tot


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def fit_predict(name: str, tr: pd.DataFrame, te: pd.DataFrame, target: str, universe: str,
                cache: dict | None = None,
                full: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Devuelve (pronostico con piso, pronostico CRUDO, info del ajuste)."""
    tr_mean = float(tr[target].mean())
    floor = FLOOR_FRAC * tr_mean
    info: dict = {}

    if name in ("rw", "ma5"):
        pred = te[f"{name}_{target}"].to_numpy(float)

    elif name in _SPEC:
        sp = _SPEC[name]
        extra = _extra_cols(universe, sp)
        mi = _mi_cols(tr, extra) if sp["mi"] else []
        eps = FLOOR_FRAC * tr_mean
        if sp["log"]:
            Xtr, Xte, names = _design(tr, te, _HAR, extra, mi, eps)
            y = tr[target].to_numpy(float)
            ok = y > 0                                  # log no admite target 0
            beta, f = _ols(Xtr[ok], np.log(y[ok]))
            resid = np.log(y[ok]) - f(Xtr[ok])
            smear = float(np.mean(np.exp(resid)))       # Duan
            pred = np.exp(f(Xte)) * smear
            info["duan_smearing"] = round(smear, 6)
            info["n_target_cero_excluidas"] = int((~ok).sum())
        else:
            Xtr, Xte, names = _design(tr, te, [], _HAR + extra, mi, eps)
            beta, f = _ols(Xtr, tr[target].to_numpy(float))
            pred = f(Xte)
        info["coefs"] = dict(zip(["const"] + names, beta.round(8)))
        info["n_mi"] = len(mi)

    elif name == "garch":
        src = full if full is not None else pd.concat([tr, te])
        pred = np.full(len(te), np.nan)
        for a in te["asset"].unique():
            key = (universe, a, tr["date"].max())
            if cache is not None and key in cache:
                par, hmap = cache[key]
            else:
                rt = tr.loc[tr["asset"] == a, "log_return"].to_numpy(float) * GARCH_SCALE
                if len(rt) < 100:
                    continue
                par = _garch_params(rt)
                ser = src[src["asset"] == a].sort_values("date")
                h = _garch_filter(ser["log_return"].to_numpy(float) * GARCH_SCALE, par)
                hmap = pd.Series(h[:len(ser)], index=ser["date"].to_numpy())
                if cache is not None:
                    cache[key] = (par, hmap)
            m = (te["asset"] == a).to_numpy()
            hn = hmap.reindex(te.loc[m, "date"].to_numpy()).to_numpy(float)
            if target == "T2":
                v = np.array([_garch_multistep(x, par, 5) for x in hn])
            elif target == "T0":
                # T0 ya esta conocido en 4/5 al cierre de t: se combinan las desviaciones
                # cuadradas conocidas con el pronostico de un paso.
                known = te.loc[m, ["rv_w", "rv_d"]].to_numpy(float)
                v = (4.0 * known[:, 0] * (GARCH_SCALE ** 2) + hn) / 5.0
            else:
                v = hn
            pred[m] = v / (GARCH_SCALE ** 2)
        info["garch"] = True

    elif name == "m3":
        cols = feature_sets(universe)["m3"]
        mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=400,
                                            l2_regularization=1.0, random_state=0)
        mdl.fit(tr[cols], tr[target])
        pred = mdl.predict(te[cols])

    else:
        raise ValueError(f"modelo desconocido: {name}")

    raw = np.asarray(pred, float)
    fin = np.isfinite(raw)
    info["n_no_pos"] = int((fin & (raw <= 0)).sum())       # regla de elegibilidad 11.4
    info["n_no_fin"] = int((~fin).sum())
    info["n_pisados"] = int((~fin).sum() + (fin & (raw < floor)).sum())
    info["floor"] = floor
    info["tr_mean"] = tr_mean
    return _pos(raw, floor), raw, info

"""Pérdidas y tests para la Fase 1 de robustez.

Convención de signo, usada en todo el módulo:

    d_t = QLIKE(har) - QLIKE(har_fb)      positivo => har_fb pierde MENOS => FinBERT mejora

Tests:
  - Diebold-Mariano con Newey-West, una cola (H1: E[d] > 0). PRIMARIO.
    Bajo anidamiento DM es conservador: sesgado a no rechazar. Queda declarado.
  - Clark-West sobre MSE, su pérdida nativa. CONTROL descriptivo.
  - TOST: el negativo se confirma si el extremo superior del IC al 90% de E[d] queda por
    debajo del umbral pre-registrado de 0,0044.

El diferencial se promedia **por fecha entre activos** antes de aplicar Newey-West. Si se
aplicara al panel apilado, la correlación transversal entre activos del mismo día se contaría
como información independiente y los errores estándar saldrían demasiado chicos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

# Umbral pre-registrado: pérdida esperada de un pronóstico con 10% de error proporcional
# en la varianza. Ver docs/robustness/PREREGISTRO.md §6.
QLIKE_MDI = 1 / 1.1 + np.log(1.1) - 1          # 0.0044010889
CONF_TOST = 0.90                               # IC al 90% para la regla de equivalencia
ALPHA = 0.05                                   # una cola
POWER = 0.80


# --------------------------------------------------------------------------- #
# Pérdidas (por observación)
# --------------------------------------------------------------------------- #
def qlike(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE = ln(h) + s/h. Admite s = 0; h debe venir con piso aplicado."""
    return np.log(h) + s / h


def mse(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    return (s - h) ** 2


# --------------------------------------------------------------------------- #
# Newey-West
# --------------------------------------------------------------------------- #
def nw_lags(n: int, overlap: int) -> int:
    """Rezagos: al menos 4, al menos el solapamiento + 1, y la regla automática usual."""
    auto = int(np.floor(4 * (n / 100) ** (2 / 9))) if n > 0 else 4
    return int(max(4, overlap + 1, auto))


def nw_se_mean(x: np.ndarray, lags: int) -> float:
    """Error estándar Newey-West (kernel de Bartlett) de la media de x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    lrv = float(e @ e) / n
    for j in range(1, min(lags, n - 1) + 1):
        g = float(e[j:] @ e[:-j]) / n
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * g
    if lrv <= 0:                       # puede pasar con muestras chicas
        lrv = float(e @ e) / n
    return float(np.sqrt(lrv / n))


def collapse_by_date(dates: pd.Series, values: np.ndarray) -> np.ndarray:
    """Promedia entre activos dentro de cada fecha y devuelve la serie ordenada por fecha."""
    s = pd.Series(np.asarray(values, float), index=pd.Index(dates, name="date"))
    return s.groupby(level="date").mean().sort_index().to_numpy()


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def dm_one_sided(d_by_date: np.ndarray, overlap: int) -> dict:
    """H0: E[d] <= 0  vs  H1: E[d] > 0  (FinBERT mejora). Devuelve también el IC y el MDE."""
    d = np.asarray(d_by_date, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return dict(n=n, mean=np.nan, se=np.nan, t=np.nan, p=np.nan,
                    ci_lo=np.nan, ci_hi=np.nan, mde=np.nan, lags=np.nan)
    lags = nw_lags(n, overlap)
    m = float(d.mean())
    se = nw_se_mean(d, lags)
    t = m / se if se and np.isfinite(se) and se > 0 else np.nan
    p = float(1 - sps.norm.cdf(t)) if np.isfinite(t) else np.nan
    z = sps.norm.ppf(0.5 + CONF_TOST / 2)                 # 1.645 para 90%
    mde = (sps.norm.ppf(1 - ALPHA) + sps.norm.ppf(POWER)) * se
    return dict(n=n, mean=m, se=se, t=t, p=p,
                ci_lo=m - z * se, ci_hi=m + z * se, mde=float(mde), lags=lags)


def tost_negative_confirmed(res: dict, bound: float = QLIKE_MDI) -> bool:
    """Negativo confirmado: el IC al 90% excluye mejoras >= `bound`."""
    hi = res.get("ci_hi", np.nan)
    return bool(np.isfinite(hi) and hi < bound)


def eligible_for_qlike(n_no_pos: int, n_no_fin: int) -> bool:
    """PREREGISTRO.md 11.4 - regla general, no especifica de ningun modelo.

    Un modelo que produce al menos un pronostico de varianza <= 0 (o no finito) no es
    elegible para una decision basada en QLIKE: el piso que lo reemplaza es un parametro
    libre que no esta en el modelo. Se evalua sobre el pronostico CRUDO. Descalifica, no
    promueve: ser elegible no convierte a un modelo en primario.
    """
    return int(n_no_pos) == 0 and int(n_no_fin) == 0


def clark_west(y: np.ndarray, f_small: np.ndarray, f_big: np.ndarray,
               dates: pd.Series, overlap: int) -> dict:
    """Clark-West sobre MSE para modelos anidados. H1: el modelo grande mejora. Descriptivo."""
    y, f1, f2 = (np.asarray(v, float) for v in (y, f_small, f_big))
    adj = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    a = collapse_by_date(dates, adj)
    a = a[np.isfinite(a)]
    n = len(a)
    if n < 10:
        return dict(n=n, mean=np.nan, t=np.nan, p=np.nan)
    lags = nw_lags(n, overlap)
    m = float(a.mean())
    se = nw_se_mean(a, lags)
    t = m / se if se and se > 0 else np.nan
    return dict(n=n, mean=m, t=t,
                p=float(1 - sps.norm.cdf(t)) if np.isfinite(t) else np.nan)


def decide(res_by_universe: dict, bound: float = QLIKE_MDI, n_needed: int = 2) -> str:
    """Regla de tres vías del pre-registro, aplicada a un target y una versión.

    `res_by_universe`: universo -> dict devuelto por `dm_one_sided`, opcionalmente con la
    clave `elegible` (PREREGISTRO.md 11.4). Un universo no elegible no aporta a ninguno de
    los dos veredictos.
    """
    usable = {u: r for u, r in res_by_universe.items() if r.get("elegible", True)}
    wins = sum(1 for r in usable.values()
               if np.isfinite(r.get("p", np.nan)) and r["p"] < ALPHA)
    confirmed = sum(1 for r in usable.values() if tost_negative_confirmed(r, bound))
    if wins >= n_needed:
        return "gana FinBERT"
    if confirmed >= n_needed:
        return "negativo confirmado"
    return "inconcluso"

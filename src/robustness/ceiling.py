"""Techo del R2 alcanzable en T1, por activo.

El target de T1 es `s = r^2(t+1)`. Escribiendo `r(t+1) = sigma(t+1) * z(t+1)` con `z` la
innovacion estandarizada (E[z^2] = 1, E[z^4] = kappa), resulta `s = h * z^2` con `h = sigma^2`.
El mejor pronostico posible es `h`, y aun asi queda el error `h*(z^2 - 1)`, que es irreducible:
nadie pronostica `z^2`.

Con `v = Var(h)/E[h]^2`:

    Var(s)        = E[h]^2 * (kappa*v + kappa - 1)
    E[(s - h)^2]  = E[h]^2 * (1 + v) * (kappa - 1)
    R2_max        = v / (kappa*v + kappa - 1)

Cuando `v -> infinito`, `R2_max -> 1/kappa`: hay un techo que no depende de cuan predecible sea
la volatilidad, solo de la curtosis de las innovaciones.

DOS PRECAUCIONES, las dos materiales:

1. `kappa` es la curtosis de las innovaciones ESTANDARIZADAS, no la de los retornos crudos. La
   curtosis del retorno crudo mezcla la variacion de `sigma^2` con la de `z` y sale mucho mas
   alta, lo que subestimaria el techo. Aca `z_t = (r_t - mu) / sqrt(h_t)` con `h_t` la varianza
   condicional filtrada de un GARCH(1,1), y `kappa = mean(z^4) / mean(z^2)^2`, que es invariante
   a escala y no depende de que el ajuste devuelva varianza exactamente unitaria.

2. `h` observable no existe: se usa la varianza condicional del GARCH como aproximacion. Si el
   GARCH captura menos variacion de `sigma^2` que la real, `v` sale chico y el techo tambien.
   El techo que se reporta es entonces el techo ALCANZABLE POR ESTA FAMILIA de modelos, no un
   limite fisico. Queda declarado.

Disciplina temporal: los parametros del GARCH se estiman con datos ANTERIORES al primer corte
(2023-07-01) y `kappa` y `v` se miden sobre el periodo de evaluacion, las mismas fechas sobre
las que se calcula el R2 empirico que se compara contra el techo.

Correr:  python -m src.robustness.ceiling
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.robustness import models as M
from src.robustness import panel as P

TEST_START = pd.Timestamp("2023-07-01", tz="UTC")
OUT = Path(__file__).resolve().parents[2] / "docs" / "robustness" / "data"


def r2_max(kappa: float, v: float) -> float:
    """R2 maximo alcanzable en T1 con el pronostico perfecto de la varianza condicional."""
    den = kappa * v + kappa - 1.0
    return float(v / den) if den > 0 else np.nan


def per_asset(universe: str) -> pd.DataFrame:
    d = P.build(universe)
    px = d[d["log_return"].notna()]
    pred = pd.read_parquet(OUT / "phase1_predictions.parquet",
                           columns=["universe", "target", "version", "model",
                                    "date", "asset", "s", "h"])
    pred = pred[(pred["universe"] == universe) & (pred["target"] == "T1")
                & (pred["version"] == "con_rancios") & (pred["model"] == "har_log")]

    rows = []
    for a, g in px.groupby("asset", observed=True):
        g = g.sort_values("date")
        tr = g[g["date"] < TEST_START]
        if len(tr) < 100:
            continue
        par = M._garch_params(tr["log_return"].to_numpy(float) * M.GARCH_SCALE)
        h = M._garch_filter(g["log_return"].to_numpy(float) * M.GARCH_SCALE, par)[:len(g)]
        r = g["log_return"].to_numpy(float) * M.GARCH_SCALE
        z = (r - par["mu"]) / np.sqrt(h)

        m = (g["date"] >= TEST_START).to_numpy()
        zt, ht = z[m], h[m]
        ok = np.isfinite(zt) & np.isfinite(ht) & (ht > 0)
        zt, ht = zt[ok], ht[ok]
        if len(zt) < 100:
            continue
        kappa = float(np.mean(zt ** 4) / np.mean(zt ** 2) ** 2)
        v = float(np.var(ht) / np.mean(ht) ** 2)

        # R2 empirico de har_log sobre las MISMAS fechas de evaluacion
        pa = pred[pred["asset"] == a]
        r2_emp = np.nan
        if len(pa) > 50:
            s, hh = pa["s"].to_numpy(float), pa["h"].to_numpy(float)
            r2_emp = float(1.0 - np.mean((s - hh) ** 2) / np.var(s))

        rows.append(dict(universe=universe, asset=a, n=len(zt), kappa=kappa, v=v,
                         r2_max=r2_max(kappa, v), r2_max_asintotico=1.0 / kappa,
                         r2_har_log=r2_emp,
                         pct_del_techo=100.0 * r2_emp / r2_max(kappa, v)
                         if np.isfinite(r2_emp) else np.nan,
                         kappa_retornos_crudos=float(
                             np.mean(((r[m][ok] - r[m][ok].mean()) / r[m][ok].std()) ** 4)),
                         garch_alpha=par["alpha"], garch_beta=par["beta"]))
    return pd.DataFrame(rows)


def main() -> None:
    out = pd.concat([per_asset(u) for u in P.UNIVERSES], ignore_index=True)
    out.to_csv(OUT / "phase1_r2_ceiling.csv", index=False)
    cols = ["universe", "asset", "n", "kappa", "kappa_retornos_crudos", "v",
            "r2_max", "r2_max_asintotico", "r2_har_log", "pct_del_techo"]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print()
    print("mediana por universo:")
    print(out.groupby("universe")[["kappa", "kappa_retornos_crudos", "v", "r2_max",
                                   "r2_har_log", "pct_del_techo"]].median()
          .to_string(float_format=lambda x: f"{x:,.4f}"))
    print(f"\nescrito en {OUT / 'phase1_r2_ceiling.csv'}")


if __name__ == "__main__":
    main()

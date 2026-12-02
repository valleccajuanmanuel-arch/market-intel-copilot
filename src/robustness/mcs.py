"""Fase 2: Model Confidence Set (Hansen, Lunde y Nason 2011) sobre QLIKE. DESCRIPTIVO.

No agrega modelos ni targets. Toma las predicciones ya generadas por la Fase 1 y, para cada
(universo, target, version), pregunta cual es el conjunto de modelos que no se puede distinguir
del mejor con la confianza elegida.

QUE ES Y QUE NO ES. El MCS no elige un ganador: devuelve un CONJUNTO. Si el conjunto es grande,
los datos no alcanzan para separar los modelos; si es chico, si. Eso lo hace la herramienta
adecuada para la pregunta "FinBERT queda dentro del conjunto de los indistinguibles del mejor?",
que es distinta de la pregunta primaria de la Fase 1 ("mejora a su propio baseline anidado?").
Es descriptivo y **no entra en ninguna regla de decision**: la decision de la Fase 1 ya esta
tomada y registrada.

ELEGIBILIDAD. Solo entran los modelos elegibles para QLIKE en esa celda (PREREGISTRO.md 11.4:
cero pronosticos de varianza no positivos sobre el pronostico crudo). Incluir un modelo cuya
QLIKE depende de un piso arbitrario contaminaria todo el conjunto, porque el MCS compara a todos
contra todos.

IMPLEMENTACION (regla de eliminacion T_max, la de HLN):

    d_i   = Lbar_i - promedio_{j en M} Lbar_j        (exceso de perdida del modelo i)
    t_i   = d_i / sqrt( var_bootstrap(d_i) )
    T_max = max_i t_i

El p-valor sale de la distribucion bootstrap de T_max centrada. Si p >= alpha el conjunto queda;
si no, se elimina el peor (argmax t_i) y se repite. El p-valor MCS de cada modelo eliminado es el
maximo acumulado hasta su eliminacion, que es lo que lo hace monotono.

DOS DETALLES QUE AFECTAN LA VALIDEZ Y QUEDAN DECLARADOS:

* Las perdidas se promedian **por fecha entre activos** antes del bootstrap, igual que en el
  Diebold-Mariano de la Fase 1. Sin eso, la correlacion transversal entre activos del mismo dia
  se contaria como informacion independiente.
* El remuestreo es un **bootstrap de bloques moviles** sobre fechas, con bloques de 10 dias, para
  no romper la dependencia serial. En T2 el target solapa 4 dias, asi que un bootstrap i.i.d.
  sobre fechas subestimaria la varianza. Los indices se sortean UNA vez por celda y se reusan en
  todas las rondas de eliminacion, como es estandar.

Correr:  python -m src.robustness.mcs
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ALPHA = 0.10               # MCS al 90%, consistente con los IC al 90% de la Fase 1
B = 1000                   # replicaciones bootstrap
BLOCK = 10                 # largo de bloque: > solapamiento maximo (4) + 1
SEED = 0

OUT = Path(__file__).resolve().parents[2] / "docs" / "robustness" / "data"


def _block_indices(n: int, b: int, block: int, rng) -> np.ndarray:
    """Indices de bootstrap de bloques moviles: (b, n)."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(b, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(b, -1)[:, :n]


def mcs(loss: pd.DataFrame, alpha: float = ALPHA, n_boot: int = B,
        block: int = BLOCK, seed: int = SEED) -> pd.DataFrame:
    """MCS sobre un DataFrame fechas x modelos de perdidas. Devuelve una fila por modelo."""
    names = list(loss.columns)
    L = loss.to_numpy(float)
    n, m = L.shape
    rng = np.random.default_rng(seed)

    # Medias bootstrap por modelo, calculadas una sola vez: (n_boot, m)
    idx = _block_indices(n, n_boot, block, rng)
    Lstar = np.stack([L[i].mean(axis=0) for i in idx])
    Lbar = L.mean(axis=0)

    alive = list(range(m))
    res = {k: dict(model=names[k], qlike=float(Lbar[k])) for k in range(m)}
    p_run = 0.0
    orden = 0

    while len(alive) > 1:
        a = np.array(alive)
        d = Lbar[a] - Lbar[a].mean()
        ds = Lstar[:, a] - Lstar[:, a].mean(axis=1, keepdims=True)   # (n_boot, |a|)
        zeta = ds - d
        var = np.mean(zeta ** 2, axis=0)
        var = np.where(var > 0, var, np.nan)
        t = d / np.sqrt(var)
        t_star = np.nanmax(zeta / np.sqrt(var), axis=1)
        T_max = float(np.nanmax(t))
        p = float(np.mean(t_star > T_max))
        p_run = max(p_run, p)

        if p >= alpha:
            break
        worst = int(a[int(np.nanargmax(t))])
        orden += 1
        res[worst].update(p_mcs=p_run, en_mcs=False, orden_eliminacion=orden,
                          t_stat=float(t[int(np.nanargmax(t))]))
        alive.remove(worst)

    for k in alive:
        res[k].update(p_mcs=max(p_run, 1.0) if len(alive) == 1 else p_run, en_mcs=True,
                      orden_eliminacion=np.nan, t_stat=np.nan)
    out = pd.DataFrame([res[k] for k in range(m)])
    out["p_mcs"] = out["p_mcs"].clip(upper=1.0)
    # Un modelo esta en el MCS al (1-a)% si y solo si su p-valor MCS es >= a. La secuencia de
    # eliminacion con alpha=0.10 coincide con la de alpha=0.05 hasta el corte mas temprano, asi
    # que el conjunto al 95% se lee del mismo p-valor sin volver a correr nada.
    out["en_mcs_95"] = out["p_mcs"] >= 0.05
    return out.sort_values("qlike").reset_index(drop=True)


def main() -> None:
    pred = pd.read_parquet(OUT / "phase1_predictions.parquet",
                           columns=["universe", "target", "version", "model",
                                    "date", "asset", "qlike"])
    los = pd.read_csv(OUT / "phase1_losses.csv")
    elig = {(r.universe, r.target, r.version, r.model): bool(r.elegible_qlike)
            for r in los.itertuples()}

    rows = []
    for (u, t, v), g in pred.groupby(["universe", "target", "version"], observed=True):
        keep = [mm for mm in g["model"].unique() if elig.get((u, t, v, mm), False)]
        if len(keep) < 2:
            continue
        # perdida promediada por fecha entre activos, una columna por modelo
        w = (g[g["model"].isin(keep)]
             .groupby(["date", "model"], observed=True)["qlike"].mean()
             .unstack("model").sort_index().dropna(how="any"))
        if len(w) < 50:
            continue
        r = mcs(w)
        r.insert(0, "version", v)
        r.insert(0, "target", t)
        r.insert(0, "universe", u)
        r["n_fechas"] = len(w)
        r["n_candidatos"] = len(keep)
        rows.append(r)

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "phase2_mcs.csv", index=False)

    print(f"MCS al {100*(1-ALPHA):.0f}%, bootstrap de bloques moviles "
          f"(B={B}, bloque={BLOCK} dias)\n")
    for (u, t, v), g in out.groupby(["universe", "target", "version"], observed=True):
        inside = g[g["en_mcs"]].sort_values("qlike")
        print(f"[{u} / {t} / {v}]  candidatos elegibles={g['n_candidatos'].iloc[0]}  "
              f"fechas={g['n_fechas'].iloc[0]}  |MCS|={len(inside)}")
        print("   dentro: " + ", ".join(f"{r.model} ({r.qlike:.4f})"
                                        for r in inside.itertuples()))
        fuera = g[~g["en_mcs"]].sort_values("orden_eliminacion")
        if len(fuera):
            print("   fuera:  " + ", ".join(f"{r.model} p={r.p_mcs:.3f}"
                                            for r in fuera.itertuples()))
        print()
    # --- resumen de la unica pregunta que le hacemos al MCS ---
    print("=" * 78)
    print("RESUMEN: el par primario dentro del MCS, por celda (T1 y T2)")
    print("=" * 78)
    q = out[out["target"].isin(["T1", "T2"]) & out["model"].isin(["har_log", "har_log_fb"])]
    piv = q.pivot_table(index=["universe", "target", "version"], columns="model",
                        values=["en_mcs", "p_mcs"], aggfunc="first")
    print(piv.to_string())
    print()
    print("Veces que GARCH queda en el MCS al 90%: "
          f"{int(out[(out['model'] == 'garch') & out['en_mcs']].shape[0])} de "
          f"{int(out[out['model'] == 'garch'].shape[0])} celdas")
    print(f"\nescrito en {OUT / 'phase2_mcs.csv'}")


if __name__ == "__main__":
    main()

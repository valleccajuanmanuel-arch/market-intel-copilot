"""Fase 1: corre la grilla target x universo x modelo x version y evalua la regla pre-registrada.

Especificacion vigente: PREREGISTRO.md secciones 1-10 mas la **Enmienda 1** (seccion 11).

* Comparacion **primaria**: `har_log_fb` contra `har_log`, en QLIKE, sobre T1 y T2 (11.1).
  Va en logs porque QLIKE = ln(h) + s/h no esta definida con h <= 0 y un OLS en niveles no
  restringe el signo del pronostico.
* **Elegibilidad** (11.4): se cuenta, sobre el pronostico crudo, cuantos salieron no positivos
  o no finitos, para todos los modelos por igual. Un par con algun no positivo no puede
  decidir con QLIKE.
* **Niveles** (11.5): descriptivos, con MSE, Clark-West y sensibilidad de QLIKE al piso.
* **Sensibilidad no primaria** (11.6): `har_log_fb_mi` contra `har_log`, con indicador de dato
  faltante ademas de la imputacion por la media del train.

Versiones: `con_rancios` (todas las filas) y `sin_rancios` (se excluyen las filas cuyo target
toca un print repetido). Por el pre-registro 8, "gana FinBERT" y "negativo confirmado" solo
cuentan si COINCIDEN en ambas.

El GARCH se estima sobre la serie de retornos del train SIN filtrar por rancios, porque el
filtrado recursivo necesita una serie contigua; la exclusion se aplica a la muestra de
evaluacion y al train de los modelos de regresion. Queda declarado.

Correr:  python -m src.robustness.run_phase1
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.robustness import models as M
from src.robustness import panel as P
from src.robustness import stats as S

CUTS = [pd.Timestamp(c, tz="UTC") for c in (
    "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01")]
HORIZON = pd.DateOffset(months=6)
VERSIONS = ("con_rancios", "sin_rancios")
# Solapamiento entre targets de t consecutivos -> rezagos minimos de Newey-West.
TARGET_OVERLAP = {"T0": 4, "T1": 0, "T2": 4}
DECISION_UNIVERSES = ("energia", "tech", "biotech")

OUT = Path(__file__).resolve().parents[2] / "docs" / "robustness" / "data"


def _purge(tr: pd.DataFrame, days: int) -> pd.DataFrame:
    """Saca las ultimas `days` observaciones de cada activo: su target entra al test."""
    if days <= 0:
        return tr
    keep = tr.sort_values("date").groupby("asset", observed=True).apply(
        lambda g: g.iloc[:-days] if len(g) > days else g.iloc[0:0], include_groups=False)
    return keep.reset_index(level=0).reset_index(drop=True)


def run_cell(d: pd.DataFrame, universe: str, target: str, version: str,
             cache: dict) -> tuple[pd.DataFrame, list, list]:
    """Corre los 6 folds de (universo, target, version). Predicciones, info de ajuste, conteos."""
    rows, fits, counts = [], [], []
    excl = d[f"excl_{target}"].to_numpy(bool)
    usable = d[target].notna().to_numpy()
    n_target_ok = int(usable.sum())
    if version == "sin_rancios":
        usable &= ~excl
    base = d[usable].copy()
    full = d[d["log_return"].notna()]          # serie contigua para el filtrado del GARCH

    for i, cut in enumerate(CUTS, start=1):
        tr_all = base[base["date"] < cut]
        te = base[(base["date"] >= cut) & (base["date"] < cut + HORIZON)]
        if len(te) < 30 or len(tr_all) < 300:
            continue
        tr = _purge(tr_all, P.TARGET_PURGE[target])
        if len(tr) < 200:
            continue
        tr_g = d[(d["date"] < cut) & d["log_return"].notna()]
        counts.append(dict(universe=universe, target=target, version=version, fold=i,
                           n_train_pre_purga=len(tr_all), n_train=len(tr),
                           n_purgadas=len(tr_all) - len(tr),
                           n_test=len(te), n_test_fechas=te["date"].nunique(),
                           n_target_no_nan_total=n_target_ok,
                           n_excluidas_rancios_total=int((usable | excl).sum() - usable.sum())
                           if version == "sin_rancios" else 0))

        fold_pred: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
        for name in M.MODELS:
            if name in M.NEEDS_FB and not M.has_finbert(universe):
                continue
            try:
                if name == "combo":
                    if "har" not in fold_pred or "m3" not in fold_pred:
                        continue
                    raw = 0.5 * (fold_pred["har"][1] + fold_pred["m3"][1])
                    tm = fold_pred["har"][2]["tr_mean"]
                    floor = M.FLOOR_FRAC * tm
                    fin = np.isfinite(raw)
                    pred = M._pos(raw, floor)
                    info = dict(tr_mean=tm, floor=floor,
                                n_no_pos=int((fin & (raw <= 0)).sum()),
                                n_no_fin=int((~fin).sum()),
                                n_pisados=int((~fin).sum() + (fin & (raw < floor)).sum()))
                else:
                    src_tr = tr_g if name == "garch" else tr
                    pred, raw, info = M.fit_predict(name, src_tr, te, target, universe,
                                                    cache, full)
            except Exception as exc:                      # no silenciar: se reporta
                fits.append(dict(universe=universe, target=target, version=version,
                                 fold=i, model=name, error=f"{type(exc).__name__}: {exc}"))
                continue

            fold_pred[name] = (pred, raw, info)
            s = te[target].to_numpy(float)
            rows.append(pd.DataFrame(dict(
                universe=universe, target=target, version=version, fold=i, model=name,
                date=te["date"].to_numpy(), asset=te["asset"].to_numpy(),
                s=s, h=pred, h_raw=raw, tr_mean=info["tr_mean"],
                qlike=S.qlike(s, pred), se=S.mse(s, pred))))
            rec = dict(universe=universe, target=target, version=version, fold=i, model=name,
                       n_no_pos=info.get("n_no_pos"), n_no_fin=info.get("n_no_fin"),
                       n_pisados=info.get("n_pisados"), floor=info.get("floor"),
                       duan_smearing=info.get("duan_smearing"), n_mi=info.get("n_mi"),
                       n_target_cero_excluidas=info.get("n_target_cero_excluidas"))
            if "coefs" in info:
                rec.update({f"b_{k}": v for k, v in info["coefs"].items()})
            fits.append(rec)

    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), fits, counts


# --------------------------------------------------------------------------- #
# Comparaciones
# --------------------------------------------------------------------------- #
def _pair(g: pd.DataFrame, base: str, big: str):
    """Alinea el par de modelos sobre (fecha, activo). None si no hay suficiente solape."""
    a = g[g["model"] == base].set_index(["date", "asset"]).sort_index()
    b = g[g["model"] == big].set_index(["date", "asset"]).sort_index()
    idx = a.index.intersection(b.index)
    if len(idx) < 50:
        return None
    return a.loc[idx], b.loc[idx]


def _compare(g, base, big, overlap, loss="qlike"):
    pr = _pair(g, base, big)
    if pr is None:
        return None
    a, b = pr
    dates = a.index.get_level_values("date")
    dd = (a[loss] - b[loss]).to_numpy()          # + => el modelo grande pierde menos
    res = S.dm_one_sided(S.collapse_by_date(dates, dd), overlap)
    cw = S.clark_west(a["s"].to_numpy(), a["h"].to_numpy(), b["h"].to_numpy(), dates, overlap)
    return res, cw, len(a)


def _elig(losses: pd.DataFrame, u, t, v, models) -> bool:
    sub = losses[(losses["universe"] == u) & (losses["target"] == t)
                 & (losses["version"] == v) & (losses["model"].isin(models))]
    if sub.empty:
        return False
    return bool(sub["n_no_pos"].sum() == 0 and sub["n_no_fin"].sum() == 0)


def _comparison_table(pred, losses, pairs: dict[str, tuple[str, str]], loss="qlike"):
    out = []
    for (u, t, v), g in pred.groupby(["universe", "target", "version"], observed=True):
        for label, (base, big) in pairs.items():
            r = _compare(g, base, big, TARGET_OVERLAP[t], loss)
            if r is None:
                continue
            res, cw, n = r
            out.append(dict(
                comparacion=label, base=base, grande=big, loss=loss,
                universe=u, target=t, version=v, n_obs=n, n_fechas=res["n"], lags=res["lags"],
                d_loss=res["mean"], se=res["se"], t_stat=res["t"], p_dm=res["p"],
                ci_lo=res["ci_lo"], ci_hi=res["ci_hi"], mde=res["mde"],
                mde_vs_umbral=res["mde"] / S.QLIKE_MDI if np.isfinite(res["mde"]) else np.nan,
                tost_ok=S.tost_negative_confirmed(res),
                elegible_qlike=_elig(losses, u, t, v, [base, big]),
                p_cw_mse=cw["p"]))
    return pd.DataFrame(out)


def _floor_sensitivity(pred, base="har", big="har_fb"):
    """QLIKE del par en niveles sobre la grilla de pisos (11.5). Descriptivo."""
    out = []
    for (u, t, v), g in pred.groupby(["universe", "target", "version"], observed=True):
        pr = _pair(g, base, big)
        if pr is None:
            continue
        a, b = pr
        dates = a.index.get_level_values("date")
        for frac in M.FLOOR_GRID:
            row = dict(universe=u, target=t, version=v, floor_frac=frac)
            qs, pis = {}, {}
            for tag, df in (("base", a), ("grande", b)):
                fl = frac * df["tr_mean"].to_numpy(float)
                raw = df["h_raw"].to_numpy(float)
                h = np.where(np.isfinite(raw), raw, fl)
                pis[tag] = int((~np.isfinite(raw)).sum() + (np.isfinite(raw) & (raw < fl)).sum())
                qs[tag] = S.qlike(df["s"].to_numpy(float), np.maximum(h, fl))
            res = S.dm_one_sided(S.collapse_by_date(dates, qs["base"] - qs["grande"]),
                                 TARGET_OVERLAP[t])
            row.update(qlike_base=float(np.mean(qs["base"])),
                       qlike_grande=float(np.mean(qs["grande"])),
                       d_qlike=res["mean"], se=res["se"], mde=res["mde"],
                       mde_vs_umbral=res["mde"] / S.QLIKE_MDI,
                       n_pisados_base=pis["base"], n_pisados_grande=pis["grande"],
                       n_obs=len(a))
            out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_pred, all_fits, all_counts = [], [], []

    for u in P.UNIVERSES:
        print(f"[{u}] construyendo panel...", flush=True)
        d = P.build(u)
        cache: dict = {}
        for target in P.TARGETS:
            for version in VERSIONS:
                pr, fits, counts = run_cell(d, u, target, version, cache)
                all_fits.extend(fits)
                all_counts.extend(counts)
                if not pr.empty:
                    all_pred.append(pr)
                nf = pr["date"].nunique() if not pr.empty else 0
                print(f"   {target} {version:<12} obs={len(pr):>6} fechas={nf:>5}", flush=True)

    pred = pd.concat(all_pred, ignore_index=True)
    fits = pd.DataFrame(all_fits)
    counts = pd.DataFrame(all_counts)
    pred.to_parquet(OUT / "phase1_predictions.parquet", index=False)
    fits.to_csv(OUT / "phase1_fit_info.csv", index=False)

    # ---- conteos por celda, despues de purga y exclusiones (10) ----
    cell = (counts.groupby(["universe", "target", "version"], observed=True)
            .agg(folds=("fold", "nunique"), n_test=("n_test", "sum"),
                 n_test_fechas=("n_test_fechas", "sum"), n_train_final=("n_train", "sum"),
                 n_purgadas=("n_purgadas", "sum"),
                 n_target_no_nan=("n_target_no_nan_total", "max"),
                 n_excluidas_rancios=("n_excluidas_rancios_total", "max"))
            .reset_index())
    cell.to_csv(OUT / "phase1_counts.csv", index=False)

    # ---- tabla de perdidas por celda y modelo, con elegibilidad (11.4) ----
    agg = (pred.groupby(["universe", "target", "version", "model"], observed=True)
           .agg(n_obs=("s", "size"), n_fechas=("date", "nunique"),
                qlike=("qlike", "mean"), mse=("se", "mean"))
           .reset_index())
    cnt = (fits.groupby(["universe", "target", "version", "model"], observed=True)
           .agg(n_no_pos=("n_no_pos", "sum"), n_no_fin=("n_no_fin", "sum"),
                n_pisados=("n_pisados", "sum")).reset_index())
    losses = agg.merge(cnt, on=["universe", "target", "version", "model"], how="left")
    for c in ("n_no_pos", "n_no_fin", "n_pisados"):
        losses[c] = losses[c].fillna(0).astype(int)
    losses["elegible_qlike"] = [S.eligible_for_qlike(a, b)
                                for a, b in zip(losses["n_no_pos"], losses["n_no_fin"])]
    losses.to_csv(OUT / "phase1_losses.csv", index=False)

    # ---- comparaciones ----
    pairs = {"primaria": M.PRIMARY, "sensibilidad_mi": M.SENS_MI}
    comp = _comparison_table(pred, losses, pairs, loss="qlike")
    comp.to_csv(OUT / "phase1_comparisons.csv", index=False)

    lev = _comparison_table(pred, losses, {"niveles_descriptiva": M.LEVELS_PAIR}, loss="se")
    lev.to_csv(OUT / "phase1_levels_mse.csv", index=False)
    _floor_sensitivity(pred).to_csv(OUT / "phase1_floor_sensitivity.csv", index=False)

    # ---- decision: solo la primaria, exigiendo coincidencia entre versiones (8) ----
    prim = comp[comp["comparacion"] == "primaria"]
    dec = []
    for target in ("T1", "T2"):
        per_v = {}
        for version in VERSIONS:
            sub = prim[(prim["target"] == target) & (prim["version"] == version)
                       & (prim["universe"].isin(DECISION_UNIVERSES))]
            per_v[version] = S.decide({r.universe: dict(p=r.p_dm, ci_hi=r.ci_hi,
                                                        elegible=bool(r.elegible_qlike))
                                       for r in sub.itertuples()})
        final = (per_v["con_rancios"] if per_v["con_rancios"] == per_v["sin_rancios"]
                 else "inconcluso")
        dec.append(dict(target=target, con_rancios=per_v["con_rancios"],
                        sin_rancios=per_v["sin_rancios"], decision=final))
    pd.DataFrame(dec).to_csv(OUT / "phase1_decision.csv", index=False)

    # ---- coeficientes HAR promediados por celda ----
    bcols = [c for c in fits.columns if c.startswith("b_")]
    har = fits[fits["model"].isin(["har", "har_log", "har_fb", "har_log_fb"])]
    (har.groupby(["universe", "target", "version", "model"], observed=True)[bcols]
        .mean().dropna(axis=1, how="all").reset_index()
        .to_csv(OUT / "phase1_har_coefs.csv", index=False))

    print(f"\nescrito en {OUT}")


if __name__ == "__main__":
    main()

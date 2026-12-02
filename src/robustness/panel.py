"""Panel de robustez: grilla de targets en varianza + componentes HAR + flag de print rancio.

Parte de los paneles publicados y sólo AGREGA columnas. El lado de las features queda
idéntico al publicado, para que la comparación sea válida.

GRILLA DE TARGETS (todos en varianza, para poder usar QLIKE):

    T0  var de [t-3 .. t+1]      = vol_{t+1}^2   el publicado. Solapa 4 de 5 días con la
                                                 ventana de vol_t = [t-4 .. t]. Referencia.
    T1  r^2(t+1)                                 1 día, cero solapamiento. Aísla el efecto
                                                 del solapamiento.
    T2  suma de r^2 en [t+1 .. t+5]              5 días, cero solapamiento. Aísla el efecto
                                                 del horizonte.

T0 y T1 están en escala "por día"; T2 es una suma de 5 días. Los baselines de cada target
respetan su propia escala.

CUIDADO CON EL ALINEAMIENTO: los paneles publicados ya descartaron filas con target NaN
(663 en energía). Desplazar sobre ellos mueve por POSICIÓN, no por día. Por eso todo lo
temporal se deriva acá de la serie de precios completa y recién después se mergea al panel.
Para energía esa serie es `prices_daily.parquet` tal cual —calendario unión con NaN donde un
activo no operó—, que es exactamente sobre lo que `features.build` calcula `vol_t`.

PRINT RANCIO (`stale`): día en que el cierre repite EXACTAMENTE la observación previa del
mismo activo. En Henry Hub son el 5,14% de los retornos (83 de 1.615), contra 0,43% en WTI y
0,49% en Brent: es carry-forward de la serie spot de la EIA, no volatilidad cero real. Las
banderas `excl_T*` marcan las filas cuyo target toca un print rancio; qué hacer con ellas lo
decide el evaluador, no este módulo.
"""

from __future__ import annotations

import pandas as pd

from src import config

UNIVERSES = ("energia", "tech", "biotech", "financials")

HAR_COMPONENTS = ["rv_d", "rv_w", "rv_m"]
TARGETS = ("T0", "T1", "T2")
# Días que el target se mete en el futuro -> cuánto hay que purgar del train en cada fold.
TARGET_PURGE = {"T0": 1, "T1": 1, "T2": 5}
# Ventana del target, en días relativos a t. Define qué filas contamina un print rancio.
TARGET_WINDOW = {"T0": (-3, 1), "T1": (1, 1), "T2": (1, 5)}

DERIVED = (["r2"] + HAR_COMPONENTS + list(TARGETS)
           + [f"rw_{t}" for t in TARGETS] + [f"ma5_{t}" for t in TARGETS]
           + ["stale"] + [f"excl_{t}" for t in TARGETS])


def _price_frame(universe: str) -> pd.DataFrame:
    """Serie NATIVA de cada activo: sólo días con retorno observado, contigua y ordenada.

    Convención verificada: con esta serie, T0 reproduce `target**2` del panel publicado en
    las 4.335 filas de energía (cero diferencias > 1e-15), y además `rv_m` pasa de 2.420 a
    4.335 filas. Rodar sobre el calendario-unión —que trae NaN donde un activo no operó—
    mataba el componente mensual del HAR en el 44% del panel.
    """
    if universe == "energia":
        px = pd.read_parquet(config.PRICES_DAILY_PARQUET)[
            ["date", "asset", "close", "log_return"]].copy()
        obs = px.dropna(subset=["close"]).sort_values(["asset", "date"]).copy()
        obs["stale"] = obs.groupby("asset", observed=True)["close"].transform(
            lambda s: s.eq(s.shift(1))).astype("int8")
        px = px.merge(obs[["date", "asset", "stale"]], on=["date", "asset"], how="left")
    else:
        from src.sectors import panel as spanel
        px = spanel._load_prices(universe).copy()
        # Sin serie de cierre en el panel de equities, un retorno exactamente nulo
        # equivale al precio repetido.
        px["stale"] = px["log_return"].eq(0.0).astype("int8")

    px["stale"] = px["stale"].fillna(0).astype("int8")
    px = px.dropna(subset=["log_return"])          # -> serie nativa contigua
    return px.sort_values(["asset", "date"]).reset_index(drop=True)


def _derive(px: pd.DataFrame) -> pd.DataFrame:
    """Targets, componentes HAR, baselines y banderas, sobre la serie completa."""
    px = px.copy()
    px["r2"] = px["log_return"].pow(2)
    g = lambda col: px.groupby("asset", observed=True)[col]  # noqa: E731

    # --- componentes HAR: todos conocidos al cierre de t ---
    px["rv_d"] = px["r2"]
    px["rv_w"] = g("r2").transform(lambda s: s.rolling(5).mean())
    px["rv_m"] = g("r2").transform(lambda s: s.rolling(22).mean())

    # --- vol_t publicada (rolling std de 5) para reconstruir T0 exactamente ---
    px["_vol_t"] = g("log_return").transform(lambda s: s.rolling(5).std())

    # --- targets, en varianza ---
    px["T0"] = g("_vol_t").shift(-1).pow(2)                               # var [t-3 .. t+1]
    px["T1"] = g("r2").shift(-1)                                          # r^2(t+1)
    px["_rv5_sum"] = g("r2").transform(lambda s: s.rolling(5).sum())      # suma [t-4 .. t]
    px["T2"] = g("_rv5_sum").shift(-5)                                    # suma [t+1 .. t+5]

    # --- baselines ingenuos, cada uno en la escala de su target ---
    px["rw_T0"] = px["_vol_t"].pow(2)      # última var equivalente: [t-4 .. t]
    px["rw_T1"] = px["r2"]                 # última realización equivalente: r^2(t)
    px["rw_T2"] = px["_rv5_sum"]           # última suma equivalente: [t-4 .. t]
    px["ma5_T0"] = px["rv_w"]              # var de los últimos 5 días, escala por día
    px["ma5_T1"] = px["rv_w"]
    px["ma5_T2"] = px["rv_w"] * 5.0        # escalada al horizonte de 5 días
    # Para T2, rw_T2 y ma5_T2 son el MISMO estimador (suma de 5 = media de 5 x 5).
    # Se reporta así en vez de inventar una diferencia.

    # --- banderas de exclusión: el target toca un print rancio ---
    for tgt, (lo, hi) in TARGET_WINDOW.items():
        acc = None
        for off in range(lo, hi + 1):
            s = g("stale").shift(-off).fillna(0).astype("int8")      # stale en t+off
            acc = s if acc is None else (acc | s)
        px[f"excl_{tgt}"] = acc.astype(bool)

    px["stale"] = px["stale"].astype(bool)
    return px.drop(columns=["_vol_t", "_rv5_sum"])


def build(universe: str) -> pd.DataFrame:
    """Panel publicado + columnas de robustez. No modifica nada de lo publicado."""
    if universe == "energia":
        from src.model import features
        base = features.build()
        has_fb = True
    elif universe in ("tech", "biotech", "financials"):
        from src.sectors import panel as spanel
        base = spanel.build_panel(universe)
        has_fb = bool(base.attrs.get("has_finbert", False))
    else:
        raise ValueError(f"universo desconocido: {universe}")

    der = _derive(_price_frame(universe))
    out = base.merge(der[["date", "asset"] + DERIVED], on=["date", "asset"], how="left")
    out = out.sort_values(["asset", "date"]).reset_index(drop=True)
    out.attrs["universe"] = universe
    out.attrs["has_finbert"] = has_fb
    return out

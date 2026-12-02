"""Fase 1 de robustez: separar solapamiento de horizonte en el target de volatilidad.

Nada de este paquete modifica el pipeline publicado. Toma los paneles que ya existen
(`src.model.features` para energía, `src.sectors.panel` para los universos de equities),
les AGREGA una grilla de targets medidos en varianza, y evalúa un zoo de modelos sobre
los mismos 6 folds walk-forward.

Terminología: acá se habla de **volatilidad de retornos diarios**, no de *realized
volatility*, que en la literatura designa estimadores construidos con datos intradiarios.
"""

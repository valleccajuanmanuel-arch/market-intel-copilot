# Pre-registro — Fase 1 de robustez

> Registro de las decisiones de diseño **fijadas antes de correr un solo modelo**. El commit
> que incorpora este archivo precede a cualquier commit con resultados; esa es la prueba de
> que el criterio no se eligió después de ver los números.
>
> Fecha: 2026-12-01 · Rama: `robustness` · Código base: `e464da5`

## 0. Qué se está testeando

Si el resultado negativo publicado (el sentimiento de noticias no mejora el pronóstico de
volatilidad) sobrevive cuando se separa el **solapamiento de ventanas** del **horizonte de
pronóstico**.

El target publicado, `vol_{t+1}`, comparte 4 de sus 5 días con la ventana de la feature
`vol_t`. El baseline de persistencia alcanza R² = 0,8061 en buena parte por esa superposición
mecánica. Eso pudo haber dejado un residuo tan chico que cualquier señal genuina quedara
enmascarada.

**Terminología:** acá se dice *volatilidad de retornos diarios*, no *realized volatility*, que
en la literatura designa estimadores con datos intradiarios.

## 1. Grilla de targets (todos en varianza)

| | Definición | Solapamiento con `vol_t` | Rol |
|---|---|---|---|
| **T0** | var de [t−3 … t+1] = `vol_{t+1}²` | 4 de 5 días | Referencia. Reproduce lo publicado. |
| **T1** | `r²(t+1)` | **ninguno** | Aísla el efecto del solapamiento. |
| **T2** | Σ `r²` en [t+1 … t+5] | **ninguno** | Aísla el efecto del horizonte. |

## 2. Modelos (los mismos 6 folds walk-forward para todos)

1. `rw` — última realización equivalente
2. `ma5` — varianza de los últimos 5 días, escalada al horizonte
3. `har` — HAR sobre r² diarios (componentes 1, 5 y 22 días), OLS, en niveles
4. `har_log` — HAR en logs, con **corrección de retransformación de Duan (smearing)**
   calculada con los residuos del train de cada fold
5. `garch` — GARCH(1,1) con `arch`, parámetros del train de cada fold, filtrando el test hacia
   adelante sin reestimar. En T2, **pronóstico acumulado de 5 pasos** (suma de las varianzas
   de t+1 a t+5), no 5 × la de un paso
6. `har_vol` — HAR + volumen de noticias
7. `har_fb` — HAR + bloque FinBERT
8. `m3` — el modelo publicado (HistGradientBoosting), reentrenado para cada target
9. `combo` — promedio de pesos iguales entre `har` y `m3`

## 3. Comparación primaria

**`har_fb` contra `har`, en QLIKE, sobre T1 y T2.** Una sola comparación por target y universo.

Todo lo demás —GARCH, M3, combinación, volumen, MSE, y T0 entero— es **descriptivo** y se
reporta como tal, para no multiplicar comparaciones.

## 4. Pérdidas

- **QLIKE** = `ln(h) + s/h`. Esta forma admite `s = 0` (que existe: `r²(t+1)` es exactamente
  cero en el 1,9% de energía), así que sólo el **pronóstico** necesita piso, no el target.
  Da las mismas diferencias entre modelos que la forma normalizada.
- **MSE**, descriptiva.

## 5. Tests

- **Primario: Diebold-Mariano con Newey-West**, una cola, a favor de `har_fb`.
  Se declara que **bajo anidamiento DM es conservador** (sesgado a no rechazar).
- **Control: Clark-West sobre MSE**, su pérdida nativa. Descriptivo.
- El diferencial de pérdidas se promedia **por fecha entre activos** antes de aplicar
  Newey-West, para no tratar correlación transversal como información independiente.

## 6. Umbral de efecto mínimo de interés — **0,0044 en diferencia absoluta de QLIKE**

**Elegido por el usuario. Reemplaza al umbral anterior de "2% de la QLIKE media del HAR",
y el reemplazo queda registrado acá antes de correr ningún modelo.**

Es la pérdida esperada de un pronóstico con un **error proporcional constante del 10% en la
varianza**:

```
1/1,1 + ln(1,1) − 1 = 0,0044010889
```

Por qué este umbral y no uno relativo:

- **Invariante a las unidades.** Las diferencias de QLIKE lo son; el *nivel* no (reescalar los
  retornos desplaza `ln(h)` por una constante). Un umbral relativo al nivel quedaría atado a
  una constante arbitraria.
- **Independiente del ruido del proxy.** QLIKE es lineal en `s`, así que `E[QLIKE]` depende de
  `s` sólo por su media: el ruido del proxy agrega varianza al estimador, no sesgo al umbral.
- **Comparable entre T1 y T2.** Un umbral relativo al nivel de la QLIKE normalizada incluiría
  el ruido irreducible del proxy, que es mucho mayor en T1 (r² de un día) que en T2 (suma de
  cinco). Sería laxo en T1 y estricto en T2 — es decir, facilitaría confirmar el negativo justo
  donde el proxy es más ruidoso. Sesgo por construcción.
- No está definida sobre `s = 0` la forma normalizada, que sí ocurre en la versión con rancios
  de T1.

## 7. Regla de decisión (tres vías, por separado en T1 y T2)

Universos de decisión: **energía, tech, biotech**. Financials no tiene bloque FinBERT.

| Resultado | Condición |
|---|---|
| **Gana FinBERT** | DM-QLIKE p < 0,05 (una cola, a favor de `har_fb`) en **≥ 2 de 3** universos |
| **Negativo confirmado** | El **IC al 90%** de la mejora de QLIKE **excluye mejoras ≥ 0,0044** (TOST), en **≥ 2 de 3** universos |
| **Inconcluso** | Cualquier otro caso |

El **efecto mínimo detectable** se reporta pero **no entra en la decisión**.

## 8. Prints rancios — doble versión obligatoria

Un *print rancio* es un día cuyo cierre repite exactamente la observación previa. En Henry Hub
son el **5,14%** de los retornos (83 de 1.615): es carry-forward de la serie spot de la EIA, no
volatilidad cero real.

Diagnóstico corrido **antes** de fijar esta regla: en energía, en las filas cuyo target está
contaminado, el volumen de noticias cae de 17,27 a **6,28** (d de Cohen = −0,62, p = 1,3e−10) y
`abs_body`, que es una feature de FinBERT, pasa de 0,202 a **0,327** (d = +0,63, p = 8,8e−05).
La contaminación entra por los dos bloques que importan, así que **no** alcanza con decir que
ambos modelos ven las mismas filas: las features de texto pueden ganar poder predictivo
espurio detectando el artefacto.

**Regla:** T0, T1 y T2 se corren en las **dos versiones**, con y sin exclusión de rancios.
**"Gana FinBERT" y "negativo confirmado" sólo cuentan si coinciden en ambas versiones.
Si difieren, el resultado es inconcluso.**

## 9. Purga

Se eliminan del train las filas cuyo target se solapa con el período de test: **1 día** en T0 y
T1, **5 días** en T2, por activo, en el borde de cada fold.

## 10. Qué se reporta

Tabla por target × universo × modelo con MSE y QLIKE, los coeficientes del HAR, el número de
observaciones de test que quedan **después de la purga y las exclusiones**, y el efecto mínimo
detectable.

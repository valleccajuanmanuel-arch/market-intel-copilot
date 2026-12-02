# Pre-registro — Fase 1 de robustez

> **ENMIENDA 1 (seccion 11), registrada antes de correr la grilla completa.** Las secciones 1
> a 10 quedan tal como se escribieron y no se editan: un pre-registro se enmienda por
> agregado, nunca por reescritura. La Enmienda 1 precisa la seccion 3, agrega una regla
> general de elegibilidad para QLIKE y una sensibilidad no primaria, con divulgacion completa
> de lo que ya se habia visto cuando se propuso.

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

---

## 11. Enmienda 1 — especificación del primario y elegibilidad para QLIKE

> Fecha: 2026-12-01 · Rama: `robustness` · Registrada **antes** de correr la grilla completa.
> Código base de la enmienda: `89c354e`.

### 11.1 Qué se precisa

La sección 3 fija la comparación primaria como «`har_fb` contra `har`, en QLIKE», pero **no
dice si el HAR va en niveles o en logs**. La sección 2 lista los dos (`har` en niveles,
`har_log` en logs con corrección de Duan), así que la especificación primaria quedó ambigua.

**Se resuelve a favor de los logs.** La comparación primaria es:

```
har_log_fb   contra   har_log      en QLIKE, sobre T1 y T2
```

donde `har_log_fb` es `har_log` más el bloque FinBERT. En los modelos en logs los componentes
HAR entran en logaritmos y el bloque FinBERT en niveles, porque los puntajes de sentimiento no
son varianzas y pueden ser negativos. La retransformación lleva la corrección de smearing de
Duan de la sección 2.

### 11.2 Por qué, y por qué esto no es elegir especificación a conveniencia

QLIKE = `ln(h) + s/h` **no está definida si `h ≤ 0`**. Un OLS en niveles no restringe el signo
del pronóstico, así que produce varianzas pronosticadas no positivas que hay que parchar con un
piso arbitrario; un OLS sobre el log del target, retransformado con `exp()`, es positivo por
construcción y no necesita ninguno.

Esto es un argumento **a priori**, verificable sin mirar un solo resultado: se desprende de la
definición de la pérdida y de la del estimador. Que no se haya visto al redactar la sección 3
es un error de diseño, no un hallazgo empírico.

### 11.3 Divulgación completa

**Cuando se propuso esta enmienda, ya se habían visto resultados.** Concretamente:

- Se corrió un *smoke test* sobre **un solo universo (energía)**, en **T1 y T2**, en la
  **versión `con_rancios` únicamente**.
- En **niveles**: el efecto estimado se movía entre −2,80 y −0,80 según el piso elegido
  (1e−3, 1e−2 y 5e−2 × la media del target en el train), con sólo 5 a 11 pronósticos pisados
  sobre 1.973, y el efecto mínimo detectable quedaba entre 1,48 y 2,54 — es decir, **340 a 580
  veces el umbral de 0,0044**. Con esa especificación la regla de la sección 7 no puede dar
  otra cosa que «inconcluso», cualquiera sea el dato.
- En **logs**: T1 energía dio Δ QLIKE = −0,0118 (EE 0,0047; IC 90% [−0,0196, −0,0041]) y T2
  energía Δ QLIKE = −0,0104 (EE 0,0071; IC 90% [−0,0220, +0,0012]); MDE 0,0118 y 0,0175, o sea
  2,7 y 4,0 veces el umbral. Signo negativo = `har_log_fb` **pierde más** que `har_log`.

**No se corrieron todavía:** tech, biotech, financials, T0, ni la versión `sin_rancios` de
ningún universo o target. La decisión de la sección 7 exige coincidencia entre las dos
versiones de rancios y ≥ 2 de 3 universos, y nada de eso está observado al momento de firmar
esta enmienda.

Queda registrado que la enmienda se propuso **después** de ver los dos resultados de energía y
que por eso la propuesta no es neutral. El fundamento de 11.2 es anterior a los datos y el
lector puede evaluarlo por separado del momento en que se aplicó.

### 11.4 Regla general de elegibilidad para QLIKE

**Un modelo que produce al menos un pronóstico de varianza menor o igual a cero no es elegible
para una decisión basada en QLIKE.** La regla:

- es general, no específica de este caso, y se aplica **a todos los modelos por igual**;
- se evalúa sobre el pronóstico **crudo**, antes de aplicar cualquier piso;
- se reporta siempre: para cada universo × target × versión × modelo se informa cuántos
  pronósticos no positivos y cuántos no finitos hubo;
- **descalifica, no promueve.** Que un par de modelos no tenga pronósticos no positivos en
  alguna celda no lo convierte en primario; el primario es el de 11.1. Para que una comparación
  pueda decidir, **ambos** modelos del par tienen que ser elegibles en **todas** las celdas que
  entran en la decisión.

Un pronóstico no positivo no es un problema numérico menor: el piso que lo reemplaza es un
parámetro libre que no está en el modelo, y la sensibilidad medida en 11.3 muestra que mueve el
efecto estimado por un factor de 3,5 con 5 filas afectadas sobre 1.973.

### 11.5 Niveles: qué se reporta, y como qué

Los modelos en niveles **no se descartan**. Se reportan como **descriptivos**, con:

- **MSE**, que sí está definida para `h ≤ 0`, y **Clark-West** sobre MSE para el par anidado;
- la **sensibilidad de QLIKE al piso**, sobre la grilla de fracciones 1e−3, 1e−2 y 5e−2 × la
  media del target en el train, con el conteo de pronósticos pisados en cada caso.

Ninguno de esos números entra en la regla de decisión de la sección 7.

### 11.6 Sensibilidad agregada, no primaria: indicador de dato faltante

Las features de texto tienen entre **8,6% y 29,3%** de faltantes (días sin noticias) y se
imputan con la media del train de cada fold, para que `har` y `har_fb` se evalúen sobre las
mismas filas y el test pareado siga siendo válido. Pero imputar con la media mete un efecto
propio: el modelo puede estar aprendiendo *dónde falta el dato* en vez de *qué dice el texto*.

Se agrega `har_log_fb_mi`: igual que `har_log_fb` pero con, **además** de la imputación por la
media del train, un indicador binario de faltante por cada feature de texto que tenga faltantes
y variación en el train. La comparación `har_log_fb_mi` contra `har_log` se reporta como
**sensibilidad, no primaria**, y sirve para separar el efecto del texto del efecto de imputar.
Su equivalente en niveles, `har_fb_mi`, se reporta junto con los demás descriptivos de 11.5.

### 11.7 Lo que no cambia

Targets (sección 1), zoo de modelos (sección 2), pérdidas (sección 4), tests (sección 5),
**umbral de 0,0044** (sección 6), regla de decisión de tres vías y universos de decisión
(sección 7), doble versión de rancios con exigencia de coincidencia (sección 8), purga
(sección 9) y qué se reporta (sección 10).

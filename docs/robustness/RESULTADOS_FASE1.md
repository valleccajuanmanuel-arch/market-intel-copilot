# Resultados — Fase 1 de robustez

> Especificación: [`PREREGISTRO.md`](PREREGISTRO.md) §1–10 más la **Enmienda 1** (§11),
> commiteada en `f9d3a92` **antes** de correr la grilla. Código: `722449a`.
> Corrida: 2026-12-01. Datos en [`data/`](data/).
>
> Reproducir: `python -m src.robustness.run_phase1`

## Veredicto

| Target | con_rancios | sin_rancios | **Decisión** |
|---|---|---|---|
| **T1** (`r²(t+1)`, cero solapamiento) | negativo confirmado | negativo confirmado | **negativo confirmado** |
| **T2** (Σ `r²` en [t+1…t+5], cero solapamiento) | negativo confirmado | negativo confirmado | **negativo confirmado** |

El resultado negativo publicado **sobrevive** cuando se separa el solapamiento de ventanas del
horizonte de pronóstico. Las dos versiones de prints rancios coinciden, como exige §8, y el
TOST se cumple en **3 de 3** universos de decisión, por encima del mínimo de 2 de 3 (§7).

> **Limitación principal, que acota el alcance del veredicto (detalle en §9).** La potencia y la
> completitud del tratamiento están **invertidas**. Donde el diseño tiene potencia —tech y
> biotech, MDE de 0,08× a 0,89× el umbral— FinBERT es **una sola feature construida sobre 8
> títulos por ticker-día muestreados al azar, sin cuerpo de artículo**. Donde el bloque es
> completo —energía, 5 features sobre cuerpos enteros— el MDE es 2,5× a 4,0× el umbral, la
> sensibilidad con indicador de faltante no confirma, y T2 `sin_rancios` pasa el TOST por
> **0,00016** (IC 90% hasta +0,004242 contra un umbral de 0,0044011: un margen del 3,6%).
> Lo que está bien establecido es que **el sentimiento de titulares muestreados** no mejora el
> pronóstico. Que el bloque FinBERT completo tampoco lo haga es **consistente con los datos pero
> no está demostrado con potencia**.

## 1. Comparación primaria: `har_log_fb` vs `har_log`, QLIKE

Signo positivo = FinBERT **mejora**. Umbral pre-registrado: **0,0044011**.
IC al 90%. Newey-West con 6 rezagos en todas las celdas (mínimo exigido: 4 en T2).

### T1

| Universo | Versión | n obs | n fechas | Δ QLIKE | EE | p (DM) | IC 90% | MDE | MDE/umbral | TOST |
|---|---|---|---|---|---|---|---|---|---|---|
| tech | con_rancios | 4.506 | 751 | +0,000062 | 0,000504 | 0,451 | [−0,00077, +0,00089] | 0,00125 | **0,28×** | ✓ |
| tech | sin_rancios | 4.502 | 751 | +0,000064 | 0,000504 | 0,449 | [−0,00077, +0,00089] | 0,00125 | **0,28×** | ✓ |
| biotech | con_rancios | 4.506 | 751 | +0,000016 | 0,001572 | 0,496 | [−0,00257, +0,00260] | 0,00391 | **0,89×** | ✓ |
| biotech | sin_rancios | 4.484 | 751 | +0,000045 | 0,001570 | 0,489 | [−0,00254, +0,00263] | 0,00390 | **0,89×** | ✓ |
| energía | con_rancios | 1.973 | 760 | **−0,011849** | 0,004728 | 0,994 | [−0,01963, −0,00407] | 0,01176 | 2,67× | ✓ |
| energía | sin_rancios | 1.928 | 758 | **−0,011972** | 0,004865 | 0,993 | [−0,01998, −0,00397] | 0,01210 | 2,75× | ✓ |

### T2

| Universo | Versión | n obs | n fechas | Δ QLIKE | EE | p (DM) | IC 90% | MDE | MDE/umbral | TOST |
|---|---|---|---|---|---|---|---|---|---|---|
| tech | con_rancios | 4.488 | 748 | +0,000345 | 0,000596 | 0,282 | [−0,00064, +0,00133] | 0,00148 | **0,34×** | ✓ |
| tech | sin_rancios | 4.468 | 748 | +0,000378 | 0,000594 | 0,263 | [−0,00060, +0,00136] | 0,00148 | **0,34×** | ✓ |
| biotech | con_rancios | 4.488 | 748 | −0,000230 | 0,000138 | 0,953 | [−0,00046, −0,000004] | 0,00034 | **0,08×** | ✓ |
| biotech | sin_rancios | 4.381 | 748 | −0,000246 | 0,000225 | 0,863 | [−0,00062, +0,00012] | 0,00056 | **0,13×** | ✓ |
| energía | con_rancios | 1.963 | 756 | **−0,010397** | 0,007053 | 0,930 | [−0,02200, +0,00120] | 0,01754 | 3,98× | ✓ |
| energía | sin_rancios | 1.740 | 746 | −0,003046 | 0,004431 | 0,754 | [−0,01033, +0,00424] | 0,01102 | 2,50× | ✓ |

### T0 (referencia, descriptiva: reproduce el solapamiento de lo publicado)

| Universo | Versión | Δ QLIKE | p (DM) | IC 90% | MDE/umbral | TOST |
|---|---|---|---|---|---|---|
| energía | con_rancios | +0,000603 | 0,163 | [−0,00041, +0,00161] | 0,35× | ✓ |
| energía | sin_rancios | +0,000193 | 0,267 | [−0,00032, +0,00070] | 0,18× | ✓ |
| tech | con_rancios | −0,000009 | 0,516 | [−0,00038, +0,00036] | 0,13× | ✓ |
| tech | sin_rancios | −0,000018 | 0,539 | [−0,00032, +0,00028] | 0,10× | ✓ |
| biotech | con_rancios | −0,000032 | 0,571 | [−0,00032, +0,00026] | 0,10× | ✓ |
| biotech | sin_rancios | −0,000002 | 0,505 | [−0,00028, +0,00027] | 0,09× | ✓ |

### Potencia: en qué celdas el diseño pudo detectar el efecto mínimo de interés

| Celda | MDE / umbral | Lectura |
|---|---|---|
| biotech T2 | 0,08–0,13× | El diseño detectaría un efecto **8 a 12 veces menor** que el umbral. |
| tech T1, T2 | 0,28–0,34× | Detectaría un efecto **3 veces menor** que el umbral. |
| biotech T1 | 0,89× | Justo por debajo del umbral. |
| energía T1, T2 | 2,50–3,98× | **Subpotenciado**: no distinguiría de cero un efecto del tamaño del umbral. |

Esto importa para interpretar el veredicto. En **tech y biotech** el negativo se confirma con
potencia suficiente: el diseño podía ver un efecto del tamaño pre-registrado y no lo vio. En
**energía** el TOST se cumple porque el efecto estimado es **claramente negativo** (FinBERT
pierde más), no porque haya potencia para descartar un efecto positivo chico. Las dos cosas
cuentan igual para la regla de §7, pero no son el mismo tipo de evidencia y se declaran por
separado.

## 2. Tabla de pérdidas por target × universo × modelo

`ELEG` = elegible para decidir con QLIKE según §11.4 (cero pronósticos de varianza no
positivos sobre el pronóstico crudo). QLIKE = `ln(h) + s/h`; las diferencias son invariantes a
unidades, el **nivel no**, así que sólo se comparan modelos dentro de una misma columna.

### T1 / con_rancios

| modelo | energía QLIKE | MSE | ELEG | tech QLIKE | MSE | ELEG | biotech QLIKE | MSE | ELEG | financials QLIKE | MSE | ELEG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rw | 64,638 | 4,03e−03 | NO | 38,520 | 9,86e−06 | NO | 22,223 | 9,34e−06 | NO | 30,751 | 1,20e−06 | NO |
| ma5 | −5,280 | 3,19e−03 | sí | −5,683 | 6,00e−06 | sí | −5,969 | 5,68e−06 | sí | −6,578 | 7,83e−07 | sí |
| garch | **−5,740** | 2,55e−03 | sí | −6,448 | 5,28e−06 | sí | −6,655 | 4,97e−06 | sí | −7,144 | 7,38e−07 | sí |
| har | −4,781 | 2,63e−03 | sí | −6,359 | 5,25e−06 | sí | −6,553 | 5,67e−06 | sí | −7,178 | 7,25e−07 | sí |
| har_vol | 31,689 | 2,62e−03 | NO | −5,468 | 5,24e−06 | NO | −5,355 | 5,67e−06 | NO | 11,982 | 7,25e−07 | NO |
| har_fb | −1,977 | 2,63e−03 | NO | −6,358 | 5,25e−06 | sí | −5,532 | 5,67e−06 | NO | — | — | — |
| har_fb_mi | 0,745 | 2,63e−03 | NO | −6,363 | 5,25e−06 | sí | −1,314 | 5,68e−06 | NO | — | — | — |
| **har_log** | −5,582 | 2,52e−03 | sí | −6,423 | 5,25e−06 | sí | −6,644 | 4,98e−06 | sí | **−7,187** | 7,04e−07 | sí |
| har_log_vol | −5,571 | 2,52e−03 | sí | −6,423 | 5,26e−06 | sí | −6,653 | 4,98e−06 | sí | −7,183 | 7,06e−07 | sí |
| **har_log_fb** | −5,569 | 2,52e−03 | sí | −6,423 | 5,25e−06 | sí | −6,644 | 4,97e−06 | sí | — | — | — |
| har_log_fb_mi | −5,551 | 2,52e−03 | sí | −6,422 | 5,26e−06 | sí | −6,643 | 4,97e−06 | sí | — | — | — |
| m3 (publicado) | 36,455 | 2,68e−03 | NO | 5,019 | 5,50e−06 | NO | −2,457 | 5,27e−06 | NO | 8,899 | 7,85e−07 | NO |
| combo | 6,216 | 2,60e−03 | NO | −5,948 | 5,29e−06 | NO | −6,585 | 5,30e−06 | sí | −7,177 | 7,37e−07 | sí |

### T2 / con_rancios

| modelo | energía QLIKE | MSE | ELEG | tech QLIKE | MSE | ELEG | biotech QLIKE | MSE | ELEG | financials QLIKE | MSE | ELEG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rw = ma5 | −2,994 | 5,94e−02 | sí | −3,694 | 5,62e−05 | sí | −4,118 | 4,96e−05 | sí | −4,884 | 8,20e−06 | sí |
| garch | **−3,574** | 4,44e−02 | sí | −4,809 | 3,42e−05 | sí | **−5,029** | 3,03e−05 | sí | −5,522 | 5,63e−06 | sí |
| har | 0,980 | 4,54e−02 | NO | −4,721 | 3,37e−05 | sí | −4,869 | 3,53e−05 | sí | −5,524 | 5,88e−06 | sí |
| har_vol | 58,503 | 4,50e−02 | NO | −1,712 | 3,35e−05 | NO | −4,866 | 3,53e−05 | sí | 13,849 | 5,91e−06 | NO |
| har_fb | 29,064 | 4,54e−02 | NO | −4,723 | 3,36e−05 | sí | −4,866 | 3,53e−05 | sí | — | — | — |
| har_fb_mi | 31,400 | 4,55e−02 | NO | −4,731 | 3,35e−05 | sí | −4,861 | 3,57e−05 | sí | — | — | — |
| **har_log** | −3,552 | 4,24e−02 | sí | **−4,784** | 3,36e−05 | sí | −5,004 | 3,04e−05 | sí | **−5,562** | 5,03e−06 | sí |
| har_log_vol | −3,565 | 4,23e−02 | sí | −4,786 | 3,35e−05 | sí | −5,004 | 3,04e−05 | sí | −5,565 | 5,01e−06 | sí |
| **har_log_fb** | −3,540 | 4,24e−02 | sí | −4,785 | 3,36e−05 | sí | −5,003 | 3,04e−05 | sí | — | — | — |
| har_log_fb_mi | −3,494 | 4,24e−02 | sí | −4,784 | 3,36e−05 | sí | −5,004 | 3,03e−05 | sí | — | — | — |
| m3 (publicado) | 196,028 | 4,48e−02 | NO | −3,122 | 3,46e−05 | NO | −2,630 | 4,06e−05 | NO | 6,563 | 6,22e−06 | NO |
| combo | 3,166 | 4,35e−02 | NO | −4,745 | 3,30e−05 | sí | −4,803 | 3,40e−05 | NO | −4,562 | 5,66e−06 | NO |

Las versiones `sin_rancios` y el target T0 están en
[`data/phase1_losses.csv`](data/phase1_losses.csv) (todas las 24 celdas × 13 modelos).

En T2, `rw` y `ma5` son **el mismo estimador** (la suma de 5 días es 5 × la media de 5 días
escalada al horizonte). Se reporta así en vez de inventar una diferencia.

## 3. Elegibilidad para QLIKE — regla general §11.4

Conteo sobre las 24 celdas (4 universos × 3 targets × 2 versiones; 18 para los modelos que
necesitan el bloque FinBERT, ausente en financials).

| Modelo | Celdas elegibles | Pronósticos ≤ 0 | No finitos |
|---|---|---|---|
| `garch` | 24 / 24 | 0 | 0 |
| `har_log` | 24 / 24 | 0 | 0 |
| `har_log_vol` | 24 / 24 | 0 | 0 |
| `ma5` | 24 / 24 | 0 | 0 |
| `har_log_fb` | 18 / 18 | 0 | 0 |
| `har_log_fb_mi` | 18 / 18 | 0 | 0 |
| `har` | 16 / 24 | 159 | 0 |
| `rw` | 16 / 24 | 173 | 0 |
| `combo` | 12 / 24 | 166 | 0 |
| `har_fb` | 8 / 18 | 374 | 0 |
| `har_fb_mi` | 8 / 18 | 573 | 0 |
| `m3` | 2 / 24 | 948 | 0 |
| `har_vol` | 2 / 24 | 2.337 | 0 |

La regla **descalifica, no promueve** (§11.4): que `har` sea elegible en 16 celdas no lo
convierte en primario, y para que un par pueda decidir **ambos** miembros tienen que ser
elegibles en **todas** las celdas de decisión. El par en niveles falla esa condición: `har_fb`
produce 374 pronósticos de varianza no positivos.

Dos observaciones que conviene no dejar implícitas:

- **`rw` da 173 pronósticos no positivos** porque `r²(t)` es exactamente cero en los días de
  print rancio. Un pronóstico de varianza cero hace infinita la QLIKE. Es el artefacto de datos
  documentado en §8 apareciendo por otra puerta.
- **`m3`, el modelo publicado, da 948 pronósticos no positivos** al reentrenarlo sobre targets
  en varianza. Esto **no** es un defecto del resultado publicado, que se evaluó con R² sobre el
  nivel de volatilidad y no con QLIKE; es una propiedad del gradient boosting sin restricción
  de signo, y lo deja fuera de cualquier decisión basada en QLIKE.

## 4. Coeficientes del HAR (promedio de los 6 folds, `con_rancios`)

### En logs — la especificación primaria

| Universo | Target | const | log rv_d (1 día) | log rv_w (5 días) | log rv_m (22 días) |
|---|---|---|---|---|---|
| energía | T1 | −2,639 | 0,009 | 0,320 | 0,459 |
| tech | T1 | −2,882 | −0,009 | 0,215 | 0,589 |
| biotech | T1 | −2,430 | 0,028 | 0,256 | 0,568 |
| financials | T1 | −3,326 | 0,039 | 0,229 | 0,470 |
| energía | T2 | −0,170 | 0,021 | 0,367 | 0,375 |
| tech | T2 | −0,355 | 0,018 | 0,194 | 0,548 |
| biotech | T2 | −0,110 | 0,035 | 0,203 | 0,565 |
| financials | T2 | −1,408 | 0,053 | 0,112 | 0,482 |

Estructura de libro de texto y estable en los cuatro universos: **el componente mensual domina**
(0,37–0,59), el semanal va en el medio (0,11–0,37) y el **diario es prácticamente cero**
(−0,009 a 0,053), con suma de pendientes entre 0,647 y 0,852 — persistente pero con reversión a
la media.

**El coeficiente diario cercano a cero no se interpreta.** `log r²` de un solo día es un regresor
muy ruidoso, y el error de medición atenúa su coeficiente hacia cero por construcción. Un
coeficiente chico ahí no dice que la información del día no importe; dice que esa variable la
mide mal. Lo único que se usa de esta tabla es la **estabilidad** de la estructura entre los
cuatro universos, que es lo que hace del log-HAR un baseline creíble.

### En niveles — la especificación descalificada

| Universo | Target | const | rv_d | rv_w | rv_m |
|---|---|---|---|---|---|
| energía | T1 | 0,0021 | 0,255 | 0,041 | 0,034 |
| tech | T1 | 0,0004 | 0,014 | 0,225 | 0,346 |
| biotech | T1 | 0,0003 | 0,408 | 0,130 | 0,132 |
| financials | T1 | 0,0001 | 0,231 | 0,406 | 0,101 |
| energía | T2 | 0,0137 | 1,823 | **−0,188** | 0,132 |
| tech | T2 | 0,0023 | 0,151 | 0,742 | **1,750** |
| biotech | T2 | 0,0026 | 1,083 | 0,206 | **1,186** |
| financials | T2 | 0,0010 | 0,595 | **2,135** | 0,359 |

Inestables entre universos, con signos negativos y pendientes individuales por encima de 1. Esa
inestabilidad es la causa mecánica de los pronósticos no positivos de la sección 3, y la razón
por la que §11.1 resolvió la ambigüedad del pre-registro a favor de los logs.

### Bloque FinBERT en `har_log_fb` (promedio de folds, `con_rancios`)

| Universo | Target | title_mean | body_mean | body_std | pos−neg ratio | abs_body |
|---|---|---|---|---|---|---|
| energía | T1 | +0,194 | −0,005 | +0,371 | +0,123 | −0,057 |
| tech | T1 | **−0,005** | — | — | — | — |
| biotech | T1 | +0,094 | — | — | — | — |
| energía | T2 | +0,064 | +0,169 | +0,042 | −0,114 | −0,007 |
| tech | T2 | **−0,105** | — | — | — | — |
| biotech | T2 | +0,008 | — | — | — | — |
| | | | | | | |

`finbert_title_mean` es la única feature de texto presente en los tres universos, y **cambia de
signo entre ellos**: +0,194 / −0,005 / +0,094 en T1 y +0,064 / −0,105 / +0,008 en T2. Dentro de
energía, `pos−neg ratio` también se da vuelta entre T1 (+0,123) y T2 (−0,114). Es el mismo
patrón que ya había aparecido en el resultado publicado, donde la media de energía cambiaba de
signo al pasar del estimador agrupado al macro. Coeficientes que no mantienen el signo al
cambiar de universo o de target no describen un mecanismo; describen ruido.

## 5. Observaciones de test después de purga y exclusiones

| Universo | Target | Versión | folds | n test | fechas | n train final | purgadas | excluidas por rancios |
|---|---|---|---|---|---|---|---|---|
| energía | T0 | con_rancios | 6 | 1.973 | 760 | 19.114 | 18 | 0 |
| energía | T0 | sin_rancios | 6 | 1.769 | 755 | 17.503 | 18 | 385 |
| energía | T1 | con_rancios | 6 | 1.973 | 760 | 19.114 | 18 | 0 |
| energía | T1 | sin_rancios | 6 | 1.928 | 758 | 18.743 | 18 | 88 |
| energía | T2 | con_rancios | 6 | 1.963 | 756 | 19.042 | 90 | 0 |
| energía | T2 | sin_rancios | 6 | 1.740 | 746 | 17.256 | 90 | 423 |
| tech | T0 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| tech | T0 | sin_rancios | 6 | 4.486 | 751 | 42.420 | 36 | 70 |
| tech | T1 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| tech | T1 | sin_rancios | 6 | 4.502 | 751 | 42.717 | 36 | 14 |
| tech | T2 | con_rancios | 6 | 4.488 | 748 | 42.648 | 180 | 0 |
| tech | T2 | sin_rancios | 6 | 4.468 | 748 | 42.273 | 180 | 70 |
| biotech | T0 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| biotech | T0 | sin_rancios | 6 | 4.399 | 751 | 42.144 | 36 | 177 |
| biotech | T1 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| biotech | T1 | sin_rancios | 6 | 4.484 | 751 | 42.659 | 36 | 36 |
| biotech | T2 | con_rancios | 6 | 4.488 | 748 | 42.648 | 180 | 0 |
| biotech | T2 | sin_rancios | 6 | 4.381 | 748 | 41.994 | 180 | 177 |
| financials | T0 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| financials | T0 | sin_rancios | 6 | 4.418 | 751 | 42.020 | 36 | 179 |
| financials | T1 | con_rancios | 6 | 4.506 | 751 | 42.792 | 36 | 0 |
| financials | T1 | sin_rancios | 6 | 4.488 | 751 | 42.637 | 36 | 36 |
| financials | T2 | con_rancios | 6 | 4.488 | 748 | 42.648 | 180 | 0 |
| financials | T2 | sin_rancios | 6 | 4.399 | 748 | 41.872 | 180 | 180 |

Los seis folds corren en las 24 celdas; ninguno se descartó por tamaño. `n train final` es la
suma sobre los folds, así que las ventanas expansivas cuentan varias veces; `purgadas` es el
total de filas quitadas en el borde de cada fold (1 día por activo en T0 y T1, 5 en T2). La
columna `excluidas por rancios` cuenta las filas marcadas en **todo el panel**, no sólo en las
ventanas de test; del lado del test el efecto es el siguiente:

| Universo | T0 | T1 | T2 |
|---|---|---|---|
| energía | 204 (10,3%) | 45 (2,3%) | **223 (11,4%)** |
| biotech | 107 (2,4%) | 22 (0,5%) | 107 (2,4%) |
| financials | 88 (2,0%) | 18 (0,4%) | 89 (2,0%) |
| tech | 20 (0,4%) | 4 (0,1%) | 20 (0,5%) |

La exclusión es asimétrica por diseño, no por error: la ventana de T2 abarca 5 días, así que un
solo print repetido contamina 5 filas. Energía es el universo más afectado —11,4% del test en
T2 contra 2,3% en T1— consistente con el 5,14% de prints repetidos de Henry Hub, y es también el
universo donde más se mueve el resultado entre versiones (Δ QLIKE de T2 pasa de −0,0104 a
−0,0030). Que el veredicto coincida en ambas versiones pese a eso es parte de lo que da fuerza
al negativo.

## 6. Niveles, descriptivos (§11.5)

### 6.1 Sensibilidad de QLIKE al piso — por qué los niveles no pueden decidir

`har_fb` vs `har`, Δ QLIKE sobre la grilla de pisos. `con_rancios`.

| Universo | Target | piso 1e−3 | piso 1e−2 | piso 5e−2 | pisados (base → grande) |
|---|---|---|---|---|---|
| energía | T1 | −2,430 | −0,828 | −0,690 | 0 → 10…19 |
| energía | T2 | **−24,799** | −2,523 | −0,566 | 3 → 36…39 |
| biotech | T1 | −1,020 | −0,199 | −0,103 | 0 → 30…44 |
| biotech | T2 | −0,0029 | −0,0029 | −0,0029 | 0 → 0 |
| tech | T1 | −0,0013 | −0,0013 | −0,0013 | 0 → 0 |
| tech | T2 | +0,0016 | +0,0016 | +0,0016 | 0 → 0 |

Donde hay pronósticos pisados, el efecto estimado se mueve **por un factor de 10 a 44** según
un parámetro que no está en el modelo: en energía T2 va de −24,8 a −0,57, con 36 a 39 filas
pisadas sobre 1.963, y el MDE pasa de 9.196× a 175× el umbral. Donde no hay ninguno (tech, y
biotech en T2) el número es estable, lo que confirma que el problema es el piso y no el universo.
El mejor caso de niveles sigue teniendo un MDE de 0,54× a 1,8× el umbral, contra 0,08–0,34× del
par en logs en las mismas celdas.

### 6.2 MSE y Clark-West

Clark-West rechaza al 5% en **6 de las 18 celdas**. Puestas en escala:

| Universo | Target | Versión | MSE `har` | MSE `har_fb` | Mejora relativa | p (DM, MSE) | p (Clark-West) |
|---|---|---|---|---|---|---|---|
| biotech | T2 | sin_rancios | 3,437e−05 | 3,430e−05 | **+0,198%** | 0,201 | **0,013** |
| tech | T2 | sin_rancios | 3,380e−05 | 3,375e−05 | **+0,152%** | 0,052 | **0,013** |
| tech | T2 | con_rancios | 3,365e−05 | 3,360e−05 | **+0,151%** | 0,055 | **0,014** |
| biotech | T1 | con_rancios | 5,671e−06 | 5,672e−06 | **−0,013%** | 0,532 | **0,015** |
| biotech | T1 | sin_rancios | 5,698e−06 | 5,699e−06 | **−0,016%** | 0,540 | **0,018** |
| biotech | T2 | con_rancios | 3,533e−05 | 3,527e−05 | +0,149% | 0,231 | **0,023** |

Esto hay que reportarlo, no enterrarlo. Cuatro lecturas, en orden de importancia:

0. **Las 18 celdas no son 18 pruebas independientes.** `con_rancios` y `sin_rancios` son casi
   duplicados: comparten entre el 88% y el 99,9% de las filas de test (§5), así que las dos
   versiones de una misma celda son prácticamente la misma prueba. Las 6 celdas que rechazan son
   **3 pares de (universo, target)** —biotech T1, biotech T2, tech T2— sobre **9 combinaciones
   efectivamente independientes**, no 6 de 18. Esa es la cuenta correcta, y también desarma el
   consuelo fácil de "sólo un tercio": es un tercio de las celdas independientes.
1. **En biotech T1, Clark-West rechaza mientras el MSE fuera de muestra es peor** (−0,013% y
   −0,016%). Eso no es una contradicción: Clark-West contrasta la hipótesis de que los
   coeficientes extra son **cero en población** y para eso devuelve el castigo por ruido de
   estimación. Puede rechazar aunque el modelo grande pronostique peor. Es exactamente por eso
   que §5 lo declaró **control descriptivo** y no test de decisión.
2. **Las mejoras son de 0,15% a 0,20% del MSE.** El umbral pre-registrado corresponde a un error
   proporcional del 10% en la varianza. Una mejora de dos décimas de punto porcentual de MSE no
   se acerca a eso por dos órdenes de magnitud.
3. **El par en niveles no es elegible** en 10 de las 18 celdas (§11.4), y el MSE no castiga los
   pronósticos no positivos que lo descalifican: les asigna un error finito y chico.

**Lectura conjunta:** hay un **posible efecto en la población** —los coeficientes del bloque
FinBERT probablemente no son exactamente cero— que es **económicamente despreciable** y que **no
sobrevive fuera de muestra**. Las tres cosas son compatibles, y las tres hay que decirlas juntas:
quedarse sólo con la primera exagera el hallazgo y quedarse sólo con la tercera lo oculta.

Sobre el par primario en logs, el MSE cuenta la misma historia que QLIKE: mejoras de 0,02% a
0,21% en T1 y T2. La excepción es **energía T0**, donde `har_log_fb` baja el MSE un 1,9%
(`con_rancios`) y un 3,8% (`sin_rancios`) — pero T0 es el target con 4 de 5 días de
solapamiento, su QLIKE no es significativa (p = 0,16 y 0,27) y su MSE lo dominan unas pocas
observaciones grandes. Es el tipo de hallazgo que T1 y T2 existen para descartar.

## 7. Sensibilidad no primaria: indicador de dato faltante (§11.6)

`har_log_fb_mi` vs `har_log`. Las features de texto tienen 8,6%–29,3% de faltantes y se imputan
con la media del train; esta variante agrega además un indicador binario por feature.

| Universo | Target | Δ QLIKE | EE | IC 90% | MDE/umbral | TOST |
|---|---|---|---|---|---|---|
| tech | T1 | −0,00042 | 0,00071 | [−0,00159, +0,00075] | 0,40× | ✓ |
| tech | T2 | −0,00003 | 0,00067 | [−0,00113, +0,00107] | 0,38× | ✓ |
| biotech | T1 | −0,00111 | 0,00185 | [−0,00416, +0,00194] | 1,05× | ✓ |
| biotech | T2 | +0,00006 | 0,00079 | [−0,00125, +0,00136] | 0,45× | ✓ |
| energía | T1 | −0,02597 | 0,01900 | [−0,05722, +0,00527] | **10,7×** | ✗ |
| energía | T2 | −0,04955 | 0,03960 | [−0,11469, +0,01559] | **22,4×** | ✗ |

En tech y biotech la conclusión no se mueve: el efecto sigue centrado en cero y el TOST se
cumple en las dos versiones. **En energía la variante se desarma**: el error estándar se
multiplica por 4 a 6 y el TOST no se cumple. La causa es identificable: los días sin noticias en
energía son en buena medida los mismos días de print rancio documentados en §8 (volumen de
noticias 6,28 contra 17,27 en las filas contaminadas), así que los indicadores de faltante
cargan justo las observaciones patológicas, sobre sólo 3 activos y 1.973 filas de test.

**Esto no cambia el veredicto** —es una sensibilidad declarada como no primaria antes de
correrla— pero sí acota el alcance: la conclusión de la Fase 1 es robusta a la forma de tratar
los faltantes en tech y biotech, y en energía queda sin determinar por esa vía.

## 8. Por qué un R² bajo en T1 es esperable aunque el modelo sea bueno

Con `r(t+1) = σ(t+1)·z(t+1)` y `z` la innovación estandarizada (`E[z²]=1`, `E[z⁴]=κ`), el target
de T1 es `s = h·z²` con `h = σ²(t+1)`. El mejor pronóstico posible es `h`, y aun así queda el
error `h·(z²−1)`, irreducible: nadie pronostica `z²`. Con `v = Var(h)/E[h]²`:

```
Var(s)       = E[h]² · (κv + κ − 1)
E[(s − h)²]  = E[h]² · (1 + v) · (κ − 1)

R²_max       = v / (κv + κ − 1)
```

Cuando `v → ∞`, `R²_max → 1/κ`: hay un techo que no depende de cuán predecible sea la
volatilidad, sólo de la curtosis de las innovaciones. Para `κ=3, v=1` el techo es 20%; para
`κ=6, v=1` es **1/11 ≈ 9,1%**.

`κ` tiene que ser la curtosis de las innovaciones **estandarizadas**, no la de los retornos
crudos: la del retorno crudo mezcla la variación de `σ²` con la de `z`, sale mucho más alta y
subestimaría el techo. Se calcula en [`ceiling.py`](../../src/robustness/ceiling.py) como
`κ = mean(z⁴)/mean(z²)²` con `z_t = (r_t − μ)/√h_t` y `h_t` la varianza condicional filtrada de
un GARCH(1,1) **cuyos parámetros se estiman con datos anteriores a 2023-07-01**; `κ` y `v` se
miden sobre el período de evaluación. Reproducir: `python -m src.robustness.ceiling`.

| Universo | Activo | n | κ estand. | κ crudos | v | **R²_max** | 1/κ | R² de `har_log` |
|---|---|---|---|---|---|---|---|---|
| energía | WTI | 637 | 4,28 | 9,74 | 1,331 | **14,8%** | 23,4% | 4,8% |
| energía | BRENT | 694 | 4,81 | 9,25 | 1,149 | **12,3%** | 20,8% | 3,8% |
| energía | HENRY_HUB | 642 | 125,22 | 61,53 | 11,207 | **0,7%** | 0,8% | 1,5% |
| tech | AAPL | 752 | 7,26 | 13,21 | 0,997 | **7,4%** | 13,8% | 3,7% |
| tech | MSFT | 752 | 7,86 | 9,12 | 0,409 | **4,1%** | 12,7% | −3,2% |
| tech | TSLA | 752 | 6,97 | 6,91 | 0,257 | **3,3%** | 14,4% | 0,2% |
| tech | NVDA | 752 | 6,99 | 7,77 | 0,230 | **3,0%** | 14,3% | 0,9% |
| tech | META | 752 | 15,40 | 13,04 | 0,650 | **2,7%** | 6,5% | −2,8% |
| tech | AMD | 752 | 9,88 | 8,41 | 0,298 | **2,5%** | 10,1% | −0,1% |
| financials | C | 752 | 8,33 | 8,85 | 0,900 | **6,1%** | 12,0% | 2,0% |
| financials | GS | 752 | 7,38 | 9,79 | 0,523 | **5,1%** | 13,6% | 2,7% |
| financials | BAC | 752 | 9,94 | 9,77 | 0,643 | **4,2%** | 10,1% | 1,9% |
| financials | MS | 752 | 8,62 | 9,12 | 0,472 | **4,0%** | 11,6% | 2,6% |
| financials | JPM | 752 | 12,55 | 11,04 | 0,523 | **2,9%** | 8,0% | 0,9% |
| financials | WFC | 752 | 11,25 | 9,01 | 0,294 | **2,2%** | 8,9% | −0,7% |
| biotech | BNTX | 752 | 11,02 | 11,36 | 0,620 | **3,7%** | 9,1% | −1,7% |
| biotech | PFE | 752 | 5,32 | 5,09 | 0,197 | **3,7%** | 18,8% | −10,0% |
| biotech | REGN | 752 | 21,45 | 23,77 | 0,832 | **2,2%** | 4,7% | −1,5% |
| biotech | MRNA | 752 | 8,50 | 6,27 | 0,146 | **1,7%** | 11,8% | −3,5% |
| biotech | VRTX | 752 | 36,32 | 39,38 | 1,183 | **1,5%** | 2,8% | −3,0% |
| biotech | GILD | 752 | 10,42 | 7,96 | 0,165 | **1,5%** | 9,6% | −8,5% |

Medianas del techo por universo: **energía 12,3%, financials 4,1%, tech 3,2%, biotech 1,9%**.

Cuatro lecturas, incluidas las que no favorecen el cálculo:

1. **El techo es bajo: 1,5% a 14,8%.** Un R² de 0,05 en T1 no es un modelo malo; puede ser un
   tercio del máximo alcanzable.
2. **La corrección de κ sólo opera donde el GARCH ajusta bien.** En WTI y Brent κ baja de ~9,5 a
   ~4,5, como corresponde. Pero en **AMD, META, REGN y VRTX la κ estandarizada es mayor que la
   cruda**: el GARCH(1,1) no absorbe los saltos (en biotech, resultados de ensayos clínicos), así
   que estandarizar empeora las colas en lugar de limpiarlas. Para esos activos el techo que se
   reporta es un límite de esta familia de modelos, no un límite del problema.
3. **κ no es estimable con 752 observaciones cuando las colas son gruesas.** VRTX con κ = 36,3 y
   REGN con 21,4 están determinados por uno o dos días. El error de muestreo del cuarto momento
   es enorme y se traslada al techo.
4. **Henry Hub viola el supuesto.** El R² empírico del `har_log` (1,5%) **supera** el techo
   estimado (0,7%), lo que es imposible si `z` fuera independiente de `h`. Ahí la descomposición
   no aplica y el techo no es confiable.

El R² empírico por activo es **negativo** en la mayoría de tech y biotech (mediana −3,3% en
biotech). Dos causas, ninguna de las cuales rescata al modelo: se ajusta agrupado por universo y
el R² se mide por activo, y el MSE sobre `r²` lo dominan dos o tres días extremos. La conclusión
que se sostiene es más modesta que "el modelo alcanza X% del techo": en T1 **el R² no es una
lente útil**, ni para evaluar el modelo ni para comparar universos, y por eso la decisión de §7
descansa en QLIKE con un umbral absoluto.

Eso ubica los otros dos targets:

- **T0 (R² = 0,8061 en lo publicado)** no mide capacidad de pronóstico: `vol_{t+1}` comparte 4
  de sus 5 días con `vol_t`, así que el 80% del target ya está observado al cierre de `t`.
- **T2** promedia cinco `z²`, lo que reduce el ruido irreducible, así que su techo es más alto.
  Es el target donde una señal genuina tendría más margen para aparecer, y es justamente donde el
  MDE del diseño es peor (0,0175 contra 0,0118 en energía T1). El target más informativo es el
  que tiene menos observaciones efectivas.

## 9. Limitación principal: la potencia y el tratamiento están invertidos

Esta es la objeción más fuerte que se le puede hacer a la Fase 1, y conviene ponerla primero.

| | energía | tech | biotech |
|---|---|---|---|
| **Features de texto** | **5**: `title_mean`, `body_mean`, `body_std`, `pos−neg ratio`, `abs_body` | **1**: `title_mean` | **1**: `title_mean` |
| **Fuente** | **cuerpo completo** del artículo | sólo **título** (`MAX_LEN=64`) | sólo **título** (`MAX_LEN=64`) |
| **Muestreo** | sin cap | **8 títulos por ticker-día**, al azar | **8 títulos por ticker-día**, al azar |
| Activos | 3 | 6 | 6 |
| n test (T1) | 1.973 | 4.506 | 4.506 |
| **MDE / umbral (T1)** | 2,67× | **0,28×** | **0,89×** |
| **MDE / umbral (T2)** | 3,98× | **0,34×** | **0,08×** |
| Sensibilidad MI (§7) | **no confirma** | confirma | confirma |

El muestreo de títulos está en [`score_titles.py`](../../src/sectors/score_titles.py): `PER_DAY
= 8`, `df.sample(frac=1.0).groupby(["asset","date"]).head(per_day)`. Fue una decisión de costo de
cómputo razonable en su momento —los mega-caps tienen cientos de miles de notas— pero para esta
pregunta tiene una consecuencia incómoda: **el universo donde el test tiene potencia es el que
recibe la versión más débil posible del tratamiento.**

Por lo tanto el veredicto se enuncia en dos niveles, y sólo el primero está bien establecido:

1. **Establecido con potencia adecuada.** El **sentimiento de titulares muestreados**, resumido
   en una media diaria, no mejora el pronóstico de la volatilidad de retornos diarios a 1 ni a 5
   días por encima de un log-HAR, en tech y biotech. El diseño podía detectar un efecto del
   tamaño pre-registrado (MDE de 0,08× a 0,89× el umbral) y no lo encontró.
2. **Consistente con los datos, pero no demostrado.** Que el **bloque FinBERT completo** —cuerpo
   del artículo, dispersión, ratio de polaridad— tampoco aporte. En energía, el único universo
   donde ese bloque existe, el efecto estimado es claramente negativo (−0,0118 en T1) pero el
   MDE es 2,5× a 4,0× el umbral, el TOST de T2 `sin_rancios` pasa por un margen del 3,6%, y la
   sensibilidad con indicador de faltante **no confirma**. Tres activos y 1.973 filas de test no
   alcanzan para cerrar esa pregunta.

### Cómo se cerraría, y qué parte no se puede cerrar

Hay que separar los dos defectos del tratamiento, porque **sólo uno es reparable con los datos
que existen**.

**El muestreo sí se puede quitar.** Los payloads crudos tienen todos los títulos: 366.736 notas
en tech y 44.679 en biotech, sobre 6 tickers cada uno. Scorear todos en vez de 8 por ticker-día
elimina el ruido de muestreo y no cuesta nada más que CPU. Eso haría la media diaria de
sentimiento un estimador mucho más preciso del mismo constructo.

**La falta de cuerpo de artículo no se puede reparar.** Los payloads crudos de tech y biotech
contienen exactamente tres campos —`date`, `link`, `title`— y **cero cuerpos**, en el 100% de las
410.000 notas. No se descargaron nunca. Reconstruirlos exige volver a pedirlos a EODHD, que hoy
devuelve 401 porque la suscripción está dada de baja. Sin eso, `body_mean`, `body_std`,
`pos−neg ratio` y `abs_body` no existen fuera de energía y **no hay forma de llevar el bloque
completo al universo donde el test tiene potencia**.

Dicho de otro modo: con los datos en disco, el nivel 2 del veredicto **no se puede cerrar**.
Se puede estrechar —quitando el cap de muestreo— pero la pregunta de si el cuerpo del artículo
aporta algo queda abierta y así hay que declararla, en vez de prometer un experimento que no se
puede correr.

> Corrección registrada: una versión anterior de esta sección afirmaba que cerrar el nivel 2
> "no requiere datos nuevos". Era falso, y se comprobó inspeccionando los payloads crudos
> después de escribirlo.

## 10. Lo que esta fase **no** establece

- **No** dice que las noticias sean irrelevantes para los mercados. Dice que esta señal, así
  construida, no mejora este pronóstico por encima de este baseline y de este umbral.
- **No** cubre financials, que no tiene bloque FinBERT (EODHD devuelve 401; suscripción dada de
  baja). Queda en la tabla sólo para los modelos sin texto, y por eso los universos de decisión
  son 3 y no 4.
- **No** tiene potencia uniforme, como detalla §9.
- **No** descarta otras construcciones de features de texto, otros horizontes, otros modelos de
  lenguaje, ni datos intradiarios.
- **No** usa el R² para decidir, y §8 explica por qué: en T1 el techo alcanzable es de 1,5% a
  14,8% según el activo y depende de su curtosis, así que el R² no es comparable entre universos.

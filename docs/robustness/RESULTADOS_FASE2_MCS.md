# Resultados — Fase 2: Model Confidence Set

> **Descriptivo. No entra en ninguna regla de decisión.** La decisión de la Fase 1 está tomada y
> registrada en [`RESULTADOS_FASE1.md`](RESULTADOS_FASE1.md); esto la ilumina desde otro ángulo,
> no la revisa.
>
> Código: [`src/robustness/mcs.py`](../../src/robustness/mcs.py) · Datos:
> [`data/phase2_mcs.csv`](data/phase2_mcs.csv) · Reproducir: `python -m src.robustness.mcs`

## Qué pregunta responde, y en qué se diferencia de la Fase 1

El MCS (Hansen, Lunde y Nason, 2011) **no elige un ganador**: devuelve el conjunto de modelos que
no se pueden distinguir del mejor con una confianza dada. Un conjunto grande significa que los
datos no alcanzan para separarlos; uno chico, que sí.

La pregunta primaria de la Fase 1 era **anidada**: ¿`har_log_fb` mejora a su propio baseline
`har_log`? La del MCS es **de conjunto**: ¿`har_log_fb` está entre los indistinguibles del mejor
modelo de la grilla? Son preguntas distintas y pueden responderse distinto, porque un modelo
puede no mejorar a su baseline anidado y aun así estar en el conjunto (si nadie es claramente
mejor), o mejorar a su baseline y quedar fuera (si un tercer modelo los supera a los dos).

## Especificación

| | |
|---|---|
| Pérdida | QLIKE = `ln(h) + s/h`, promediada **por fecha entre activos** antes del bootstrap |
| Modelos | sólo los **elegibles para QLIKE** en cada celda (§11.4: cero pronósticos de varianza no positivos sobre el crudo) |
| Regla de eliminación | `T_max` de HLN |
| Bootstrap | **bloques móviles** sobre fechas, bloque de 10 días, B = 1.000, semilla fija |
| Confianza | **90%** (consistente con los IC de la Fase 1); se reporta además el conjunto al 95% |

Dos decisiones que afectan la validez y quedan declaradas: el promedio por fecha evita contar la
correlación transversal entre activos del mismo día como información independiente, y el bootstrap
de bloques evita subestimar la varianza en T2, donde el target solapa 4 días. Los índices se
sortean una vez por celda y se reusan en todas las rondas de eliminación, como es estándar.

Filtrar por elegibilidad no es cosmético: el MCS compara a todos contra todos, así que un solo
modelo cuya QLIKE depende de un piso arbitrario contaminaría el conjunto entero.

## 1. El par primario dentro del MCS (T1 y T2)

| Universo | Target | Versión | `har_log` | `har_log_fb` | p MCS `har_log` | p MCS `har_log_fb` |
|---|---|---|---|---|---|---|
| tech | T1 | con | dentro | dentro | 0,148 | 0,148 |
| tech | T1 | sin | dentro | dentro | 0,144 | 0,144 |
| tech | T2 | con | dentro | dentro | 0,241 | 0,241 |
| tech | T2 | sin | dentro | dentro | 0,223 | 0,223 |
| biotech | T1 | con | dentro | dentro | 0,386 | 0,386 |
| biotech | T1 | sin | dentro | dentro | 0,419 | 0,419 |
| biotech | T2 | con | dentro | dentro | 0,166 | 0,166 |
| biotech | T2 | sin | dentro | dentro | 0,232 | 0,232 |
| energía | T1 | con | dentro | **FUERA** | 0,100 | **0,062** |
| energía | T1 | sin | dentro | **FUERA** | 0,107 | **0,075** |
| energía | T2 | con | dentro | dentro | 0,311 | 0,311 |
| energía | T2 | sin | dentro | dentro | 0,392 | 0,392 |

Dos lecturas, y la segunda limita a la primera:

**En energía T1, `har_log_fb` queda fuera del conjunto mientras su propio baseline queda dentro.**
Es la forma más fuerte que puede tomar el resultado negativo: no es que FinBERT no agregue, es que
agregarlo empeora el modelo lo suficiente para excluirlo del conjunto de los indistinguibles del
mejor, mientras el modelo sin FinBERT sobrevive. Coincide en las dos versiones de rancios.

**Pero esa exclusión es frágil y no hay que venderla.** Los p-valores son 0,062 y 0,075: **al 95%
los dos modelos quedan dentro**. Es un resultado al 10% de significación, apenas por debajo del
corte. Se reporta como lo que es.

**En las otras ocho celdas los p-valores son idénticos** (0,144 a 0,419), lo que significa algo
preciso: el procedimiento **nunca llegó a separarlos**. Eliminó otros modelos y estos dos
sobrevivieron juntos hasta el final. FinBERT está en el conjunto no porque aporte, sino porque es
indistinguible de su propio baseline.

## 2. Hallazgo colateral: gana el GARCH(1,1)

**GARCH(1,1) está en el MCS al 90% en 21 de 24 celdas**, y es el de menor QLIKE en casi todas.
Queda fuera sólo en financials, y marginalmente (p = 0,049, 0,081 y 0,096). En dos celdas el
conjunto es un **singleton**:

| Celda | MCS al 90% | p de los eliminados |
|---|---|---|
| energía T0 con_rancios | **{garch}** | 0,067 |
| energía T0 sin_rancios | **{garch}** | 0,040 |
| financials T2 con_rancios | **{har_log_vol}** | garch 0,096, har_log 0,096 |
| financials T0 (ambas) | **{m3, combo}** | garch 0,049 / 0,081 |

Esto no estaba buscado y conviene decirlo sin adornos: **el modelo de volatilidad más viejo y
simple del repertorio le gana en QLIKE a toda la familia HAR y al modelo publicado.** Tres
precisiones para que no se sobreinterprete:

- Los singletons son frágiles por la misma razón que la exclusión de energía T1: p-valores de
  0,040 a 0,096, todos cerca del corte. Al 95% ninguno es singleton.
- El GARCH tiene una ventaja estructural para QLIKE que la familia HAR no tiene: produce
  directamente una **varianza condicional**, positiva por construcción y calibrada por máxima
  verosimilitud gaussiana, que es casi la pérdida que se está midiendo. QLIKE lo favorece por
  construcción, y por eso no concluyo "el GARCH pronostica mejor" sino "el GARCH pierde menos
  QLIKE".
- Nada de esto cambia la pregunta de FinBERT. El baseline relevante para la comparación primaria
  sigue siendo el modelo anidado, no el mejor de la grilla.

## 3. Qué modelos se eliminan siempre

`rw`, `ma5` y los modelos en niveles (`har`, `har_fb`, `har_fb_mi`, `har_vol`) se eliminan en
prácticamente todas las celdas en las que son elegibles, con p < 0,01 en la mayoría. Dicho de
otro modo: cuando los niveles sí producen pronósticos positivos y por lo tanto pueden competir,
igual pierden. Es coherencia entre la Fase 1 y la Fase 2, no evidencia nueva.

## 4. Lo que el MCS no dice

- **No** es un test de la hipótesis de la Fase 1, y no la reemplaza. La decisión pre-registrada
  es la comparación anidada con TOST contra el umbral de 0,0044.
- **No** corrige la limitación principal de §9 de la Fase 1. En tech y biotech, donde FinBERT
  entra al conjunto por indistinguibilidad, el tratamiento sigue siendo una feature sobre 8
  títulos muestreados por ticker-día.
- **No** se ejecuta sobre modelos inelegibles, así que no hay un ranking completo de los 13
  modelos: hay uno de los que podían competir en QLIKE en cada celda.

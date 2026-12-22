# TPU Precision Research Lab

> **Nombre histórico del directorio:** `trillium-research-lab`  
> **Experimento realmente ejecutado:** comparación FP32 vs BF16 en una TPU Google Cloud **v5e Spot**, configuración `v5litepod-1`.  
> **Importante:** el plan inicial contemplaba TPU v6e (Trillium), pero esa arquitectura no llegó a aprovisionarse. Los resultados de este documento corresponden exclusivamente a la TPU v5e utilizada en la ejecución real. No deben presentarse como resultados de TPU v6e.

Un microbenchmark reproducible con JAX y Flax que entrena y evalúa un Transformer Encoder pequeño en dos modos de cómputo: FP32 y BF16. El objetivo es medir tiempo de compilación/calentamiento, tiempo de entrenamiento, throughput y métricas de clasificación en una única TPU.

---

## 1. Resumen ejecutivo

El experimento completo terminó correctamente en el backend TPU para ambas configuraciones de precisión.

| Elemento | Resultado |
|---|---|
| Plataforma | Google Cloud TPU VM |
| Generación realmente utilizada | TPU v5e |
| Tipo de acelerador | `v5litepod-1` |
| Recurso | `research-v5e-spot-dallas` |
| Zona | `us-south1-a` |
| Scheduling | Spot |
| Dispositivos JAX detectados | 1 |
| Framework | JAX 0.6.2 + Flax 0.10.2 |
| Modos comparados | FP32 y BF16 |
| Pasos medidos por modo | 60 |
| Accuracy en el conjunto sintético de evaluación | 1.000 para ambos modos |
| F1 en el conjunto sintético de evaluación | 1.000 para ambos modos |

### Hallazgo principal observado

En esta única ejecución, FP32 obtuvo **22,696.09 muestras/s** y BF16 **21,342.36 muestras/s**. Por tanto, BF16 registró aproximadamente **5.96 % menos throughput** que FP32 en esta configuración concreta. El tiempo por paso de BF16 fue aproximadamente **6.34 % mayor**.

Ambas precisiones obtuvieron las mismas métricas de clasificación en el conjunto sintético: accuracy, precision, recall y F1 iguales a 1.000. Esto no demuestra equivalencia general entre precisiones: se trata de una sola ejecución por modo, con un modelo pequeño y una tarea sintética deliberadamente sencilla.

---

## 2. Objetivo y pregunta de investigación

**Pregunta:** ¿Cómo afecta la precisión de cómputo (FP32 frente a BF16) al throughput y a la calidad de validación de un pequeño Transformer Encoder en un único dispositivo TPU v5e?

### Hipótesis iniciales

1. BF16 podría aumentar el throughput frente a FP32 en una TPU.
2. BF16 podría producir pequeñas diferencias en las métricas de evaluación respecto a FP32.
3. En benchmarks cortos, la compilación XLA y el calentamiento pueden representar una fracción importante del tiempo total y deben reportarse por separado.

Estas hipótesis no son resultados garantizados. La ejecución observada no confirmó una mejora de throughput de BF16.

### Alcance

Este trabajo es un **microbenchmark de hardware y precisión**, no una evaluación de comprensión de lenguaje natural, no un benchmark de un LLM, y no una prueba de rendimiento de producción.

---

## 3. Historial de hardware: objetivo inicial y hardware real

El plan original apuntaba a TPU v6e/Trillium. Los intentos de aprovisionamiento encontraron limitaciones de cuota, permisos o capacidad física en las zonas probadas. Un intento posterior con TPU v5e Spot en `us-central1-a` también falló por falta de capacidad.

La instancia que finalmente se creó con éxito fue:

| Propiedad | Valor observado |
|---|---|
| Nombre | `research-v5e-spot-dallas` |
| Generación | TPU v5e |
| Tipo | `v5litepod-1` |
| Zona | `us-south1-a` |
| Runtime | `v2-alpha-tpuv5-lite` |
| Spot | `true` |
| Estado confirmado | `READY` |
| Backend JAX | `tpu` |
| Dispositivo JAX | `TPU_0(process=0,(0,0,0,0))` |

**Regla de atribución:** `preflight.txt` y parte de la documentación inicial contienen referencias históricas a v6e, CT6E y `southamerica-west1`. Esos datos documentan el plan y los intentos iniciales; no describen el hardware que produjo los resultados FP32/BF16 de este informe.

---

## 4. Entorno de software

Versiones verificadas en la TPU VM:

| Componente | Versión observada |
|---|---:|
| Sistema operativo | Ubuntu 22.04.5 LTS |
| Kernel | `6.8.0-1077-gcp` |
| Arquitectura de host | x86_64 |
| Python | 3.10.12 |
| pip | 26.3.1 |
| JAX | 0.6.2 |
| JAXLIB | 0.6.2 |
| Flax | 0.10.2 |
| Optax | 0.2.4 |
| NumPy | 2.2.6 |

El entorno Python aislado utilizado fue `~/venvs/trillium-tpu`.

La instalación de Flax y Optax se realizó fijando las versiones y manteniendo JAX/JAXLIB en 0.6.2. La comprobación `python -m pip check` terminó con `No broken requirements found`.

### Validación del dispositivo

La prueba JAX devolvió:

```text
JAX: 0.6.2
Dispositivos: [TpuDevice(id=0, process_index=0, coords=(0,0,0), core_on_chip=0)]
Cantidad total: 1
Dispositivos locales: 1
Prueba matemática: 30
Dispositivo de ejecución: TPU_0(process=0,(0,0,0,0))
```

También se validó el backend antes del benchmark:

```text
Backend: tpu
Devices: ['TPU_0(process=0,(0,0,0,0))']
```

El script detiene el experimento si JAX no selecciona el backend TPU, salvo que se active expresamente `--allow-non-tpu` para una ejecución de control.

---

## 5. Arquitectura del modelo

El modelo implementa un Transformer Encoder pequeño con dos bloques. Cada bloque utiliza atención multi-cabeza, conexiones residuales, normalización y una red feed-forward.

### Diagrama de arquitectura

```mermaid
flowchart TD
    A[Token IDs<br/>batch × 64] --> B[Token Embedding<br/>vocabulario 128<br/>dimensión 128]
    P[Embedding posicional aprendido<br/>1 × 64 × 128] --> C[ Suma de embeddings ]
    B --> C
    C --> D[Encoder Block 1]
    D --> E[Encoder Block 2]
    E --> F[Mean Pooling<br/>sobre longitud 64]
    F --> G[LayerNorm FP32]
    G --> H[Dense 2 clases<br/>salida FP32]
    H --> I[Logits de clasificación]
```

### Diagrama interno de cada bloque Encoder

```mermaid
flowchart TD
    X[Entrada x] --> N1[LayerNorm]
    N1 --> ATT[Multi-Head Self-Attention<br/>4 heads · qkv 128 · salida 128]
    ATT --> R1[Residual Add con x]
    X --> R1
    R1 --> N2[LayerNorm]
    N2 --> D1[Dense 512]
    D1 --> GELU[GELU]
    GELU --> D2[Dense 128]
    D2 --> R2[Residual Add]
    R1 --> R2
    R2 --> Y[Salida del bloque]
```

### Parámetros de arquitectura

| Parámetro | Valor |
|---|---:|
| Bloques Encoder | 2 |
| Dimensión oculta (`d_model`) | 128 |
| Cabezas de atención | 4 |
| Longitud de secuencia | 64 tokens |
| Tamaño de vocabulario | 128 |
| Dimensión de la capa feed-forward | 512 |
| Clases de salida | 2 |
| Dropout de atención | 0.0 |
| Parámetros entrenables observados | 421,634 |

### Política de precisión: qué cambia y qué no

La configuración compara el `compute_dtype` FP32 frente a BF16 en las operaciones del Transformer, incluidas las capas de embedding, atención y capas Dense de los bloques.

No es correcto describir BF16 como una conversión integral de todos los parámetros y todas las operaciones a BF16:

- Los parámetros del modelo se mantienen en FP32 (`param_dtype=jnp.float32`).
- Los embeddings posicionales se almacenan como parámetros FP32 y se convierten al tipo de cómputo antes de sumarse a las representaciones.
- Las operaciones de normalización final y la capa de clasificación de salida se ejecutan en FP32.
- Los identificadores de tokens y las etiquetas son enteros.

Por tanto, el experimento compara dos políticas de **tipo de cómputo del cuerpo del Transformer**, conservando parámetros y salida en FP32.

---

## 6. Datos sintéticos y tarea

El script genera una tarea binaria sintética de detección de un token marcador.

- Los tokens ordinarios se generan en el rango `[3, vocab_size)`.
- La clase positiva contiene el token marcador `2` en una posición aleatoria.
- La clase negativa no contiene el token `2`.
- Las etiquetas se generan de forma balanceada y se mezclan.
- Los datos de entrenamiento y evaluación se generan con semillas distintas.

### Tamaños y semillas

| Elemento | Smoke test | Benchmark completo |
|---|---:|---:|
| Muestras de entrenamiento | 256 | 2,048 |
| Muestras de evaluación | 128 | 512 |
| Batch size | 16 | 32 |
| Warmup steps | 2 | 8 |
| Pasos medidos | 3 | 60 |
| Semilla de entrenamiento | 2026 | 2026 |
| Semilla de evaluación | 2027 | 2027 |
| Semilla de inicialización del modelo | 42 | 42 |
| Semilla de selección de batches | 142 | 142 |

Los batches de entrenamiento se seleccionan pseudoaleatoriamente del conjunto de entrenamiento con reemplazo. El conteo `batch_size × measured_steps` indica muestras procesadas en los pasos medidos, no un número garantizado de ejemplos únicos.

**Limitación clave:** la regla de clasificación es explícita y fácil de aprender. El 100 % de accuracy obtenido en el benchmark completo demuestra que el pipeline aprendió esta tarea sintética; no demuestra capacidad de clasificación de texto real ni generalización a problemas de producción.

---

## 7. Configuración del entrenamiento

| Parámetro | Valor |
|---|---:|
| Optimizador | AdamW (`optax.adamw`) |
| Learning rate | 0.002 |
| Weight decay | 0.0001 |
| Batch size del benchmark completo | 32 |
| Warmup steps por precisión | 8 |
| Pasos de entrenamiento medidos por precisión | 60 |
| Tamaño del conjunto de entrenamiento | 2,048 |
| Tamaño del conjunto de evaluación | 512 |
| Batch de evaluación | 64 |
| Función de pérdida | Softmax cross-entropy con etiquetas enteras |
| Métrica de clasificación | Accuracy, precision, recall, F1 y matriz de confusión |

El tiempo `warmup_and_compile_seconds` incluye el calentamiento y la compilación inicial observados en esa fase. No debe interpretarse como tiempo de compilación XLA aislado.

El tiempo `measured_training_seconds` corresponde a los 60 pasos medidos y excluye la fase de warmup. El throughput se calcula como:

`(batch_size × measured_steps) / measured_training_seconds`.

---

## 8. Diagrama del flujo experimental

```mermaid
flowchart TD
    A[Verificar TPU y backend JAX] --> B[Generar dataset sintético<br/>semillas 2026 y 2027]
    B --> C{Modo de cómputo}
    C --> D[FP32]
    C --> E[BF16]
    D --> F[Inicializar mismo modelo<br/>semilla 42]
    E --> G[Inicializar mismo modelo<br/>semilla 42]
    F --> H[Warmup + compilación<br/>8 pasos]
    G --> I[Warmup + compilación<br/>8 pasos]
    H --> J[Entrenar 60 pasos<br/>AdamW]
    I --> K[Entrenar 60 pasos<br/>AdamW]
    J --> L[Evaluar 512 ejemplos]
    K --> M[Evaluar 512 ejemplos]
    L --> N[Métricas y tiempos FP32]
    M --> O[Métricas y tiempos BF16]
    N --> P[CSV + JSON de entorno]
    O --> P
    P --> Q[Comparación y análisis]
```

---

## 9. Resultados del smoke test

El smoke test verificó que ambos modos compilaban, entrenaban y evaluaban en el backend TPU. Se ejecutó con 3 pasos medidos y tamaños reducidos. No es el resultado principal de rendimiento.

**Timestamp UTC compartido:** `2026-12-22T02:04:08.239363+00:00`.

| Métrica | FP32 | BF16 |
|---|---:|---:|
| Warmup + compilación (s) | 1.995424827 | 2.000385438 |
| Entrenamiento medido (s) | 0.004360730 | 0.004356410 |
| Segundos por paso | 0.001453577 | 0.001452137 |
| Muestras por segundo | 11,007.331342 | 11,018.246676 |
| Pérdida final | 0.631747603 | 0.631801009 |
| Parámetros | 421,634 | 421,634 |
| Accuracy | 0.500 | 0.500 |
| Precision | 0.000 | 0.000 |
| Recall | 0.000 | 0.000 |
| F1 | 0.000 | 0.000 |
| TN | 64 | 64 |
| FP | 0 | 0 |
| FN | 64 | 64 |
| TP | 0 | 0 |

En esta prueba de solo tres pasos, el modelo predijo todas las muestras como negativas. Por eso obtuvo 50 % de accuracy y F1 igual a cero. Este resultado es coherente con una prueba de humo temprana y no debe confundirse con el benchmark completo.

---

## 10. Resultados del benchmark completo

**Timestamp UTC:** `2026-12-22T02:05:20.738897+00:00`.  
**Backend:** `tpu`.  
**Dispositivos:** 1 (`TPU_0(process=0,(0,0,0,0))`).  
**Configuración:** batch 32, 8 warmup steps, 60 pasos medidos, 2,048 ejemplos de entrenamiento y 512 de evaluación.

### 10.1 Comparación principal

| Métrica | FP32 | BF16 |
|---|---:|---:|
| Warmup + compilación (s) | 2.409950768 | 2.161853598 |
| Entrenamiento medido (s) | 0.084596076 | 0.089961926 |
| Segundos por paso | 0.001409935 | 0.001499365 |
| Milisegundos por paso | 1.409935 ms | 1.499365 ms |
| Muestras por segundo | 22,696.088173 | 21,342.362101 |
| Pérdida final | 0.000276190 | 0.000279253 |
| Parámetros | 421,634 | 421,634 |
| Accuracy | 1.000 | 1.000 |
| Precision | 1.000 | 1.000 |
| Recall | 1.000 | 1.000 |
| F1 | 1.000 | 1.000 |

### 10.2 Matrices de confusión

| Conteo | FP32 | BF16 |
|---|---:|---:|
| True negatives (TN) | 256 | 256 |
| False positives (FP) | 0 | 0 |
| False negatives (FN) | 0 | 0 |
| True positives (TP) | 256 | 256 |
| Total de ejemplos evaluados | 512 | 512 |

Ambas configuraciones clasificaron correctamente los 512 ejemplos sintéticos de evaluación: 256 negativos y 256 positivos.

### 10.3 Diferencias relativas observadas

Se calcula cada diferencia relativa como `(BF16 / FP32 - 1) × 100`.

| Comparación | Diferencia BF16 respecto a FP32 | Lectura |
|---|---:|---|
| Warmup + compilación | −10.29 % | BF16 tardó menos en esta fase |
| Tiempo de entrenamiento | +6.34 % | BF16 tardó más |
| Tiempo por paso | +6.34 % | BF16 fue más lento por paso |
| Throughput | −5.96 % | BF16 procesó menos muestras/s |
| Pérdida final | +1.11 % | La pérdida BF16 fue ligeramente mayor |
| Accuracy / Precision / Recall / F1 | 0.00 puntos | Métricas iguales en ambos modos |

En esta ejecución, FP32 tuvo aproximadamente **6.34 % más throughput** que BF16. El resultado contradice la hipótesis inicial de que BF16 necesariamente mejoraría el throughput en este workload. No permite concluir que FP32 sea generalmente más rápido en TPU: puede depender del tamaño y tipo de modelo, forma de los tensores, operaciones dominantes, compilación y características de la arquitectura.

### 10.4 Interpretación técnica

1. **Corrección funcional:** ambos modos ejecutaron en TPU y completaron entrenamiento y evaluación.
2. **Calidad en la tarea sintética:** ambos obtuvieron métricas perfectas en el conjunto generado. El problema es deliberadamente simple porque la clase positiva se define por la presencia de un token marcador.
3. **Rendimiento observado:** FP32 fue más rápido en los 60 pasos medidos de esta ejecución. La diferencia observada fue de aproximadamente 6.34 % en throughput.
4. **Warmup:** BF16 tuvo un menor valor observado de warmup + compilación, pero esa fase combina compilación y pasos de calentamiento y no es una medición pura del compilador.
5. **Repetibilidad:** se hizo una ejecución completa por precisión. No hay repeticiones independientes ni intervalos de confianza; por tanto, no se puede establecer significancia estadística.

### 10.5 Visualizaciones del benchmark

Las siguientes gráficas se generan con `plot_results.py` a partir de `results/full_benchmark/benchmark_results_reconstructed.csv`. Los archivos CSV se reconstruyeron desde las salidas de consola compartidas después de que la TPU Spot dejara de estar disponible; por ello, las figuras representan fielmente los valores comunicados, pero no deben confundirse con artefactos PNG recuperados de la TPU original.

#### Throughput

![Throughput FP32 y BF16](results/plots/throughput_by_precision.png)

FP32 registró 22,696.09 muestras/s y BF16 21,342.36 muestras/s. BF16 obtuvo aproximadamente 5.96 % menos throughput respecto a FP32 en esta ejecución.

#### F1 de validación

![F1 de validación FP32 y BF16](results/plots/validation_f1_by_precision.png)

Ambos modos registraron F1 = 1.000 en el conjunto sintético de 512 ejemplos. Esta métrica no debe interpretarse como calidad en datos de lenguaje natural o producción.

#### Latencia por paso

![Latencia por paso FP32 y BF16](results/plots/step_latency_by_precision.png)

El tiempo medio por paso observado fue 1.409935 ms para FP32 y 1.499365 ms para BF16. BF16 necesitó aproximadamente 6.34 % más tiempo por paso, tomando FP32 como referencia.

#### Compilación y warmup

![Compilación y warmup FP32 y BF16](results/plots/warmup_compile_by_precision.png)

La fase combinada de warmup y compilación fue 2.409951 s para FP32 y 2.161854 s para BF16. No es una medida aislada del tiempo de compilación XLA.

Las cuatro figuras son visualizaciones descriptivas de una sola ejecución por precisión. No contienen barras de error ni representan variabilidad entre repeticiones.

---

## 11. Reproducir el experimento

### 11.1 Hardware utilizado

La TPU utilizada se creó manualmente con:

```bash
gcloud compute tpus tpu-vm create research-v5e-spot-dallas \
  --project=gdp-event-7l2ckc \
  --zone=us-south1-a \
  --accelerator-type=v5litepod-1 \
  --version=v2-alpha-tpuv5-lite \
  --spot
```

Comprobar el estado:

```bash
gcloud compute tpus tpu-vm describe research-v5e-spot-dallas \
  --project=gdp-event-7l2ckc \
  --zone=us-south1-a \
  --format="yaml(state,acceleratorType,runtimeVersion,schedulingConfig)"
```

Conectarse:

```bash
gcloud compute tpus tpu-vm ssh research-v5e-spot-dallas \
  --project=gdp-event-7l2ckc \
  --zone=us-south1-a
```

### 11.2 Entorno Python

```bash
python3 -m venv ~/venvs/trillium-tpu
source ~/venvs/trillium-tpu/bin/activate
python -m pip install --upgrade pip
python -m pip install "jax[tpu]" \
  -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
python -m pip install \
  "jax==0.6.2" \
  "jaxlib==0.6.2" \
  "flax==0.10.2" \
  "optax==0.2.4"
python -m pip check
```

### 11.3 Verificar TPU antes de entrenar

```bash
JAX_PLATFORMS=tpu python - <<'PY'
import jax
print("JAX:", jax.__version__)
print("Backend:", jax.default_backend())
print("Devices:", jax.devices())
assert jax.default_backend() == "tpu"
assert jax.device_count() >= 1
PY
```

### 11.4 Smoke test

```bash
JAX_PLATFORMS=tpu python run_benchmark.py \
  --batch-size 16 \
  --warmup-steps 2 \
  --steps 3 \
  --train-samples 256 \
  --test-samples 128
```

### 11.5 Benchmark completo

```bash
export GOOGLE_CLOUD_PROJECT="gdp-event-7l2ckc"

JAX_PLATFORMS=tpu python run_benchmark.py \
  --batch-size 32 \
  --warmup-steps 8 \
  --steps 60 \
  --train-samples 2048 \
  --test-samples 512
```

En una ejecución nueva, el script produce `results/benchmark_results.csv` y `results/environment.json`. En esta copia de recuperación, los artefactos disponibles llevan el sufijo `_reconstructed` porque se reconstruyeron desde las salidas de consola. El `plot_results.py` de esta copia está configurado para leer `results/full_benchmark/benchmark_results_reconstructed.csv`. Si se genera un nuevo benchmark sin reconstrucción, debe actualizarse la ruta de entrada del script de gráficas para apuntar al CSV recién generado.

---

## 12. Archivos y evidencias

Estructura relevante del proyecto:

```text
trillium-research-lab/
├── README.md
├── RECOVERY_NOTE.md              # procedencia y límites de la recuperación
├── requirements.txt
├── preflight.sh
├── preflight.txt                 # evidencia histórica del plan inicial v6e
├── run_benchmark.py              # campo compute_precision corregido
├── plot_results.py               # genera cuatro gráficas desde el CSV reconstruido
├── tools/
│   └── apply_precision_field_fix.py
├── configs/
│   └── experiment.json           # configuración real v5e
├── research/
│   └── methodology.md
├── src/
│   └── model.py
└── results/
    ├── benchmark_results_reconstructed.csv
    ├── environment_reconstructed.json
    ├── full_benchmark/
    │   ├── benchmark_results_reconstructed.csv
    │   └── environment_reconstructed.json
    ├── smoke_test/
    │   ├── benchmark_results_reconstructed.csv
    │   └── environment_reconstructed.json
    └── plots/
        ├── throughput_by_precision.png
        ├── validation_f1_by_precision.png
        ├── step_latency_by_precision.png
        └── warmup_compile_by_precision.png
```

### Evidencias que deben conservarse

- `results/full_benchmark/benchmark_results_reconstructed.csv`: dos filas, una por modo de cómputo, reconstruidas desde la salida del benchmark completo compartida en la conversación.
- `results/full_benchmark/environment_reconstructed.json`: metadatos reconstruidos y declarados como tales.
- `results/smoke_test/benchmark_results_reconstructed.csv` y `environment_reconstructed.json`: salida de la prueba de tres pasos, separada del benchmark completo.
- `results/plots/`: cuatro gráficas regeneradas a partir del CSV reconstruido.
- `RECOVERY_NOTE.md`: explica la pérdida de acceso a la TPU y la procedencia de los artefactos reconstruidos.
- Salida de terminal del aprovisionamiento y del comando `describe` que confirma `READY`, `v5litepod-1`, `v2-alpha-tpuv5-lite` y Spot.
- Salida de validación JAX que identifica `TPU_0`.
- Historial de Billing de Google Cloud una vez que los cargos hayan terminado de procesarse.

**Nota de integridad:** el script original registra versiones y dispositivos JAX, mientras que algunos metadatos de aprovisionamiento (nombre del recurso, zona y scheduling Spot) proceden de `gcloud describe` y deben conservarse también como evidencia del entorno. No se debe afirmar que un campo está dentro de `environment.json` hasta comprobarlo en el archivo real.

---

## 13. Seguridad de costos y limpieza

- La TPU se ejecutó con scheduling Spot y puede ser interrumpida por Google Cloud.
- El crédito promocional observado al preparar el proyecto era de USD 5.00, pero un crédito promocional **no es un límite duro de gasto**.
- `budget_usd_absolute: 5.0` es un valor de configuración/documentación; el código no aplica un bloqueo automático de gasto.
- Una alerta de presupuesto de Cloud Billing tampoco apaga automáticamente recursos.
- No se consigna aquí un costo final porque no se ha incorporado una factura o informe de Billing verificado.
- Una vez que los resultados y el código estén copiados fuera de la TPU VM, eliminar el recurso:

```bash
gcloud compute tpus tpu-vm delete research-v5e-spot-dallas \
  --project=gdp-event-7l2ckc \
  --zone=us-south1-a \
  --quiet
```

- Verificar que ya no aparezca:

```bash
gcloud compute tpus tpu-vm list \
  --project=gdp-event-7l2ckc \
  --zone=us-south1-a
```

La eliminación de la TPU VM no sustituye la revisión de Billing. Es necesario revisar el consumo real cuando Google Cloud publique los cargos correspondientes.

---

## 14. Limitaciones y trabajo futuro

### Limitaciones

1. Una única TPU v5e y un único dispositivo JAX.
2. Una ejecución completa por precisión; no se midió variabilidad entre repeticiones.
3. Modelo pequeño con 421,634 parámetros.
4. Dataset completamente sintético y una regla de clasificación sencilla.
5. Los tiempos son específicos de esta versión de JAX/JAXLIB, Flax, Optax, runtime TPU y configuración.
6. La comparación no es una evaluación de BF16 frente a FP32 en todas las operaciones, porque parámetros, normalización final y salida permanecen en FP32.
7. No se ha verificado ni incluido el costo final de Billing.

### Mejoras recomendadas

- Ejecutar al menos 5 repeticiones independientes por precisión y reportar media, desviación estándar y rango.
- Alternar el orden FP32/BF16 entre repeticiones para reducir sesgos por calentamiento o estado del entorno.
- Aumentar el número de pasos medidos y registrar distribución de tiempos por paso, no solo el promedio.
- Probar varios tamaños de batch y modelos para identificar cuándo BF16 puede ofrecer ventajas.
- Incorporar un dataset menos trivial y separado de la tarea de marcador si se desea estudiar calidad predictiva.
- Conservar los logs crudos, CSV, JSON, versiones, configuración y evidencia de hardware para cada repetición.
- Generar y versionar las gráficas a partir del CSV sin alterar los datos originales.

---

## 15. Conclusión

Se aprovisionó y utilizó correctamente una TPU v5e Spot (`v5litepod-1`) en `us-south1-a`. JAX 0.6.2 detectó un dispositivo TPU y ejecutó operaciones sobre él. El Transformer Encoder de 421,634 parámetros completó el entrenamiento y la evaluación con FP32 y BF16.

En la única ejecución completa observada, FP32 alcanzó 22,696.09 muestras/s frente a 21,342.36 muestras/s para BF16, con métricas idénticas en el conjunto sintético. BF16 quedó aproximadamente 5.96 % por debajo de FP32 en throughput, usando FP32 como referencia (equivalentemente, FP32 fue aproximadamente 6.34 % superior a BF16, usando BF16 como referencia). Hacen falta repeticiones independientes y un workload más representativo antes de extraer conclusiones generales.

**Conclusión responsable:** el pipeline de comparación FP32/BF16 está operativo sobre TPU v5e y produjo resultados medibles. Los resultados describen este experimento concreto; no prueban que FP32 sea universalmente más rápido, ni que el modelo tenga calidad de producción, ni representan rendimiento de TPU v6e/Trillium.

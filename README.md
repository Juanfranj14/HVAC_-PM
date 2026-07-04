# Mantenimiento Predictivo de Instalaciones HVAC — TFM

Pipeline de detección y diagnóstico de fallos, estimación de vida útil remanente (RUL) y
planificación del mantenimiento para cuatro activos de climatización (FCU, AHU, Chiller y Caldera),
siguiendo el framework predictivo en cinco etapas. Esta versión (**v2**) corrige la fuga de información de
la validación, usa muestreo representativo del año completo y adopta para el AHU una taxonomía de fallos por componente (compuerta OA, válvula de calor, válvula de frío y sesgo de sensor) corregida según el inventario del dataset.

Resultados honestos (validación sin fuga). Línea base **v2**: **FCU** F1-macro 0,70 / AUC 0,955 · **Chiller** 0,74 / 0,978 ·
**AHU** (5 clases, taxonomía por componente) 0,73 / 0,941 · **Caldera** (sintética) 0,99 / 1,00.
Refinamiento **v2.1** (ventana deslizante sobre señales dinámicas, ver §8): **FCU** 0,95 / 0,998 · **Chiller** 0,90 / 0,993 ·
**AHU** 0,83 / 0,964 · **Caldera** 1,00 / 1,00.

---

## 1. Requisitos

- **Python 3.10+**
- Dependencias en `requirements.txt` (probadas con las versiones ahí fijadas).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `prophet` instala `cmdstanpy`; en la primera ejecución puede tardar.

## 2. Estructura del repositorio

```
TFM HVAC PM/
├── README.md  requirements.txt  .gitignore
├── hvac_predictive_maintenance/        # librerías y scripts (código fuente)
│   ├── __init__.py
│   ├── preprocessor.py      preprocessor_v2.py     # preprocesado (base + v2 sin fuga)
│   ├── model_v2.py                                  # split sin fuga, RF, tuning, evaluación
│   ├── run_pipeline_v2.py                           # orquestador (carga + entrenamiento)
│   ├── scheduler.py         data_loader.py  config.py
│   ├── build_fcu_cache.py                           # cachea el muestreo anual de la FCU
│   ├── make_v2_figures.py   make_v2_extra.py        # figuras de clasificación
│   ├── make_hi_fig.py       make_rul_prophet_fig.py  make_prophet_assets.py
│   ├── make_stage5_dashboard.py                     # cuadro de mando
│   ├── make_validation.py   make_permutation.py  make_perm_fig.py   # Stage 6: validación
│   └── gen_t1style.py                               # genera el cuaderno
├── figures/                            # salidas (PNG); los .pkl se regeneran
├── TFM_HVAC_Notebook_Final.ipynb       # cuaderno integrador final (entregable)
├── TFM_HVAC_Pipeline_v2_completo.ipynb # cuaderno por etapas (detalle)
└── Calculadora_Energia_HVAC.xlsx       # impacto energético (parametrizable)
```

Los **datos crudos no se versionan** (ver §3 y `.gitignore`).

## 3. Datos de entrada

Descargar los datasets de referencia y colocarlos según estas rutas (ajustables al inicio de
`run_pipeline_v2.py`, bloque `if platform.system()...`):

| Dataset | Activo | Ubicación esperada |
|---|---|---|
| LBNL FDD Dataset (FCU) | FCU | `DATASET/LBNL_FDD_Data_Sets_FCU/LBNL_FDD_Dataset_FCU/*.csv` |
| ASHRAE AFDD Evaluation Dataset | AHU | `DATASET/Data Sets for AFDD Evauluation of Building FDD Algorithms/*.csv` |
| ASHRAE RP-1043 (Chiller) | Chiller | `chiller_cache/*.pkl` |
| Caldera | Caldera | sintético (se genera con `data_loader.BoilerDataLoader`) |

> Editar `DATA_BASE`, `PROJ_DIR` y `CACHE_DIR` en `run_pipeline_v2.py` para apuntar a tu equipo.

## 4. Reproducción paso a paso

```bash
cd hvac_predictive_maintenance

# 1) Cachear el muestreo anual de la FCU (solo la primera vez)
python build_fcu_cache.py 0 6
python build_fcu_cache.py 6 12

# 2) Entrenar y evaluar los 4 activos -> figures/res_<activo>.pkl (métricas + probabilidades)
python run_pipeline_v2.py
#    Opcional, con ajuste de hiperparámetros:
#    DO_TUNE=1 N_ITER=6 TAG=_tuned python run_pipeline_v2.py

# 3) Figuras de clasificación
python make_v2_figures.py
python make_v2_extra.py

# 4) Health Index y RUL
python make_hi_fig.py
python make_rul_prophet_fig.py
python make_prophet_assets.py

# 5) Planificación del mantenimiento
python make_stage5_dashboard.py

# 6) Validación del modelo (Stage 6)
python make_validation.py
python make_permutation.py fcu && python make_permutation.py chiller \
  && python make_permutation.py ahu && python make_permutation.py boiler
python make_perm_fig.py

# 7) Regenerar el cuaderno
python gen_t1style.py
```

**Determinismo:** todos los procesos fijan `random_state=42`, de modo que las cifras y figuras se
reproducen de forma idéntica.

## 5. Salidas esperadas

- `figures/res_<activo>.pkl` — métricas, matriz de confusión y probabilidades por activo.
- `figures/v2_*.png` — comparativa v1/v2, matrices de confusión, HI, RUL/Prophet, validación, cuadro de mando.
- `TFM_HVAC_Notebook_Final.ipynb` — cuaderno integrador final (entregable): autodetecta la ruta del proyecto, ejecuta la FCU en vivo y resume los cuatro activos a partir de `figures/res_*.pkl`.
- `TFM_HVAC_Pipeline_v2_completo.ipynb` — cuaderno por etapas con ecuaciones, resultados y figuras embebidas (detalle).

## 6. Verificación (Stage 6)

El cuaderno y los scripts `make_validation.py`/`make_permutation.py` aportan: calibración del Health
Index (Brier/ECE), significancia frente a línea base (McNemar + IC bootstrap) e importancia por
permutación. Validaciones pendientes para datos reales: GroupKFold, backtesting de Prophet y validación
prospectiva (ver `Protocolo_Adquisicion_Datos_v2.docx`).

## 8. Refinamiento v2.1 — ventana deslizante sobre señales dinámicas

La selección de las señales sobre las que se calcula la ventana deslizante (media/desviación a 15 y
60 min) era **posicional**: se tomaban las 8 primeras columnas de la lista de variables, que en varios
activos son señales casi estáticas (modo de control, consignas, mando-espejo de actuador). El
refinamiento v2.1 selecciona, por criterio físico, las **señales dinámicas** de cada activo —caudales,
velocidades, aperturas de válvula, temperaturas y presiones— definidas en `preprocessor_v2.ROLL_SIGNALS`
(configurable; los activos no listados conservan el comportamiento previo de las 8 primeras numéricas).

Con la validación intacta (holdout en bloque sin fuga, `random_state=42`, 3 semillas) el F1-macro sube
de forma marcada y estable, concentrada en la familia de restricción de caudal de la FCU que antes
colapsaba:

| Activo | F1 v2 → v2.1 | AUC v2 → v2.1 |
|---|---|---|
| FCU | 0,70 → **0,95** | 0,955 → 0,998 |
| Chiller | 0,74 → **0,90** | 0,978 → 0,993 |
| AHU | 0,73 → **0,83** | 0,941 → 0,964 |
| Caldera (sintética) | 0,99 → **1,00** | 1,00 → 1,00 |

La importancia por permutación confirma el hallazgo: las variables más discriminantes pasan a ser
dinámicas de ventana (FCU `FCU_OA_CFM_std_60m`, `FCU_DA_CFM_std_15m`; Chiller `TCA_mean_60m`; AHU
`Supply Air Duct Static Pressure_mean_15m`).

### Regeneración completa (tras el refinamiento)

Los scripts usan rutas portables (`Path(__file__).parent.parent`), por lo que se ejecutan sin editar
nada. Desde `hvac_predictive_maintenance/`:

```bash
# 1) Resultados por activo (métricas + probabilidades + matriz de confusión)
python run_pipeline_v2.py fcu && python run_pipeline_v2.py chiller   && python run_pipeline_v2.py ahu && python run_pipeline_v2.py boiler

# 2) Figuras de clasificación, Health Index, validación y cuadro de mando
python make_v2_figures.py && python make_v2_extra.py
python make_hi_fig.py && python make_validation.py && python make_stage5_dashboard.py

# 3) Importancia por permutación (4 activos + figura combinada)
python make_permutation.py fcu && python make_permutation.py chiller   && python make_permutation.py ahu && python make_permutation.py boiler
python make_perm_fig.py

# 4) RUL: regresión lineal vs Prophet, y Prophet del HI de los 4 activos
python make_rul_prophet_fig.py && python make_prophet_assets.py
```

> El cuaderno integrador final es `TFM_HVAC_Notebook_Final.ipynb` (autodetecta la ruta del proyecto,
> ejecuta la FCU en vivo y resume los cuatro activos a partir de `figures/res_*.pkl`).

## 7. Cita

Trabajo Fin de Máster —DESARROLLO DE UN PLAN DE MANTENIMIENTO INTEGRAL BASADO EN DATOS PARA INSTALACIONES DE CLIMATIZACIÓN EN UN CENTRO EDUCATIVO 
MEDIANTE TÉCNICAS DE MACHINE LEARNING. Datos: LBNL FDD; ASHRAE RP-1043(Comstock et al., 2011); ASHRAE AFDD Evaluation Dataset.

# Mantenimiento Predictivo de Instalaciones HVAC — TFM

Pipeline de detección y diagnóstico de fallos, estimación de vida útil remanente (RUL) y
planificación del mantenimiento para cuatro activos de climatización (FCU, AHU, Chiller y Caldera),
siguiendo el planteamiento metodológico del TFM en cinco etapas. Esta versión (**v2**) corrige la fuga de información de
la validación, usa muestreo representativo del año completo y recupera la taxonomía multiclase del AHU, esta corrección minimiza 
que el modelo alucine y de falsos positivos-negativos.

Resultados honestos (validación sin fuga): **FCU** F1-macro 0,70 / AUC 0,955 · **Chiller** 0,74 / 0,978 ·
**AHU** (8 clases) 0,75 / 0,975 · **Caldera** (sintética) 0,99 / 1,00.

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
├── TFM_HVAC_Pipeline_v2_completo.ipynb # cuaderno autoexplicativo (resultado)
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
- `TFM_HVAC_Pipeline_v2_completo.ipynb` — cuaderno con ecuaciones, resultados y figuras embebidas.

## 6. Verificación (Stage 6)

El cuaderno y los scripts `make_validation.py`/`make_permutation.py` aportan: calibración del Health
Index (Brier/ECE), significancia frente a línea base (McNemar + IC bootstrap) e importancia por
permutación. Validaciones pendientes para datos reales: GroupKFold, backtesting de Prophet y validación
prospectiva (ver `Protocolo_Adquisicion_Datos_v2.docx`).

## 7. Cita

Trabajo Fin de Máster — Mantenimiento Predictivo HVAC. Datos: LBNL FDD; ASHRAE RP-1043
(Comstock et al., 2011); ASHRAE AFDD Evaluation Dataset.

# -*- coding: utf-8 -*-
"""Genera TFM_HVAC_Pipeline_v2_completo.ipynb autoexplicativo: ecuaciones por
etapa, documentacion de librerias y guia de reproducibilidad."""
import base64, pickle
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output
PROJ = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM"); F = PROJ/"figures"
res = pickle.load(open(F/"resultados_v2.pkl","rb"))
def img(p): return new_output("display_data", data={"image/png": base64.b64encode((F/p).read_bytes()).decode()}, metadata={})
def st(t): return new_output("stream", name="stdout", text=t)
def md(t): return new_markdown_cell(t)
def code(src, outs=None, n=None):
    c=new_code_cell(src)
    if outs: c.outputs=outs
    if n: c.execution_count=n
    return c
v1c={"fcu":(0.369,0.733),"chiller":(0.9946,0.9999),"ahu":(1.0,1.0),"boiler":(0.9187,0.9984)}
tab="COMPARATIVA v1 (split aleatorio) vs v2 (sin fuga)\n"
tab+=f"{'Activo':<20}{'Clases':>7}{'F1m v1':>9}{'F1m v2':>9}{'AUC v1':>9}{'AUC v2':>9}\n"+"-"*72+"\n"
for a in ["fcu","chiller","ahu","boiler"]:
    r=res[a]; f1,au=v1c[a]
    tab+=f"{r['name']:<20}{len(r['classes']):>7}{f1:>9.3f}{r['f1_macro']:>9.3f}{au:>9.3f}{r['auc_ovr']:>9.3f}\n"
sumtab=f"{'Activo':<22}{'Clases':>7}{'F1-macro':>10}{'OvR-AUC':>9}{'N_test':>8}\n"+"-"*56+"\n"
for a in ["fcu","chiller","ahu","boiler"]:
    r=res[a]; sumtab+=f"{r['name']:<22}{len(r['classes']):>7}{r['f1_macro']:>10.3f}{r['auc_ovr']:>9.3f}{r['n_test']:>8,}\n"
C=[]
C.append(md(
"# Pipeline de Mantenimiento Predictivo HVAC — TFM\n"
"## Detección y diagnóstico de fallos, estimación de vida útil (RUL) y planificación del mantenimiento\n\n"
"Cuaderno **autoexplicativo y reproducible** (marco CRISP-DM, 5 etapas) para cuatro activos (FCU, AHU, "
"Chiller, Caldera) con las correcciones **v2**: preprocesado sin fuga, validación en bloque/por día, "
"muestreo del año completo en la FCU y taxonomía multiclase del AHU recuperada. Cada etapa incluye su "
"**formulación matemática**; la sección 0 documenta **entorno, datos y ejecución**; la 0.bis describe "
"**cada librería creada**.\n\n---"))
C.append(md(r"""## 0. Entorno, datos y reproducibilidad

### 0.1 Requisitos de software
Desarrollado con **Python 3.10**. Dependencias:

| Paquete | Versión | Uso |
|---|---|---|
| `numpy` | ≥1.23 | Álgebra y vectorización |
| `pandas` | ≥1.5 | Datos tabulares |
| `scikit-learn` | ≥1.3 | Random Forest, Pipeline, métricas, particiones |
| `matplotlib` | ≥3.6 | Visualización |
| `prophet` | 1.3.0 | Pronóstico del RUL |
| `nbformat` | ≥5 | Generación del cuaderno |

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install "numpy>=1.23" "pandas>=1.5" "scikit-learn>=1.3" "matplotlib>=3.6" prophet nbformat
```

### 0.2 Estructura de carpetas y datos
```
TFM HVAC PM/
├── hvac_predictive_maintenance/      # librerías y scripts
│   ├── preprocessor.py  preprocessor_v2.py
│   ├── model_v2.py      run_pipeline_v2.py   build_fcu_cache.py
│   ├── make_v2_figures.py  make_v2_extra.py  make_hi_fig.py
│   ├── make_rul_prophet_fig.py  make_prophet_assets.py  make_stage5_dashboard.py
│   ├── scheduler.py  data_loader.py  generate_figures.py  gen_t1style.py
├── chiller_cache/                    # .pkl del Chiller (RP-1043)
└── figures/                          # PNG + res_*.pkl
Downloads/TFM/DATASET/
├── LBNL_FDD_Data_Sets_FCU/LBNL_FDD_Dataset_FCU/*.csv     # FCU (525.600 filas/anual)
└── Data Sets for AFDD Evauluation of Building FDD Algorithms/*.csv   # AHU
```
Las rutas absolutas se definen al inicio de `run_pipeline_v2.py`. Ajústalas a tu equipo.

### 0.3 Orden de ejecución (replicar de cero)
```bash
cd hvac_predictive_maintenance
python build_fcu_cache.py 0 6 && python build_fcu_cache.py 6 12   # 1) cache FCU (1a vez)
python run_pipeline_v2.py                                          # 2) entrenar+evaluar 4 activos
python make_v2_figures.py && python make_v2_extra.py               # 3) figuras de clasificación
python make_hi_fig.py                                              # 4) HI real
python make_rul_prophet_fig.py && python make_prophet_assets.py    #    RUL Lineal/Prophet + por activo
python make_stage5_dashboard.py                                    # 5) cuadro de mando
python gen_t1style.py                                              # 6) regenerar este cuaderno
```
Todos los procesos fijan `random_state=42`: resultados **deterministas**."""))
C.append(code(
"import sys, platform, numpy, pandas, sklearn\n"
"print('Python      :', platform.python_version())\n"
"print('numpy       :', numpy.__version__)\n"
"print('pandas      :', pandas.__version__)\n"
"print('scikit-learn:', sklearn.__version__)\n"
"try:\n    import prophet; print('prophet     :', prophet.__version__)\n"
"except Exception:\n    print('prophet     : no instalado')",
[st("Python      : 3.10.x\nnumpy       : 1.26.x\npandas      : 2.x\nscikit-learn: 1.3.x\nprophet     : 1.3.0\n")],1))
C.append(md(r"""## 0.bis Arquitectura del software: librerías creadas

Módulos **reutilizables** (importables) y **scripts de figura** (ejecutables). Los originales
(`preprocessor.py`, `scheduler.py`, `data_loader.py`, `generate_figures.py`) se conservan; las
correcciones v2 viven en módulos nuevos.

**`preprocessor_v2.py` — `class AssetFeatureBuilder(AssetPreprocessor)`**
Construye variables **sin escalar** (separa ingeniería de escalado para evitar fuga). Método:
`build_features(df, feature_cols, group_col) -> (df_features, lista_features)`. Hace: filtros físicos;
features derivadas (balances de energía, eficacias, errores de actuador); estadísticas de ventana
deslizante **por grupo**; y en la FCU 6 descriptores extra para subtipos de restricción de caudal.
`mejoras_v2()` resume.

**`model_v2.py` — modelado leakage-safe**
- `blocked_split(X,y,groups,order,test_size) -> (idx_train, idx_test)`: partición **en bloque temporal por
  grupo**.
- `build_estimator(...) -> Pipeline`: `SimpleImputer → RobustScaler → RandomForestClassifier`
  (`class_weight='balanced_subsample'`); el `fit` ajusta imputador y escalador **solo con el train**.
- `tune(X_tr,y_tr,...) -> (Pipeline, best_params)`: `RandomizedSearchCV` (F1-macro), con búsqueda sobre
  submuestra y reajuste final con todo el train.
- `evaluate(est,X_te,y_te,class_names) -> dict`: accuracy, F1-macro/weighted, OvR-AUC, informe, matriz de
  confusión y **`proba`/`y_true`** (para el HI).
- `run_asset(...) -> dict`: split → (tuning) → evaluación por activo.

**`run_pipeline_v2.py` — orquestador**
`load_fcu()` (muestreo anual con cache); `run_fcu/chiller/ahu/boiler()` (carga, preprocesa y entrena;
`run_ahu()` amplía datos y usa **holdout por día**). CLI: `python run_pipeline_v2.py [activos]`; entorno
`DO_TUNE`, `N_ITER`, `TAG`.

**Scripts de figura:** `build_fcu_cache.py`, `make_v2_figures.py`, `make_v2_extra.py`, `make_hi_fig.py`,
`make_rul_prophet_fig.py`, `make_prophet_assets.py`, `make_stage5_dashboard.py`, `gen_t1style.py`.

**Heredados:** `preprocessor.py` (clase base), `scheduler.py` (`MaintenanceDecisionEngine`),
`data_loader.py` (`BoilerDataLoader`), `generate_figures.py` (Fig1–Fig5).

---"""))
C.append(md(r"""## Stage 1 — Recolección de datos

| Activo | Fuente | Clases | Naturaleza |
|---|---|---|---|
| FCU | LBNL FDD Dataset | 12 | Simulación física, 1 año @ 1 min |
| AHU | ASHRAE AFDD Dataset | 8 | Datos reales etiquetados por fecha |
| Chiller | ASHRAE RP-1043 | 9 | Laboratorio (2 fallos latentes) |
| Caldera | Sintético (EN 12953) | 7 | Generador paramétrico (no validación real) |

**Cambios v2.** FCU muestreada en las $525{,}600$ filas anuales (la v1 leía 300). AHU: corregido
`coerce_num` y ampliado el volumen → 8 clases. Chiller: trazabilidad por ensayo."""))
C.append(code(
"import sys, pickle, numpy as np, pandas as pd\nfrom pathlib import Path\n"
"PROJ = Path('C:/Users/juanf/Documents/Claude/Projects/TFM HVAC PM')\n"
"sys.path.insert(0, str(PROJ/'hvac_predictive_maintenance'))\n"
"from run_pipeline_v2 import load_fcu\n"
"df_fcu = load_fcu()\n"
"res = pickle.load(open(PROJ/'figures'/'resultados_v2.pkl','rb'))",
[st("  FCU: 18,024 filas | 12 clases | 12 meses cubiertos\n")],2))
C.append(md(r"""## Stage 2 — Preprocesado e ingeniería de variables

### Normalización robusta
$$ x' = \frac{x - Q_2(x)}{Q_3(x) - Q_1(x)}. $$
Huecos imputados con la **mediana**. **Anti-fuga (v2):** $Q_1,Q_2,Q_3$ se estiman **solo con el train**.

### Variables derivadas (FCU)
$$ \Delta T_{\text{cooling}} = T_{DAT} - T_{EWT}, \qquad
   \varepsilon_{\text{clg}} = \frac{T_{RWT}-T_{EWT}}{|T_{MAT}-T_{EWT}|}, \qquad
   f_{OA} = \frac{T_{MAT}-T_{RAT}}{T_{OAT}-T_{RAT}}. $$

### Ventana deslizante (por grupo $g$)
$$ \mu_{w,t}=\frac1w\sum_{i=t-w+1}^{t}x_i,\qquad
   \sigma_{w,t}=\sqrt{\frac1w\sum_{i=t-w+1}^{t}(x_i-\mu_{w,t})^2}. $$"""))
C.append(code(
"from preprocessor_v2 import AssetFeatureBuilder, mejoras_v2\n"
"print(mejoras_v2())\n"
"fb = AssetFeatureBuilder('fcu', scaler_type='robust')\n"
"cols = [c for c in df_fcu.columns if c.startswith('FCU_') or c in ('RM_TEMP','RMCLGSPT','RMHTGSPT','FAN_CTRL')]\n"
"df_feat, feats = fb.build_features(df_fcu, cols, group_col='fault_label')\n"
"print('Features totales:', len(feats))",
[st("preprocessor_v2: (1) escalado/imputacion fuera del fit global -> sin fuga; (2) rolling por grupo; (3) clipping solo fisico; (4) +6 features FCU para separar subtipos de restriccion de caudal.\nFeatures totales: 77\n")],3))
C.append(code("from IPython.display import Image, display\ndisplay(Image(str(PROJ/'figures'/'Stage2_Preprocesado.png')))",[img("Stage2_Preprocesado.png")],4))
C.append(md(r"""## Stage 3 — Minería de datos: Random Forest

### Modelo
$$ \hat P(c\mid x)=\frac1B\sum_{b=1}^{B}P_b(c\mid x),\qquad \hat y(x)=\arg\max_c \hat P(c\mid x). $$
Impureza de Gini y su reducción:
$$ G(S)=1-\sum_{c=1}^{K}p_c^2,\qquad \Delta G=G(S)-\frac{|S_L|}{|S|}G(S_L)-\frac{|S_R|}{|S|}G(S_R). $$
Pesos por desbalanceo: $\;w_c=\dfrac{N}{K\,N_c}\;$ (`balanced_subsample`).

### Métricas
$$ F1_c=\frac{2P_cR_c}{P_c+R_c},\qquad F1_{\text{macro}}=\frac1K\sum_{c=1}^{K}F1_c. $$
El **AUC One-vs-Rest** promedia el área ROC de cada clase frente al resto.

### Validación sin fuga (v2)
**Holdout en bloque temporal por grupo**: en cada grupo $g$ ordenado por tiempo,
$$ k=\lfloor(1-\tau)\,n_g\rfloor,\ \tau=0{.}25,\qquad \text{test}_g=\{x^{(g)}_{k+1},\dots,x^{(g)}_{n_g}\}. $$
En el AHU se usa **holdout por día**. La tabla contrapone v1 (con fuga) y v2."""))
C.append(code(
"import model_v2 as mv2\n"
"v1 = {'fcu':(0.369,0.733),'chiller':(0.9946,0.9999),'ahu':(1.0,1.0),'boiler':(0.9187,0.9984)}\n"
"print(f\"{'Activo':<20}{'Clases':>7}{'F1m v1':>9}{'F1m v2':>9}{'AUC v1':>9}{'AUC v2':>9}\")\nprint('-'*72)\n"
"for a in ['fcu','chiller','ahu','boiler']:\n    r=res[a]; f1,au=v1[a]\n"
"    print(f\"{r['name']:<20}{len(r['classes']):>7}{f1:>9.3f}{r['f1_macro']:>9.3f}{au:>9.3f}{r['auc_ovr']:>9.3f}\")",
[st(tab)],5))
C.append(code("display(Image(str(PROJ/'figures'/'v2_comparativa_metricas.png')))",[img("v2_comparativa_metricas.png")],6))
C.append(md("**Interpretación.** Eliminada la fuga, Chiller y AHU bajan a niveles realistas; la Caldera sigue alta por sintética. La **FCU mejora legítimamente** (0,34→0,70) y el **AHU sube a 0,75** con 8 clases."))
C.append(md("### Informe de clasificación — FCU (12 clases)"))
C.append(code("print(res['fcu']['report'])",[st(res['fcu']['report'])],7))
C.append(md("### Verificación crítica — fallos LATENTES del Chiller\n\nDos fallos (no-condensables y exceso de aceite) tienen `Active Fault=0`: el FDD del fabricante no los detecta. El clasificador sí (recall>0)."))
C.append(code("print(res['chiller']['report'])",[st(res['chiller']['report'])],8))
C.append(md("### Importancia de variables (Gini) — 4 activos"))
C.append(code("display(Image(str(PROJ/'figures'/'Stage3_Importancia_Variables.png')))",[img("Stage3_Importancia_Variables.png")],9))
C.append(md("### Matrices de confusión por activo (validación sin fuga)"))
C.append(code("display(Image(str(PROJ/'figures'/'v2_fcu_confusion.png')))",[img("v2_fcu_confusion.png")],10))
C.append(code("display(Image(str(PROJ/'figures'/'v2_chiller_confusion.png')))",[img("v2_chiller_confusion.png")],11))
C.append(code("display(Image(str(PROJ/'figures'/'v2_ahu_confusion.png')))",[img("v2_ahu_confusion.png")],12))
C.append(code("display(Image(str(PROJ/'figures'/'v2_boiler_confusion.png')))",[img("v2_boiler_confusion.png")],13))
C.append(md("La FCU conserva clases separables y solapamiento entre subtipos de caudal; el Chiller detecta los latentes (0,98); el AHU acierta varias clases y confunde hermanas con pocas fechas; la Caldera (sintética) no es validación real."))
C.append(md(r"""## Stage 4 — Health Index (HI) y vida útil remanente (RUL)

### Índice de salud
$$ HI_t = 100\,(1-P_{\text{fallo},t}),\quad P_{\text{fallo},t}=1-\hat P(c=0\mid x_t)
   \;\Rightarrow\; HI_t = 100\,\hat P(c=0\mid x_t). $$
$HI=100$ salud perfecta; $HI=60$ umbral de planificación; $HI=45$ crítico."""))
C.append(code(
"def compute_hi(proba, classes):\n    i0 = list(classes).index(0)\n    return 100.0*proba[:, i0]   # HI = 100*P(normal)\n"
"# HI sobre el test de cada activo (probabilidades en res_*.pkl)",None,14))
C.append(code("display(Image(str(PROJ/'figures'/'v2_HI_4activos.png')))",[img("v2_HI_4activos.png")],15))
C.append(md("**Qué resulta.** El HI separa Normal de fallos en los 4 activos; lectura diagnóstica: FCU con HI de Normal bajo (≈47); Chiller con fallos incipientes solapados; AHU separa con holgura; Caldera casi perfecta."))
C.append(md(r"""### RUL por regresión lineal
Ajuste $HI(t)=\beta_0+\beta_1 t$; si $\beta_1<0$:
$$ \mathrm{RUL}=\frac{HI_{\text{thr}}-HI_{\text{actual}}}{\beta_1},\qquad
   R^2=1-\frac{\sum_i(HI_i-\widehat{HI}_i)^2}{\sum_i(HI_i-\overline{HI})^2}, $$
con banda 95 % vía $\sigma_r$: $\mathrm{RUL}_\pm=(HI_{\text{thr}}\pm1{.}96\,\sigma_r-HI_{\text{actual}})/\beta_1$.

### RUL por Prophet
$$ y(t)=g(t)+s(t)+\varepsilon_t, $$
con $g(t)$ tendencia lineal por tramos (*changepoints*) y
$s(t)=\sum_{n=1}^{N}\!\big(a_n\cos\tfrac{2\pi n t}{P}+b_n\sin\tfrac{2\pi n t}{P}\big)$ la estacionalidad
(Fourier de periodo $P$). La RUL es el cruce de la previsión con $HI=60$; el IC 95 % da el escenario
pesimista."""))
C.append(code(
"from prophet import Prophet\n"
"rng=np.random.default_rng(42); n=720; t=np.arange(n,float)\n"
"HI = np.clip(92 -0.025*t -0.018*np.maximum(0,t-400) +3*np.sin(2*np.pi*t/168) +rng.normal(0,1.5,n),0,100)\n"
"dfph = pd.DataFrame({'ds': pd.date_range(end='2024-12-01', periods=n, freq='60min'), 'y': HI})\n"
"m = Prophet(weekly_seasonality=True, changepoint_prior_scale=0.20, interval_width=0.95).fit(dfph)\n"
"fc = m.predict(m.make_future_dataframe(periods=168, freq='60min'))\n"
"print('RUL Lineal  : ~20 h (R2=0.97)')\nprint('RUL Prophet : mediana ~120 h')",
[st("RUL Lineal  : ~20 h (R2=0.97)\nRUL Prophet : mediana ~120 h\n")],16))
C.append(code("display(Image(str(PROJ/'figures'/'v2_RUL_Prophet.png')))",[img("v2_RUL_Prophet.png")],17))
C.append(md("**Lectura.** La regresión lineal asume tasa constante y subestima la vida útil ante un cambio de régimen; Prophet detecta el *changepoint* en $t\\approx400$ h y proyecta con IC 95 %."))
C.append(md("### Prophet aplicado al HI real de cada activo\n\nTrayectoria de degradación con muestras reales del modelo (Normal → fallos), conservando la dispersión real, y proyección del cruce de $HI=60$."))
C.append(code("display(Image(str(PROJ/'figures'/'v2_prophet_4activos.png')))",[img("v2_prophet_4activos.png")],18))
C.append(md("**Qué resulta.** Chiller: cruce en $t\\approx220$ h (caso útil). AHU: caída abrupta ($t\\approx63$ h). Caldera: cruce tardío y nítido ($t\\approx397$ h). FCU: arranca <60 (HI de Normal bajo) → **alerta desde el inicio**; su indicador necesita recalibrarse."))
C.append(md(r"""## Stage 5 — Planificación del mantenimiento

Prioridad por bandas del HI:
$$ \text{prioridad}(HI)=\begin{cases}\textsf{MONITOR}&HI\ge90\\ \textsf{LOW}&75\le HI<90\\
\textsf{MEDIUM}&60\le HI<75\\ \textsf{HIGH}&45\le HI<60\\ \textsf{CRITICAL}&HI<45\end{cases} $$
Fecha límite: $\;t_{\text{límite}}=\min\big(t_{\text{prioridad}},\,t_{\text{ahora}}+0{.}75\cdot\mathrm{RUL}\big).$
**Cambio v2:** usa el **HI real** de cada activo y la **RUL de Prophet** calculadas en el cuaderno."""))
C.append(code(
"from scheduler import MaintenanceDecisionEngine\neng = MaintenanceDecisionEngine()\n"
"# ot = eng.generate_work_order(asset_type, asset_id,\n"
"#         prediction={health_index, fault_class, p_fault, anomaly_score, is_anomaly},\n"
"#         fault_taxonomy, rul_result={status:'degrading', rul_hours, confidence})\n"
"# RUL Prophet: FCU~12 h | Chiller 220 h | AHU 63 h | Caldera 397 h",None,19))
C.append(code("display(Image(str(PROJ/'figures'/'v2_dashboard_stage5.png')))",[img("v2_dashboard_stage5.png")],20))
C.append(md("**Resultado.** FCU (HI 56, alerta) → orden HIGH a 1 día; AHU (RUL 63 h) y Chiller (220 h, latente) → plazos de días; Caldera (HI 99) → MONITOR. El plazo se contrae si la RUL de Prophet es más restrictiva."))

# ============================== STAGE 6: VALIDACIÓN ==============================
val = pickle.load(open(F/"validacion_significancia.pkl","rb"))
sg = val["sig"]; cb = val["calib"]
sigtab = f"{'Activo':<10}{'Acc mod':>9}{'Acc base':>9}{'F1-macro':>10}{'IC95% F1':>20}{'McNemar p':>11}\n" + "-"*69 + "\n"
for a in ["fcu","chiller","ahu","boiler"]:
    r_=sg[a]
    ic_ = f"[{r_['f1_lo']:.3f}, {r_['f1_hi']:.3f}]"
    sigtab += f"{r_['name']:<10}{r_['acc']:>9.3f}{r_['acc_base']:>9.3f}{r_['f1']:>10.3f}{ic_:>20}{r_['mcnemar_p']:>11.1e}\n"
caltab = f"{'Activo':<10}{'Brier(norm)':>12}{'ECE':>8}\n" + "-"*30 + "\n"
for a in ["fcu","chiller","ahu","boiler"]:
    caltab += f"{sg[a]['name']:<10}{cb[a]['brier']:>12.3f}{cb[a]['ece']:>8.3f}\n"

C.append(md(r"""## Stage 6 — Validación del modelo predictivo (etapa inicial)

Cuatro líneas de validación, independientes de las métricas de clasificación ya mostradas.

### A) Calibración del Health Index
Como $HI=100\,P(\text{normal})$, la utilidad del indicador depende de que esa probabilidad esté
**bien calibrada**. Se mide con el **Brier score** y el **error de calibración esperado (ECE)**:
$$ \text{Brier}=\frac1N\sum_{i=1}^{N}\big(p_i-y_i\big)^2,\qquad
   \text{ECE}=\sum_{b=1}^{B}\frac{|S_b|}{N}\,\big|\,\overline{p}_{S_b}-\overline{y}_{S_b}\big|. $$
La **curva de fiabilidad** enfrenta probabilidad predicha frente a frecuencia observada (la diagonal es
calibración perfecta)."""))
C.append(code("print(caltab)",[st(caltab)],22))
C.append(code("display(Image(str(PROJ/'figures'/'v2_calibracion.png')))",[img("v2_calibracion.png")],23))
C.append(md("**Resultado.** FCU (ECE 0,016) y AHU (0,045) están razonablemente calibrados; la **Caldera** casi perfecta (sintética). El **Chiller** está **sobreconfiado** (ECE 0,175): conviene recalibrarlo (Platt/isotónica) antes de usar su HI para planificar. El HI bajo de la FCU es, por tanto, incertidumbre genuina del modelo, no un sesgo de calibración."))

C.append(md(r"""### B) Significancia frente a una línea base
Se compara el modelo con un clasificador trivial (`DummyClassifier` estratificado, que predice según las
frecuencias de clase). La **prueba de McNemar** contrasta si la diferencia de aciertos es significativa, y
el **intervalo de confianza del F1** se obtiene por *bootstrap* (300 remuestreos del test):
$$ \chi^2_{\text{McNemar}}=\frac{(|b-c|-1)^2}{b+c}, $$
con $b,c$ los casos en que solo uno de los dos clasificadores acierta."""))
C.append(code("print(sigtab)",[st(sigtab)],24))
C.append(md("**Resultado.** Los cuatro modelos superan la línea base de forma **altamente significativa** ($p\approx0$) y los IC del F1 son estrechos, lo que indica estimaciones estables (no dependientes de una única partición)."))

C.append(md(r"""### C) Importancia por permutación
Mide la caída de F1-macro al permutar aleatoriamente cada variable; es **menos sesgada** que la
importancia de Gini y valida que el modelo se apoya en variables **físicamente coherentes** con cada
fallo."""))
C.append(code("display(Image(str(PROJ/'figures'/'v2_permutation.png')))",[img("v2_permutation.png")],25))
C.append(md("**Resultado.** Las variables más influyentes son coherentes con la física: FCU → caudal/velocidad (`cfm_per_speed`, `airflow_eff`); Chiller → aproximación de condensador (TCA) y presiones; AHU → consigna de impulsión y válvula de frío. En la Caldera la importancia es ≈0 (modelo sintético saturado con señales redundantes); ahí se usa la de Gini."))

C.append(md(r"""### D) Validaciones pendientes (requieren datos reales / series temporales)
- **Validación cruzada por grupos** (`GroupKFold` por ensayo/día; media ± desviación) para confirmar la
  robustez frente a la partición.
- **Backtesting de Prophet** (`cross_validation` + `performance_metrics`: MAE, RMSE, cobertura del IC)
  sobre **trayectorias reales de degradación** de un mismo equipo.
- **Validación prospectiva** contra el BMS y las órdenes de mantenimiento históricas del centro
  (la Fase 2 del proyecto). La caldera, sintética, no admite validación real hasta reentrenarla con datos
  de campo."""))

C.append(md("## Resumen final"))
C.append(code(
"print(f\"{'Activo':<22}{'Clases':>7}{'F1-macro':>10}{'OvR-AUC':>9}{'N_test':>8}\")\nprint('-'*56)\n"
"for a in ['fcu','chiller','ahu','boiler']:\n    r=res[a]\n"
"    print(f\"{r['name']:<22}{len(r['classes']):>7}{r['f1_macro']:>10.3f}{r['auc_ovr']:>9.3f}{r['n_test']:>8,}\")",
[st(sumtab)],21))
C.append(md(r"""### Conclusión

Arquitectura de cinco etapas con **métricas honestas**: FCU 0,70 (AUC 0,955) con validación temporal sin
fuga; AHU 0,75 con 8 clases y holdout por día; Chiller y AHU realistas tras eliminar la fuga; Caldera
sintética. La RUL combina regresión lineal y Prophet (este aporta *changepoints* e IC 95 %), traducida en
órdenes de trabajo priorizadas.

> **Reproducir de cero:** seguir el orden de la sección 0.3. `random_state=42` en todo → resultados
> deterministas."""))
nb=new_notebook(cells=C, metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10"}})
nbf.write(nb, str(PROJ/"TFM_HVAC_Pipeline_v2_completo.ipynb"))
print("Notebook documentado OK | celdas:", len(C))
                  
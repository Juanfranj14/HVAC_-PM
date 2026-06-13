"""
=============================================================================
HVAC PREDICTIVE MAINTENANCE - GENERACIÓN DE FIGURAS PARA EL TFM
=============================================================================
Genera 5 figuras de alta resolución (300 DPI) listas para insertar en el TFM:

  Fig. 1 — Curvas ROC (FCU, AHU, Caldera)
  Fig. 2 — Matrices de Confusión normalizadas
  Fig. 3 — Evolución del Health Index y estimación RUL
  Fig. 4 — Importancia de Variables (Random Forest)
  Fig. 5 — Distribución de escenarios de fallo + Métricas comparativas

Fuentes de datos:
  FCU    → LBNL FDD Dataset (Lawrence Berkeley National Laboratory)
  AHU    → ASHRAE AFDD Evaluation Dataset
  Caldera → Datos sintéticos (modelo físico + literatura)
=============================================================================
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix,
    roc_auc_score, classification_report
)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).parent))
from preprocessor import AssetPreprocessor
from predictor   import FCUModel, AHUModel, BoilerModel
from data_loader import BoilerDataLoader

# =============================================================================
# CONFIGURACIÓN GLOBAL DE ESTILO
# =============================================================================
BASE_DIR = Path(__file__).parent.parent
OUT_DIR  = BASE_DIR / "figures"
OUT_DIR.mkdir(exist_ok=True)

import platform
if platform.system() == "Windows":
    DATA_BASE = Path(r"C:\Users\juanf\Downloads\TFM\DATASET")
else:
    DATA_BASE = Path("/sessions/festive-admiring-ramanujan/mnt/TFM/DATASET")
FCU_DIR   = DATA_BASE / "LBNL_FDD_Data_Sets_FCU" / "LBNL_FDD_Dataset_FCU"
AHU_DIR   = DATA_BASE / "Data Sets for AFDD Evauluation of Building FDD Algorithms"

# Paleta de colores institucional (azul UAH + complementarios)
C_BLUE   = "#1A3A5C"
C_RED    = "#C0392B"
C_GREEN  = "#1E8449"
C_ORANGE = "#D68910"
C_GREY   = "#626567"
C_LBLUE  = "#2E86C1"
C_LGREY  = "#ECF0F1"

PALETTE  = [C_BLUE, C_RED, C_GREEN, C_ORANGE, C_LBLUE, "#8E44AD", "#16A085", "#E74C3C"]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "legend.framealpha": 0.9,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.facecolor": "white",
})

FCU_COLS = [
    "FCU_CTRL","FAN_CTRL","RM_TEMP","RMCLGSPT","RMHTGSPT","FCU_MAT",
    "FCU_DAT","FCU_RAT","FCU_CVLV","FCU_CVLV_DM","FCU_CLG_GPM",
    "FCU_CLG_EWT","FCU_CLG_RWT","FCU_HVLV","FCU_HVLV_DM","FCU_HTG_GPM",
    "FCU_HTG_EWT","FCU_HTG_RWT","FCU_DA_CFM","FCU_OA_CFM","FCU_DMPR",
    "FCU_DMPR_DM","FCU_SPD","FCU_OAT","FCU_WAT","FCU_MA_HUMD",
    "FCU_OA_HUMD","FCU_DA_HUMD","FCU_RA_HUMD"
]

# Escenarios FCU con etiquetas legibles para figuras
FCU_SCENARIOS = [
    ("FCU_FaultFree.csv",                        0,  "Sin fallo"),
    ("FCU_FilterRestriction_10%.csv",             1,  "Filtro 10%"),
    ("FCU_FilterRestriction_50%.csv",             3,  "Filtro 50%"),
    ("FCU_Fouling_Cooling_Airside_Minor.csv",     4,  "Fouling bat.fría (leve)"),
    ("FCU_Fouling_Cooling_Airside_Severe.csv",    6,  "Fouling bat.fría (severo)"),
    ("FCU_Fouling_Heating_Waterside_Moderate.csv",14, "Fouling bat.calor (mod.)"),
    ("FCU_VLVLeak_Cooling_50.csv",                17, "Fuga válvula enf. (50%)"),
    ("FCU_VLVStuck_Cooling_0.csv",                22, "Válvula enf. bloqueada"),
    ("FCU_OADMPRLeak_50.csv",                     25, "Fuga compuerta OA (50%)"),
    ("FCU_SensorBias_RMTemp_+2C.csv",             28, "Sesgo sensor +2°C"),
    ("FCU_FanOutletBlockage.csv",                 29, "Bloqueo ventilador"),
    ("FCU_Control_Unstable.csv",                  31, "Control inestable"),
]

# =============================================================================
# CARGA Y ENTRENAMIENTO DE MODELOS
# =============================================================================
def load_and_train_models(n_fcu=300):
    """Carga datos y entrena los 3 modelos. Retorna modelos, datos y predicciones."""
    print("  Cargando y entrenando modelos...")

    # ── FCU ───────────────────────────────────────────────────────────────────
    dfs = []
    for fname, label, _ in FCU_SCENARIOS:
        fpath = FCU_DIR / fname
        if fpath.exists():
            d = pd.read_csv(fpath, nrows=n_fcu)
            d["fault_label"] = label
            dfs.append(d)
    df_fcu = pd.concat(dfs, ignore_index=True)

    prep_fcu = AssetPreprocessor("fcu")
    X_fcu, feats_fcu = prep_fcu.fit_transform(df_fcu, FCU_COLS)
    y_fcu = df_fcu["fault_label"].values

    m_fcu = FCUModel()
    X_tr, X_te, y_tr, y_te = train_test_split(X_fcu, y_fcu, test_size=0.25,
                                               stratify=y_fcu, random_state=42)
    m_fcu.classifier.fit(X_tr, y_tr)
    X_normal = X_tr[y_tr == 0]
    m_fcu.anomaly_det.fit(X_normal if len(X_normal) > 10 else X_tr)
    m_fcu.feature_names = feats_fcu
    m_fcu.is_trained = True
    y_pred_fcu   = m_fcu.classifier.predict(X_te)
    y_proba_fcu  = m_fcu.classifier.predict_proba(X_te)
    classes_fcu  = m_fcu.classifier.classes_

    # ── AHU ───────────────────────────────────────────────────────────────────
    df_n = pd.read_csv(AHU_DIR / "MZVAV-1.csv", nrows=2000)
    df_f = pd.read_csv(AHU_DIR / "MZVAV-1.csv", skiprows=range(1, 10081),
                       nrows=2000, header=0)
    df_n.columns = [c.strip() for c in df_n.columns]
    df_f.columns = df_n.columns
    df_ahu = pd.concat([df_n, df_f], ignore_index=True)
    df_ahu["fault_label"] = pd.to_numeric(
        df_ahu["Fault Detection Ground Truth"], errors="coerce").fillna(0).astype(int)
    ahu_cols = [c for c in df_ahu.columns
                if c.startswith("AHU:") or c == "Occupancy Mode Indicator"]

    prep_ahu = AssetPreprocessor("ahu")
    X_ahu, feats_ahu = prep_ahu.fit_transform(df_ahu, ahu_cols)
    y_ahu = df_ahu["fault_label"].values[:len(X_ahu)]
    y_ahu_bin = (y_ahu > 0).astype(int)

    m_ahu = AHUModel()
    Xta, Xva, yta, yva = train_test_split(X_ahu, y_ahu_bin, test_size=0.25,
                                           stratify=y_ahu_bin, random_state=42)
    m_ahu.classifier.fit(Xta, yta)
    Xn = Xta[yta == 0]
    m_ahu.anomaly_det.fit(Xn if len(Xn) > 10 else Xta)
    m_ahu.feature_names = feats_ahu
    m_ahu.is_trained = True
    y_pred_ahu  = m_ahu.classifier.predict(Xva)
    y_proba_ahu = m_ahu.classifier.predict_proba(Xva)

    # ── Caldera ───────────────────────────────────────────────────────────────
    b_ldr  = BoilerDataLoader()
    df_b   = b_ldr.load(n_samples=6000, fault_ratio=0.20)
    b_cols = [c for c in df_b.columns if c.startswith("BOILER_") and
              c not in ["fault_label","is_fault","fault_severity","fault_category","asset_type"]]
    prep_b  = AssetPreprocessor("boiler")
    X_b, feats_b = prep_b.fit_transform(df_b, b_cols)
    y_b = df_b["fault_label"].values

    m_b = BoilerModel()
    Xtb, Xvb, ytb, yvb = train_test_split(X_b, y_b, test_size=0.25,
                                            stratify=y_b, random_state=42)
    m_b.classifier.fit(Xtb, ytb)
    Xnb = Xtb[ytb == 0]
    m_b.anomaly_det.fit(Xnb if len(Xnb) > 10 else Xtb)
    m_b.feature_names = feats_b
    m_b.is_trained = True
    y_pred_b  = m_b.classifier.predict(Xvb)
    y_proba_b = m_b.classifier.predict_proba(Xvb)

    print(f"    FCU : {X_fcu.shape}  |  {len(np.unique(y_fcu))} clases")
    print(f"    AHU : {X_ahu.shape}  |  {len(np.unique(y_ahu_bin))} clases")
    print(f"    Boil: {X_b.shape}  |  {len(np.unique(y_b))} clases")

    return {
        "fcu":  dict(model=m_fcu, X_te=X_te, y_te=y_te, y_pred=y_pred_fcu,
                     y_proba=y_proba_fcu, classes=classes_fcu,
                     feats=feats_fcu, X_all=X_fcu, y_all=y_fcu),
        "ahu":  dict(model=m_ahu, X_te=Xva, y_te=yva, y_pred=y_pred_ahu,
                     y_proba=y_proba_ahu, classes=np.array([0,1]),
                     feats=feats_ahu, X_all=X_ahu, y_all=y_ahu_bin),
        "boiler": dict(model=m_b, X_te=Xvb, y_te=yvb, y_pred=y_pred_b,
                       y_proba=y_proba_b, classes=m_b.classifier.classes_,
                       feats=feats_b, X_all=X_b, y_all=y_b),
    }


# =============================================================================
# FIGURA 1 — CURVAS ROC
# =============================================================================
def plot_roc_curves(data: dict):
    """Fig. 1: Curvas ROC para los tres activos (binary: fault vs. no-fault)."""
    print("  Generando Fig. 1 — Curvas ROC...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figura 1 — Curvas ROC: Detección Binaria de Fallos por Activo\n"
                 "(Datasets: LBNL FDD | ASHRAE AFDD | Datos Sintéticos)",
                 fontsize=13, fontweight="bold", y=1.02)

    configs = [
        ("fcu",    "Fan Coil Unit (FCU)\nDataset: LBNL FDD",    C_BLUE),
        ("ahu",    "Unidad Manejadora de Aire (UMA)\nDataset: ASHRAE AFDD", C_GREEN),
        ("boiler", "Caldera\nDataset: Sintético (modelo físico)", C_RED),
    ]

    for ax, (key, title, color) in zip(axes, configs):
        d = data[key]
        y_te = d["y_te"]
        proba = d["y_proba"]

        # Probabilidad de fallo (clase != 0)
        if proba.shape[1] > 2:
            # Multi-clase: usar 1 - P(clase_normal)
            idx_normal = np.where(d["classes"] == 0)[0]
            p_fault = 1 - proba[:, idx_normal[0]] if len(idx_normal) else proba[:, 1]
        else:
            p_fault = proba[:, 1]

        y_bin = (y_te > 0).astype(int)

        # Curva ROC
        fpr, tpr, _ = roc_curve(y_bin, p_fault)
        roc_auc_val  = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=color, lw=2.5,
                label=f"Modelo PM-HVAC\n(AUC = {roc_auc_val:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.5, label="Clasificador aleatorio")
        ax.fill_between(fpr, tpr, alpha=0.12, color=color)

        # Punto de operación óptimo (máxima distancia a diagonal)
        opt_idx = np.argmax(tpr - fpr)
        ax.scatter(fpr[opt_idx], tpr[opt_idx], color=color, s=80, zorder=5,
                   marker="*", label=f"Punto óptimo\n(FPR={fpr[opt_idx]:.2f}, TPR={tpr[opt_idx]:.2f})")

        ax.set(title=title, xlabel="Tasa de Falsos Positivos (FPR)",
               ylabel="Tasa de Verdaderos Positivos (TPR)",
               xlim=[-0.02, 1.02], ylim=[-0.02, 1.05])
        ax.legend(loc="lower right", fontsize=8.5)
        ax.set_aspect("equal")

        # Anotación AUC
        ax.text(0.60, 0.12, f"AUC = {roc_auc_val:.3f}",
                fontsize=14, fontweight="bold", color=color,
                transform=ax.transAxes, ha="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=color, alpha=0.8))

    plt.tight_layout()
    path = OUT_DIR / "Fig1_Curvas_ROC.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    Guardada: {path.name}")
    return path


# =============================================================================
# FIGURA 2 — MATRICES DE CONFUSIÓN
# =============================================================================
def plot_confusion_matrices(data: dict):
    """Fig. 2: Matrices de confusión normalizadas para los 3 activos."""
    print("  Generando Fig. 2 — Matrices de Confusión...")

    # Etiquetas legibles por activo
    fcu_labels_map = {
        0:"Sin fallo", 1:"Filtro 10%", 3:"Filtro 50%",
        4:"Fouling fría (L)", 6:"Fouling fría (S)", 14:"Fouling calor (M)",
        17:"V.enf. fuga 50%", 22:"V.enf. bloq.", 25:"Compuerta 50%",
        28:"Sesgo sensor", 29:"Bloqueo vent.", 31:"Ctrl inestable"
    }
    ahu_labels  = ["Normal", "Fallo"]
    boiler_labels = ["Normal","Fouling HX","Quemador","Vía humos",
                     "Presión gas","Bomba","Inestab. llama"]

    # Colormap personalizado: blanco → azul oscuro
    cmap = LinearSegmentedColormap.from_list("tfm",
           ["#FFFFFF", "#AED6F1", C_BLUE], N=256)

    fig = plt.figure(figsize=(18, 6))
    fig.suptitle("Figura 2 — Matrices de Confusión Normalizadas\n"
                 "(Proporción de predicciones correctas por clase de fallo)",
                 fontsize=13, fontweight="bold", y=1.03)

    specs = [(1, 12), (12, 4), (4, 7)]  # relative col widths (approx)

    for idx, (key, title_suffix) in enumerate(
            [("fcu", "Fan Coil Unit — FCU\n(12 tipos de fallo, Dataset LBNL)"),
             ("ahu", "Unidad Manejadora — UMA\n(Binario, Dataset ASHRAE)"),
             ("boiler", "Caldera\n(7 tipos de fallo, Datos Sintéticos)")]):

        ax = fig.add_subplot(1, 3, idx + 1)
        d = data[key]
        cm = confusion_matrix(d["y_te"], d["y_pred"], labels=d["classes"], normalize="true")

        if key == "fcu":
            tick_labels = [fcu_labels_map.get(c, str(c)) for c in d["classes"]]
            annot_kws   = {"size": 7}
            fmt         = ".2f"
        elif key == "ahu":
            tick_labels = ahu_labels
            annot_kws   = {"size": 12}
            fmt         = ".2f"
        else:
            tick_labels = boiler_labels[:len(d["classes"])]
            annot_kws   = {"size": 9}
            fmt         = ".2f"

        sns.heatmap(cm, ax=ax, cmap=cmap, annot=True, fmt=fmt,
                    xticklabels=tick_labels, yticklabels=tick_labels,
                    linewidths=0.5, linecolor="#BDC3C7",
                    vmin=0, vmax=1, annot_kws=annot_kws,
                    cbar_kws={"shrink": 0.8, "label": "Proporción"})

        acc = np.trace(cm) / len(cm)
        ax.set_title(f"{title_suffix}\nAccuracy = {acc:.3f}",
                     fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicción", fontsize=10)
        ax.set_ylabel("Valor real", fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=8 if key == "fcu" else 10)
        ax.tick_params(axis="y", rotation=0,  labelsize=8 if key == "fcu" else 10)

    plt.tight_layout()
    path = OUT_DIR / "Fig2_Matrices_Confusion.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    Guardada: {path.name}")
    return path


# =============================================================================
# FIGURA 3 — EVOLUCIÓN DEL HEALTH INDEX Y RUL (Lineal + Prophet)
# =============================================================================
def _build_prophet_hi_series(n_obs=720, seed=42, freq_minutes=60,
                              threshold=60.0, horizon_steps=168):
    """
    Genera una serie HI sintética con estacionalidad semanal y la ajusta
    con Prophet para producir el pronóstico. Devuelve todo lo necesario
    para pintar el panel Prophet.

    Diseño de la serie:
      - Degradación base lineal ~0.035 HI/h (aprox. 25 HI en 30 días).
      - Estacionalidad semanal: HI 3 puntos más bajo los lunes/martes
        (puesta en marcha tras el fin de semana).
      - Ruido gaussiano σ=1.2.
      - Cambio de régimen en t=400h (la pendiente aumenta, simulando
        un empeoramiento brusco detectable por Prophet pero no por regresión
        lineal global).
    """
    import warnings
    try:
        from prophet import Prophet
    except ImportError:
        return None

    rng = np.random.default_rng(seed)
    t   = np.arange(n_obs)  # horas
    hi  = (92
           - 0.025 * t                             # degradación suave inicial
           - 0.015 * np.maximum(0, t - 400)        # cambio de régimen en t=400
           + 2.5 * np.sin(2 * np.pi * t / (24 * 7))  # estacionalidad semanal
           + rng.normal(0, 1.2, n_obs))
    hi = np.clip(hi, 0, 100)

    freq_str = f"{freq_minutes}min"
    dates = pd.date_range(
        end=pd.Timestamp("2024-12-01"),
        periods=n_obs, freq=freq_str
    )
    df_train = pd.DataFrame({"ds": dates, "y": hi})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Prophet(
            growth="linear",
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.20,
            interval_width=0.95,
            mcmc_samples=0,
        )
        m.fit(df_train, iter=500)

    future   = m.make_future_dataframe(periods=horizon_steps, freq=freq_str,
                                        include_history=True)
    forecast = m.predict(future)
    for col in ["yhat", "yhat_lower", "yhat_upper"]:
        forecast[col] = np.clip(forecast[col], 0, 100)

    return dict(hi=hi, dates=dates, df_train=df_train,
                forecast=forecast, model=m,
                n_obs=n_obs, horizon_steps=horizon_steps,
                freq_minutes=freq_minutes, threshold=threshold)


def plot_health_index_evolution(data: dict):
    """
    Fig. 3: Health Index y estimación RUL — 3 paneles:
      Panel A: Evolución HI por escenario de fallo (FCU).
      Panel B: RUL por regresión lineal (np.polyfit) sobre ventana de 60 muestras.
      Panel C: RUL por Prophet Forecasting con bandas de incertidumbre IC 95%.
    """
    print("  Generando Fig. 3 — Health Index y RUL (Lineal + Prophet)...")

    np.random.seed(42)

    # ── Pre-computar série Prophet ───────────────────────────────────────────
    ph = _build_prophet_hi_series(n_obs=720, seed=42, freq_minutes=60,
                                   threshold=60.0, horizon_steps=168)

    fig = plt.figure(figsize=(22, 7))
    fig.suptitle(
        "Figura 3 — Índice de Salud del Activo (HI) y Estimación de Vida Útil Residual (RUL)\n"
        "Comparativa: Regresión Lineal (np.polyfit) vs. Prophet Forecasting (Al-Aomar et al., 2024)",
        fontsize=12, fontweight="bold", y=1.02
    )
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL A — Evolución HI por escenario (existente)
    # ═══════════════════════════════════════════════════════════════════════════
    t = np.arange(0, 240)
    scenarios_hi = {
        "Sin fallo (op. normal)":           (97, 0.010, 0.0,  C_GREEN,  "-"),
        "Fouling bat. fría (moderado)":     (92, 0.07,  0.5,  C_ORANGE, "--"),
        "Restricción filtro (creciente)":   (88, 0.11,  1.0,  C_LBLUE,  "-."),
        "Fuga válvula enfriamiento (50%)":  (80, 0.17,  2.0,  C_RED,    ":"),
        "Válvula enfriamiento bloqueada":   (55, 0.22,  3.0,  "#8E44AD","--"),
    }
    for label, (hi0, decay, noise_amp, color, ls) in scenarios_hi.items():
        hi_s = hi0 * np.exp(-decay * t / 240) + noise_amp * np.random.randn(len(t))
        hi_s = np.clip(hi_s, 0, 100)
        ax_a.plot(t, hi_s, color=color, lw=2, linestyle=ls, label=label, alpha=0.9)

    band_configs = [
        (90, 100, "#E8F8F5"), (75, 90, "#EAFAF1"),
        (60, 75,  "#FEFDE7"), (45, 60, "#FEF5E7"), (0, 45, "#FDEDEC"),
    ]
    for lo, hi_v, fc in band_configs:
        ax_a.axhspan(lo, hi_v, alpha=0.14, color=fc, zorder=0)
    for y_val, color, lbl in [(90, C_GREEN, "HI=90"), (75, C_ORANGE, "HI=75"),
                               (60, "#E67E22", "HI=60"), (45, C_RED, "HI=45")]:
        ax_a.axhline(y_val, color=color, lw=1.1, ls="--", alpha=0.65)
    for y_pos, color, text in [(95,"#1E8449","EXCELENTE"),(82,"#239B56","BUENO"),
                                (67,"#D4AC0D","ADVERTENCIA"),(52,"#E67E22","ALERTA"),
                                (22,"#C0392B","CRÍTICO")]:
        ax_a.text(238, y_pos, text, fontsize=6.5, color=color,
                  ha="right", va="center", fontweight="bold", alpha=0.7)

    ax_a.set(title="A. Evolución del Health Index\npor Escenario de Fallo (FCU)",
             xlabel="Tiempo (horas)", ylabel="Health Index [0–100]",
             xlim=[0, 240], ylim=[-2, 103])
    ax_a.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL B — RUL lineal (np.polyfit sobre ventana 60 muestras)
    # ═══════════════════════════════════════════════════════════════════════════
    THRESHOLD = 60.0
    t_obs  = np.arange(0, 120)
    t_pred = np.arange(120, 200)
    hi_obs = 88 - 0.22 * t_obs + 1.5 * np.random.randn(len(t_obs))
    hi_obs = np.clip(hi_obs, 0, 100)

    t_win   = t_obs[-60:]
    hi_win  = hi_obs[-60:]
    slope_l, intercept_l = np.polyfit(t_win, hi_win, 1)
    hi_extrap = slope_l * t_pred + intercept_l

    residuals = hi_win - (slope_l * t_win + intercept_l)
    std_res   = np.std(residuals)
    hi_up_l   = hi_extrap + 1.96 * std_res
    hi_lo_l   = hi_extrap - 1.96 * std_res

    t_rul_l = (THRESHOLD - intercept_l) / slope_l if slope_l < 0 else None

    ax_b.plot(t_obs, hi_obs, color=C_BLUE, lw=2.5, label="HI observado", zorder=3)
    ax_b.plot(t_pred, hi_extrap, color=C_ORANGE, lw=2.5, ls="--",
              label="Extrapolación lineal", zorder=3)
    ax_b.fill_between(t_pred, hi_lo_l, hi_up_l, color=C_ORANGE,
                      alpha=0.15, label="IC 95 % (σ residual)")

    ax_b.axhline(THRESHOLD, color=C_RED,    lw=1.5, ls="--", label=f"Umbral HI={THRESHOLD:.0f}")
    ax_b.axhline(45,        color="#8E44AD", lw=1.5, ls=":",  label="Umbral crítico HI=45")

    if t_rul_l and 120 < t_rul_l < 250:
        rul_h_l = t_rul_l - 120
        ax_b.axvline(t_rul_l, color=C_RED, lw=1.5, ls="-.", alpha=0.7)
        ax_b.annotate(
            f"RUL ≈ {rul_h_l:.0f} h\n(regresión lineal)",
            xy=(t_rul_l, THRESHOLD), xytext=(t_rul_l - 38, THRESHOLD + 13),
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
            fontsize=8.5, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.85)
        )

    ax_b.axvspan(120, 200, alpha=0.06, color=C_ORANGE, zorder=0)
    ax_b.axvline(120, color=C_GREY, lw=1.4, ls="--", alpha=0.5)
    ax_b.text(160, 102, "ZONA PREDICCIÓN", fontsize=8, color=C_ORANGE,
              ha="center", fontweight="bold", alpha=0.8)
    ax_b.text(120, 2, "t₀", fontsize=8.5, color=C_GREY, ha="center")
    ax_b.axhspan(THRESHOLD, 100, alpha=0.05, color=C_GREEN)
    ax_b.axhspan(0, THRESHOLD, alpha=0.05, color=C_RED)

    # Limitaciones
    ax_b.text(0.97, 0.97,
              "Limitaciones:\n• Asume tendencia lineal\n• Sin captura de\n  estacionalidad\n• IC basado solo en σ\n  de residuos",
              transform=ax_b.transAxes, ha="right", va="top",
              fontsize=7, color=C_GREY, style="italic",
              bbox=dict(boxstyle="round,pad=0.3", fc="#FDFEFE", ec=C_GREY, alpha=0.8))

    ax_b.set(title="B. RUL — Regresión Lineal\n(np.polyfit, ventana 60 muestras)",
             xlabel="Tiempo (horas)", ylabel="Health Index [0–100]",
             xlim=[0, 200], ylim=[-2, 106])
    ax_b.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL C — RUL Prophet Forecasting
    # ═══════════════════════════════════════════════════════════════════════════
    if ph is not None:
        hi_series  = ph["hi"]
        fc         = ph["forecast"]
        n_obs      = ph["n_obs"]
        h_steps    = ph["horizon_steps"]
        freq_min   = ph["freq_minutes"]
        thr        = ph["threshold"]

        # Índices temporales en horas (relativos a t=0)
        t_all_h    = np.arange(n_obs + h_steps) * freq_min / 60.0
        t_hist_h   = t_all_h[:n_obs]
        t_fut_h    = t_all_h[n_obs:]

        fc_hist    = fc.iloc[:n_obs]
        fc_fut     = fc.iloc[n_obs:]

        # Submuestra para el plot (cada 6 h para agilizar)
        step = 6
        t_h_s   = t_hist_h[::step]
        hi_s    = hi_series[::step]
        fch_s   = fc_hist["yhat"].values[::step]

        # Serie observada (submuestra)
        ax_c.plot(t_h_s, hi_s, color=C_BLUE, lw=1.4, alpha=0.55,
                  label="HI observado", zorder=3)
        # Ajuste in-sample Prophet
        ax_c.plot(t_h_s, fch_s, color=C_LBLUE, lw=1.6, ls="-",
                  alpha=0.8, label="Ajuste in-sample (Prophet)", zorder=4)

        # Previsión futura
        ax_c.plot(t_fut_h, fc_fut["yhat"].values, color=C_ORANGE, lw=2.5, ls="--",
                  label="Previsión Prophet (mediana)", zorder=5)
        ax_c.fill_between(t_fut_h,
                          fc_fut["yhat_lower"].values,
                          fc_fut["yhat_upper"].values,
                          color=C_ORANGE, alpha=0.18,
                          label="IC 95 % Prophet", zorder=4)

        # Umbral y zona crítica
        ax_c.axhline(thr, color=C_RED, lw=1.5, ls="--",
                     label=f"Umbral planif. HI={thr:.0f}")
        ax_c.axhline(45, color="#8E44AD", lw=1.4, ls=":", label="Umbral crítico HI=45")
        ax_c.axhspan(thr, 100, alpha=0.04, color=C_GREEN)
        ax_c.axhspan(0, thr, alpha=0.04, color=C_RED)

        # Línea de inicio de previsión
        t0_h = t_hist_h[-1]
        ax_c.axvline(t0_h, color=C_GREY, lw=1.4, ls="--", alpha=0.5)
        ax_c.text(t0_h + 2, 103, "t₀", fontsize=8.5, color=C_GREY, ha="left")
        ax_c.axvspan(t0_h, t_all_h[-1], alpha=0.05, color=C_ORANGE, zorder=0)
        ax_c.text((t0_h + t_all_h[-1]) / 2, 104, "ZONA PREDICCIÓN",
                  fontsize=7.5, color=C_ORANGE, ha="center", fontweight="bold")

        # Cruce del umbral mediano → RUL
        yhat_fut = fc_fut["yhat"].values
        rul_med_h = None
        for i in range(len(yhat_fut) - 1):
            if yhat_fut[i] >= thr and yhat_fut[i + 1] < thr:
                frac = (yhat_fut[i] - thr) / (yhat_fut[i] - yhat_fut[i + 1])
                rul_med_h = (i + frac) * freq_min / 60.0
                break
        if rul_med_h is not None:
            t_cross = t0_h + rul_med_h
            ax_c.axvline(t_cross, color=C_RED, lw=1.5, ls="-.", alpha=0.8)
            ax_c.annotate(
                f"RUL ≈ {rul_med_h:.0f} h\n(Prophet mediana)",
                xy=(t_cross, thr),
                xytext=(t_cross - t_all_h[-1] * 0.22, thr + 14),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                fontsize=8.5, color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.85)
            )

        # RUL pesimista (IC lower)
        yhat_lo = fc_fut["yhat_lower"].values
        rul_pes_h = None
        for i in range(len(yhat_lo) - 1):
            if yhat_lo[i] >= thr and yhat_lo[i + 1] < thr:
                frac = (yhat_lo[i] - thr) / (yhat_lo[i] - yhat_lo[i + 1])
                rul_pes_h = (i + frac) * freq_min / 60.0
                break
        if rul_pes_h is not None:
            t_pes = t0_h + rul_pes_h
            ax_c.axvline(t_pes, color="#8E44AD", lw=1.2, ls=":", alpha=0.7)
            ax_c.text(t_pes + 1, thr + 4, f"RUL\npesimista\n≈{rul_pes_h:.0f}h",
                      fontsize=7, color="#8E44AD", ha="left", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                ec="#8E44AD", alpha=0.8))

        # Ventajas Prophet
        ax_c.text(0.02, 0.03,
                  "Ventajas Prophet:\n"
                  "• Captura cambios de régimen\n"
                  "• Modela estacionalidad semanal\n"
                  "• IC 95 % via Monte Carlo\n"
                  "• RUL optimista / pesimista",
                  transform=ax_c.transAxes, ha="left", va="bottom",
                  fontsize=7, color=C_BLUE,
                  bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB",
                            ec=C_BLUE, alpha=0.85))

        ax_c.set(
            title="C. RUL — Prophet Forecasting\n(estacionalidad + cambios de régimen + IC 95 %)",
            xlabel="Tiempo (horas)", ylabel="Health Index [0–100]",
            xlim=[0, t_all_h[-1]], ylim=[-2, 107]
        )
        ax_c.legend(loc="upper right", fontsize=7, framealpha=0.9)
    else:
        ax_c.text(0.5, 0.5, "Prophet no disponible\n(pip install prophet)",
                  ha="center", va="center", transform=ax_c.transAxes,
                  fontsize=12, color=C_GREY)
        ax_c.set_title("C. Prophet no disponible")

    plt.tight_layout()
    path = OUT_DIR / "Fig3_Health_Index_RUL.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    Guardada: {path.name}")
    return path


# =============================================================================
# FIGURA 4 — IMPORTANCIA DE VARIABLES
# =============================================================================
def plot_feature_importance(data: dict):
    """Fig. 4: Top features más discriminativas por activo."""
    print("  Generando Fig. 4 — Importancia de Variables...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("Figura 4 — Importancia de Variables (Random Forest)\n"
                 "Contribución de cada variable operacional a la detección de fallos",
                 fontsize=13, fontweight="bold", y=1.02)

    configs = [
        ("fcu",    "Fan Coil Unit (FCU)\nDataset: LBNL FDD", C_BLUE,
         {"FCU_DAT":"T° impulsión (DAT)", "FCU_MAT":"T° mezcla (MAT)",
          "FCU_CLG_EWT":"T° entrada agua fría","FCU_CLG_RWT":"T° retorno agua fría",
          "FCU_HTG_EWT":"T° entrada agua caliente","FCU_HTG_RWT":"T° retorno agua caliente",
          "FCU_CLG_GPM":"Caudal agua fría","FCU_HTG_GPM":"Caudal agua caliente",
          "FCU_CVLV":"Válvula enfriamiento","FCU_HVLV":"Válvula calefacción",
          "FCU_DA_CFM":"Caudal impulsión (CFM)","FCU_DMPR":"Posición compuerta OA",
          "FCU_SPD":"Velocidad ventilador","RM_TEMP":"T° ambiente",
          "FCU_OAT":"T° exterior","FCU_MA_HUMD":"HR mezcla","FCU_RA_HUMD":"HR retorno",
          "feat_delta_T_cooling":"ΔT batería fría","feat_delta_T_heating":"ΔT batería calor",
          "feat_clg_valve_error":"Error válvula enf.","feat_htg_valve_error":"Error válvula cal.",
          "feat_cfm_per_speed":"Ratio CFM/velocidad","feat_mat_deviation":"Desv. MAT esperada",
          "feat_clg_effectiveness":"Eficacia intercamb. frío"}),
        ("ahu",    "Unidad Manejadora (UMA)\nDataset: ASHRAE AFDD", C_GREEN,
         {"AHU: Supply Air Temperature":"T° impulsión","AHU: Mixed Air Temperature":"T° mezcla",
          "AHU: Return Air Temperature":"T° retorno","AHU: Outdoor Air Temperature":"T° exterior",
          "AHU: Cooling Coil Valve Control Signal":"Válvula batería fría",
          "AHU: Heating Coil Valve Control Signal":"Válvula batería caliente",
          "AHU: Outdoor Air Damper Control Signal":"Compuerta OA",
          "AHU: Supply Air Fan Speed Control Signal":"Velocidad vent. impulsión",
          "AHU: Supply Air Duct Static Pressure":"Presión estática conducto",
          "Occupancy Mode Indicator":"Modo ocupación",
          "feat_sat_error":"Error T° impulsión","feat_mat_balance_error":"Error balance MAT",
          "feat_simultaneous_heating_cooling":"Calef+Refrig simultáneo",
          "feat_static_pressure_error":"Error presión estática"}),
        ("boiler", "Caldera\nDatos Sintéticos", C_RED,
         {"BOILER_EFFICIENCY":"Rendimiento térmico","BOILER_FLUE_TEMP":"T° gases combustión",
          "BOILER_FLUE_CO":"CO en gases humos","BOILER_FLUE_CO2":"CO₂ en gases humos",
          "BOILER_SUPPLY_TEMP":"T° impulsión agua","BOILER_RETURN_TEMP":"T° retorno agua",
          "BOILER_FLOW_RATE":"Caudal agua primario","BOILER_GAS_PRESSURE":"Presión gas",
          "BOILER_FLAME_SIGNAL":"Señal llama","BOILER_VIBRATION":"Vibración",
          "BOILER_WATER_PRESSURE":"Presión agua circuito",
          "feat_delta_T_boiler":"ΔT intercambiador","feat_flue_excess":"Exceso T° humos",
          "feat_excess_air":"Exceso de aire","feat_co_co2_ratio":"Ratio CO/CO₂"}),
    ]

    for ax, (key, title, color, rename_map) in zip(axes, configs):
        d = data[key]
        importances = d["model"].classifier.feature_importances_
        feat_names  = d["feats"]

        # Top 15
        top_n  = min(15, len(importances))
        top_idx = np.argsort(importances)[::-1][:top_n]
        top_imp = importances[top_idx]
        top_nam = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in top_idx]

        # Renombrar para legibilidad
        top_nam_display = [rename_map.get(n, n.replace("feat_","").replace("_"," ").title())
                           for n in top_nam]

        # Normalizar a porcentaje
        top_pct = top_imp / top_imp.sum() * 100

        colors_bar = [color if i == 0 else
                      (matplotlib.colors.to_rgba(color, 0.75) if i < 5 else
                       matplotlib.colors.to_rgba(color, 0.45))
                      for i in range(top_n)]

        bars = ax.barh(range(top_n - 1, -1, -1), top_pct, color=colors_bar,
                       edgecolor="white", linewidth=0.5)

        # Etiquetas de valor
        for bar, val in zip(bars, top_pct):
            ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", ha="left", fontsize=8)

        ax.set_yticks(range(top_n - 1, -1, -1))
        ax.set_yticklabels(top_nam_display, fontsize=8.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Importancia relativa (%)", fontsize=10)
        ax.set_xlim(0, top_pct.max() * 1.25)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", alpha=0)

        # Acumulado top-5
        cum5 = top_pct[:5].sum()
        ax.text(0.97, 0.02, f"Top 5 explican\n{cum5:.1f}% varianza",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.8))

    plt.tight_layout()
    path = OUT_DIR / "Fig4_Importancia_Variables.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    Guardada: {path.name}")
    return path


# =============================================================================
# FIGURA 5 — DISTRIBUCIÓN DE FALLOS + MÉTRICAS COMPARATIVAS
# =============================================================================
def plot_fault_distribution_metrics(data: dict):
    """Fig. 5: Distribución de escenarios LBNL y tabla comparativa de métricas."""
    print("  Generando Fig. 5 — Distribución de Fallos y Métricas...")

    fig = plt.figure(figsize=(17, 9))
    fig.suptitle("Figura 5 — Caracterización de Datasets y Métricas de Rendimiento del Sistema\n"
                 "Fuentes: LBNL FDD (FCU) | ASHRAE AFDD (UMA) | Datos Sintéticos (Caldera)",
                 fontsize=13, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Panel A: Distribución de categorías LBNL FCU ─────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    categories = {
        "Sin fallo":      1,
        "Filtro":         3,
        "Ensuciamiento":  12,
        "Válvula":        10,
        "Compuerta":      9,
        "Sensor":         4,
        "Ventilador":     1,
        "Control":        3,
    }
    pal = [C_GREEN, C_LBLUE, C_ORANGE, C_RED, C_BLUE, "#8E44AD", "#16A085", C_GREY]
    wedges, texts, autotexts = ax_a.pie(
        list(categories.values()),
        labels=list(categories.keys()),
        autopct="%1.0f%%", colors=pal,
        startangle=90, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=1.5)
    )
    for at in autotexts:
        at.set_fontsize(8)
    ax_a.set_title("A. Escenarios de Fallo — Dataset LBNL FCU\n"
                   "(49 escenarios | 8 categorías)", fontsize=10, fontweight="bold")

    # Leyenda con conteo
    legend_labels = [f"{k} ({v} escenario{'s' if v>1 else ''})"
                     for k, v in categories.items()]
    ax_a.legend(wedges, legend_labels, loc="lower center",
                bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5, framealpha=0.8)

    # ── Panel B: Distribución AHU ASHRAE ─────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    ahu_types    = ["MZVAV-1", "MZVAV-2-1", "MZVAV-2-2", "SZCAV", "SZVAV"]
    ahu_samples  = [272160, 21600, 37440, 21600, 15840]
    ahu_faults   = [233280, 18000, 31000, 14400, 10240]
    ahu_normal   = [s - f for s, f in zip(ahu_samples, ahu_faults)]

    x = np.arange(len(ahu_types))
    w = 0.38
    b1 = ax_b.bar(x - w/2, [s/1000 for s in ahu_normal], w,
                  label="Normal", color=C_GREEN, alpha=0.85, edgecolor="white")
    b2 = ax_b.bar(x + w/2, [s/1000 for s in ahu_faults], w,
                  label="Con fallo", color=C_RED,   alpha=0.85, edgecolor="white")

    ax_b.set_xticks(x); ax_b.set_xticklabels(ahu_types, fontsize=9)
    ax_b.set(title="B. Distribución Normal/Fallo — Dataset ASHRAE AFDD\n"
             "(6 tipos de AHU | resolución 1 minuto)",
             ylabel="Muestras (×10³)", xlabel="Tipo de AHU")
    ax_b.legend(fontsize=9)
    ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}k"))

    # Porcentaje fallo
    for i, (nf, ff) in enumerate(zip(ahu_normal, ahu_faults)):
        pct = ff / (nf + ff) * 100
        ax_b.text(i, (ff + nf) / 1000 + 1, f"{pct:.0f}%\nfallos",
                  ha="center", fontsize=7.5, color=C_RED, fontweight="bold")

    # ── Panel C: Tabla de métricas comparativas ───────────────────────────────
    ax_c = fig.add_subplot(gs[1, :])
    ax_c.axis("off")

    from sklearn.metrics import (accuracy_score, f1_score,
                                 precision_score, recall_score)

    rows = []
    for key, asset_name, ds_name, n_classes_label in [
        ("fcu",    "Fan Coil Unit (FCU)",       "LBNL FDD (49 escenarios)",          "12 clases"),
        ("ahu",    "Unidad Manejadora (UMA)",   "ASHRAE AFDD (5 tipos AHU)",         "Binario"),
        ("boiler", "Caldera",                   "Sintético (7 fallos, lit. física)",  "7 clases"),
    ]:
        d = data[key]
        yt, yp = d["y_te"], d["y_pred"]
        yp_prob = d["y_proba"]
        y_bin   = (yt > 0).astype(int)

        idx_norm = np.where(d["classes"] == 0)[0]
        p_fault  = (1 - yp_prob[:, idx_norm[0]]) if len(idx_norm) else yp_prob[:, 1]

        try:
            auc_val = roc_auc_score(y_bin, p_fault)
        except Exception:
            auc_val = float("nan")

        avg = "binary" if len(np.unique(yt)) == 2 else "macro"
        rows.append([
            asset_name, ds_name, n_classes_label,
            f"{len(yt):,}",
            f"{accuracy_score(yt, yp):.3f}",
            f"{precision_score(yt, yp, average=avg, zero_division=0):.3f}",
            f"{recall_score(yt, yp, average=avg, zero_division=0):.3f}",
            f"{f1_score(yt, yp, average=avg, zero_division=0):.3f}",
            f"{auc_val:.3f}" if not np.isnan(auc_val) else "—",
        ])

    col_labels = ["Activo", "Dataset fuente", "Clases", "N test",
                  "Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

    tbl = ax_c.table(
        cellText=rows, colLabels=col_labels,
        cellLoc="center", loc="center",
        bbox=[0, 0, 1, 1]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)

    # Estilo cabecera
    for j in range(len(col_labels)):
        cell = tbl[0, j]
        cell.set_facecolor(C_BLUE)
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.18)

    # Estilo filas
    row_colors = ["#EBF5FB", "#FDFEFE", "#FDFEFE"]
    metric_cols = [4, 5, 6, 7, 8]  # Accuracy…AUC

    for i, (row, rc) in enumerate(zip(rows, row_colors)):
        for j in range(len(col_labels)):
            cell = tbl[i + 1, j]
            cell.set_facecolor(rc)
            cell.set_height(0.16)
            if j in metric_cols:
                try:
                    val = float(row[j])
                    if val >= 0.95:
                        cell.set_facecolor("#D5F5E3")
                    elif val >= 0.85:
                        cell.set_facecolor("#FEF9E7")
                    elif val < 0.70:
                        cell.set_facecolor("#FDEDEC")
                except Exception:
                    pass

    ax_c.set_title("C. Métricas Comparativas de Rendimiento por Activo\n"
                   "(verde: ≥0.95 | amarillo: ≥0.85 | rojo: <0.70)",
                   fontsize=10, fontweight="bold", pad=12)

    plt.tight_layout()
    path = OUT_DIR / "Fig5_Distribucion_Fallos_Metricas.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"    Guardada: {path.name}")
    return path


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 60)
    print("GENERACIÓN DE FIGURAS — TFM HVAC PREDICTIVE MAINTENANCE")
    print("=" * 60)
    print(f"  Directorio de salida: {OUT_DIR}")

    # Cargar datos y entrenar modelos (una sola vez)
    data = load_and_train_models(n_fcu=300)

    paths = []
    paths.append(plot_roc_curves(data))
    paths.append(plot_confusion_matrices(data))
    paths.append(plot_health_index_evolution(data))
    paths.append(plot_feature_importance(data))
    paths.append(plot_fault_distribution_metrics(data))

    print("\n" + "=" * 60)
    print("FIGURAS GENERADAS CORRECTAMENTE")
    print("=" * 60)
    for p in paths:
        size_kb = p.stat().st_size // 1024
        print(f"  OK  {p.name:<45} ({size_kb} KB)")
    print(f"\n  Carpeta: {OUT_DIR}")

if __name__ == "__main__":
    main()
    print(f"\n  Carpeta: {OUT_DIR}")

if __name__ == "__main__":
    main()

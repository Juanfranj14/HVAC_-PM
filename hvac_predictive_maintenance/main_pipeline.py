"""
=============================================================================
HVAC PREDICTIVE MAINTENANCE PIPELINE - ORQUESTADOR PRINCIPAL
=============================================================================
Pipeline end-to-end que implementa el framework de 5 etapas:

  STAGE 1 → Data Collection      (data_loader.py)
  STAGE 2 → Data Manipulation    (preprocessor.py)
  STAGE 3 → Data Mining          (predictor.py - detección fallos)
  STAGE 4 → Prediction & Model.  (predictor.py - HI + RUL)
  STAGE 5 → Maint. Scheduling    (scheduler.py  - OTs priorizadas)

  FOUNDATION → Monitoring, Visualisation & Data Sharing

Activos cubiertos:
  · Fan Coils (FCU)   → LBNL FDD Dataset (49 escenarios, datos LBNL)
  · AHU               → ASHRAE AFDD Evaluation Dataset
  · Calderas          → Datos sintéticos (hasta implantación plan adquisición)

Uso:
  python main_pipeline.py                          # Ejecución completa
  python main_pipeline.py --asset fcu             # Solo FCU
  python main_pipeline.py --asset ahu             # Solo AHU
  python main_pipeline.py --no-train              # Cargar modelos guardados
  python main_pipeline.py --demo                  # Demostración con muestra pequeña

Author: Juan Francisco Jácome
TFM: Mantenimiento Predictivo HVAC - UAH
=============================================================================
"""

import sys
import logging
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Configurar logging ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("hvac_pm_pipeline.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger(__name__)

# ── Añadir directorio del paquete al path ─────────────────────────────────────
PKG_DIR = Path(__file__).parent
sys.path.insert(0, str(PKG_DIR))

from data_loader   import FCUDataLoader, AHUDataLoader, BoilerDataLoader
from preprocessor  import AssetPreprocessor
from predictor     import FCUModel, AHUModel, BoilerModel
from scheduler     import MaintenanceDecisionEngine, PreventiveMaintenanceSchedule

# =============================================================================
# RUTAS DE DATOS - Ajustar según entorno
# =============================================================================
# Estas rutas apuntan a los datasets de centros de investigación (fase inicial).
# En producción, sustituir por el conector BMS/IoT del edificio.
BASE_DIR   = PKG_DIR.parent
DATA_BASE  = Path(r"C:\Users\juanf\Downloads\TFM\DATASET")

FCU_DATA_DIR  = DATA_BASE / "LBNL_FDD_Data_Sets_FCU" / "LBNL_FDD_Dataset_FCU"
AHU_DATA_DIR  = DATA_BASE / "Data Sets for AFDD Evauluation of Building FDD Algorithms"
MODELS_DIR    = BASE_DIR / "models_trained"
REPORTS_DIR   = BASE_DIR / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Taxonomías de fallos (para interpretación en el scheduler)
FCU_TAXONOMY = {
    0:  {"label": "Sin fallo",                            "category": "normal"},
    1:  {"label": "Restricción filtro (10%)",             "category": "filtro"},
    2:  {"label": "Restricción filtro (20%)",             "category": "filtro"},
    3:  {"label": "Restricción filtro (50%)",             "category": "filtro"},
    4:  {"label": "Ensuciamiento bat.fría aire (leve)",   "category": "ensuciamiento"},
    5:  {"label": "Ensuciamiento bat.fría aire (mod.)",   "category": "ensuciamiento"},
    6:  {"label": "Ensuciamiento bat.fría aire (severo)", "category": "ensuciamiento"},
    7:  {"label": "Ensuciamiento bat.fría agua (leve)",   "category": "ensuciamiento"},
    8:  {"label": "Ensuciamiento bat.fría agua (mod.)",   "category": "ensuciamiento"},
    9:  {"label": "Ensuciamiento bat.fría agua (severo)", "category": "ensuciamiento"},
    10: {"label": "Ensuciamiento bat.calor aire (leve)",  "category": "ensuciamiento"},
    11: {"label": "Ensuciamiento bat.calor aire (mod.)",  "category": "ensuciamiento"},
    12: {"label": "Ensuciamiento bat.calor aire (severo)","category": "ensuciamiento"},
    13: {"label": "Ensuciamiento bat.calor agua (leve)",  "category": "ensuciamiento"},
    14: {"label": "Ensuciamiento bat.calor agua (mod.)",  "category": "ensuciamiento"},
    15: {"label": "Ensuciamiento bat.calor agua (severo)","category": "ensuciamiento"},
    16: {"label": "Fuga válvula enfriamiento (20%)",      "category": "valvula"},
    17: {"label": "Fuga válvula enfriamiento (50%)",      "category": "valvula"},
    18: {"label": "Fuga válvula enfriamiento (80%)",      "category": "valvula"},
    19: {"label": "Fuga válvula calefacción (20%)",       "category": "valvula"},
    20: {"label": "Fuga válvula calefacción (50%)",       "category": "valvula"},
    21: {"label": "Fuga válvula calefacción (80%)",       "category": "valvula"},
    22: {"label": "Válvula enfriamiento bloqueada",       "category": "valvula"},
    23: {"label": "Válvula calefacción bloqueada",        "category": "valvula"},
    24: {"label": "Fuga compuerta OA (20%)",              "category": "compuerta"},
    25: {"label": "Fuga compuerta OA (50%)",              "category": "compuerta"},
    26: {"label": "Fuga compuerta OA (80%)",              "category": "compuerta"},
    27: {"label": "Compuerta OA bloqueada",               "category": "compuerta"},
    28: {"label": "Desviación sensor T° ambiente",        "category": "sensor"},
    29: {"label": "Bloqueo salida ventilador",            "category": "ventilador"},
    30: {"label": "Bloqueo entrada aire exterior",        "category": "compuerta"},
    31: {"label": "Fallo de control (inversión/inestable)","category": "control"},
}

BOILER_TAXONOMY = {
    0: {"label": "Operación normal",                   "category": "normal"},
    1: {"label": "Incrustaciones intercambiador",       "category": "ensuciamiento"},
    2: {"label": "Fallo de encendido quemador",         "category": "quemador"},
    3: {"label": "Obstrucción vía de humos",            "category": "vias_humos"},
    4: {"label": "Anomalía presión de gas",             "category": "gas"},
    5: {"label": "Degradación bomba circulación",       "category": "bomba"},
    6: {"label": "Inestabilidad de llama",              "category": "llama"},
}

AHU_TAXONOMY = {
    0: {"label": "Operación normal", "category": "normal"},
    1: {"label": "Fallo AHU",        "category": "ahu_fault"},
}


# =============================================================================
# PIPELINE STAGES
# =============================================================================

def run_fcu_pipeline(samples_per_fault: int = 3000,
                     load_model: bool = False) -> dict:
    """Ejecuta el pipeline completo para Fan Coil Units."""
    logger.info("\n" + "█" * 60)
    logger.info("  PIPELINE FCU (Fan Coil Units) - LBNL FDD Dataset")
    logger.info("█" * 60)

    # ── STAGE 1: Data Collection ─────────────────────────────────────────────
    logger.info("\n[STAGE 1] Cargando datos LBNL FDD Dataset...")
    fcu_loader = FCUDataLoader(FCU_DATA_DIR)
    df_fcu = fcu_loader.load(max_samples_per_fault=samples_per_fault)
    logger.info(f"  Datos cargados: {len(df_fcu):,} muestras | {df_fcu['fault_label'].nunique()} clases")

    feature_cols = fcu_loader.get_feature_columns()

    # ── STAGE 2: Data Manipulation ───────────────────────────────────────────
    logger.info("\n[STAGE 2] Preprocesando y generando features derivadas...")
    preprocessor = AssetPreprocessor(asset_type="fcu")
    X, feat_names = preprocessor.fit_transform(df_fcu, feature_cols)
    y = df_fcu["fault_label"].values[:len(X)]
    logger.info(f"  Array resultante: {X.shape} | {len(feat_names)} features totales")

    # ── STAGES 3-4: Data Mining & Prediction ─────────────────────────────────
    model_path = MODELS_DIR / "FCU_model.pkl"
    if load_model and model_path.exists():
        logger.info("\n[STAGES 3-4] Cargando modelo FCU desde disco...")
        fcu_model = FCUModel.load(model_path)
    else:
        logger.info("\n[STAGES 3-4] Entrenando modelo FCU (Random Forest + Isolation Forest)...")
        fcu_model = FCUModel(model_dir=MODELS_DIR)
        metrics = fcu_model.train(X, y, feature_names=feat_names)

    # Predicción sobre muestra de test (últimas 500 observaciones)
    X_demo  = X[-500:]
    y_demo  = y[-500:]
    pred    = fcu_model.predict(X_demo)

    # Calcular HI medio y estimar RUL
    hi_series = pred["health_index"]
    rul = fcu_model.estimate_rul(hi_series, threshold=60.0, window=60)
    logger.info(f"\n  [FCU] Health Index medio: {hi_series.mean():.1f}/100")
    logger.info(f"  [FCU] RUL estimado: {rul.get('rul_hours', 'N/A')} horas | Estado: {rul.get('status')}")

    # ── STAGE 5: Maintenance Scheduling ──────────────────────────────────────
    logger.info("\n[STAGE 5] Generando órdenes de trabajo FCU...")
    engine = MaintenanceDecisionEngine()
    ot = engine.generate_work_order(
        asset_type   = "FCU",
        asset_id     = "FCU-UAH-001",
        prediction   = pred,
        fault_taxonomy = FCU_TAXONOMY,
        rul_result   = rul,
        triggered_by = "ML_model",
        extra_notes  = [f"Fuente datos: LBNL FDD Dataset ({len(df_fcu):,} muestras, 49 escenarios)"]
    )
    if ot:
        logger.info(f"  OT generada: {ot.ot_id} | Prioridad: {ot.priority} | HI: {ot.health_index}")

    # Plan preventivo RITE
    preventive = PreventiveMaintenanceSchedule()
    df_prev = preventive.generate_preventive_schedule("FCU")
    logger.info(f"  Tareas preventivas RITE: {len(df_prev)} | Próxima: {df_prev.iloc[0]['task']} ({df_prev.iloc[0]['next_due_date']})")

    return {
        "dataframe":    df_fcu,
        "X":            X,
        "y":            y,
        "features":     feat_names,
        "model":        fcu_model,
        "preprocessor": preprocessor,
        "prediction":   pred,
        "rul":          rul,
        "work_order":   ot,
        "preventive":   df_prev,
        "scheduler":    engine,
    }


def run_ahu_pipeline(load_model: bool = False) -> dict:
    """Ejecuta el pipeline completo para Air Handling Units."""
    logger.info("\n" + "█" * 60)
    logger.info("  PIPELINE AHU - ASHRAE AFDD Evaluation Dataset")
    logger.info("█" * 60)

    # ── STAGE 1 ───────────────────────────────────────────────────────────────
    logger.info("\n[STAGE 1] Cargando ASHRAE AFDD Dataset...")
    ahu_loader = AHUDataLoader(AHU_DATA_DIR)
    df_ahu = ahu_loader.load()
    feature_cols = ahu_loader.get_feature_columns()
    logger.info(f"  Datos cargados: {len(df_ahu):,} muestras | {df_ahu['ahu_type'].nunique()} tipos AHU")

    # ── STAGE 2 ───────────────────────────────────────────────────────────────
    logger.info("\n[STAGE 2] Preprocesando AHU...")
    preprocessor = AssetPreprocessor(asset_type="ahu")
    X, feat_names = preprocessor.fit_transform(df_ahu, feature_cols)
    y = df_ahu["fault_label"].values[:len(X)]
    logger.info(f"  Array: {X.shape} | {len(feat_names)} features")

    # ── STAGES 3-4 ────────────────────────────────────────────────────────────
    model_path = MODELS_DIR / "AHU_model.pkl"
    if load_model and model_path.exists():
        ahu_model = AHUModel.load(model_path)
    else:
        logger.info("\n[STAGES 3-4] Entrenando modelo AHU...")
        ahu_model = AHUModel(model_dir=MODELS_DIR)
        ahu_model.train(X, y, feature_names=feat_names)

    # Aplicar reglas ASHRAE sobre datos originales
    ahu_model.apply_ashrae_rules(df_ahu)
    n_rule_triggered = (ahu_model.rule_results["any_rule_triggered"] > 0).sum()
    logger.info(f"  Reglas ASHRAE activadas: {n_rule_triggered:,} instancias ({n_rule_triggered/len(df_ahu):.1%})")

    # Predicción muestra demo
    X_demo = X[-500:]
    pred   = ahu_model.predict(X_demo)
    hi_series = pred["health_index"]
    rul = ahu_model.estimate_rul(hi_series, threshold=60.0)
    logger.info(f"\n  [AHU] Health Index medio: {hi_series.mean():.1f}/100")

    # ── STAGE 5 ───────────────────────────────────────────────────────────────
    engine = MaintenanceDecisionEngine()
    ot = engine.generate_work_order(
        asset_type     = "AHU",
        asset_id       = "AHU-UAH-001",
        prediction     = pred,
        fault_taxonomy = AHU_TAXONOMY,
        rul_result     = rul,
        triggered_by   = "ML_model",
        extra_notes    = [f"Fuente datos: ASHRAE AFDD ({len(df_ahu):,} muestras, 6 tipos AHU)"]
    )
    if ot:
        logger.info(f"  OT generada: {ot.ot_id} | Prioridad: {ot.priority}")

    preventive = PreventiveMaintenanceSchedule()
    df_prev = preventive.generate_preventive_schedule("AHU")

    return {
        "dataframe":    df_ahu,
        "X":            X,
        "y":            y,
        "features":     feat_names,
        "model":        ahu_model,
        "preprocessor": preprocessor,
        "prediction":   pred,
        "rul":          rul,
        "work_order":   ot,
        "preventive":   df_prev,
        "scheduler":    engine,
    }


def run_boiler_pipeline(n_samples: int = 30000,
                        load_model: bool = False) -> dict:
    """Ejecuta el pipeline completo para Calderas (datos sintéticos)."""
    logger.info("\n" + "█" * 60)
    logger.info("  PIPELINE CALDERA - Datos Sintéticos (plan adquisición futura)")
    logger.info("█" * 60)

    # ── STAGE 1 ───────────────────────────────────────────────────────────────
    logger.info("\n[STAGE 1] Generando datos sintéticos de caldera...")
    boiler_loader = BoilerDataLoader()
    df_boiler = boiler_loader.load(n_samples=n_samples, fault_ratio=0.20)
    feature_cols = [c for c in df_boiler.columns
                    if c.startswith("BOILER_") and "TEMP" in c or
                       c.startswith("BOILER_") and c not in ["BOILER_BURNER_CYCLES"]]
    feature_cols = [c for c in df_boiler.columns
                    if c.startswith("BOILER_") and c not in
                    ["fault_label", "is_fault", "fault_severity", "fault_category", "asset_type"]]

    # ── STAGE 2 ───────────────────────────────────────────────────────────────
    logger.info("\n[STAGE 2] Preprocesando datos caldera...")
    preprocessor = AssetPreprocessor(asset_type="boiler")
    X, feat_names = preprocessor.fit_transform(df_boiler, feature_cols)
    y = df_boiler["fault_label"].values[:len(X)]

    # ── STAGES 3-4 ────────────────────────────────────────────────────────────
    model_path = MODELS_DIR / "BOILER_model.pkl"
    if load_model and model_path.exists():
        boiler_model = BoilerModel.load(model_path)
    else:
        logger.info("\n[STAGES 3-4] Entrenando modelo Caldera (RF sintético + Isolation Forest)...")
        boiler_model = BoilerModel(model_dir=MODELS_DIR)
        boiler_model.train(X, y, feature_names=feat_names)

    # Verificar umbrales físicos normativos
    physical_alerts = boiler_model.check_physical_thresholds(df_boiler.head(1000))
    n_alerts = (physical_alerts["any_physical_alert"] > 0).sum()
    logger.info(f"  Alertas físicas normativas (RITE): {n_alerts} en muestra de 1.000 obs.")

    X_demo = X[-300:]
    pred   = boiler_model.predict(X_demo)
    hi_series = pred["health_index"]
    rul = boiler_model.estimate_rul(hi_series, threshold=60.0, window=120)
    logger.info(f"\n  [CALDERA] Health Index medio: {hi_series.mean():.1f}/100")

    # ── STAGE 5 ───────────────────────────────────────────────────────────────
    engine = MaintenanceDecisionEngine()
    ot = engine.generate_work_order(
        asset_type     = "BOILER",
        asset_id       = "BOILER-UAH-001",
        prediction     = pred,
        fault_taxonomy = BOILER_TAXONOMY,
        rul_result     = rul,
        triggered_by   = "ML_model+physical_threshold",
        extra_notes    = ["Modelo inicial: datos sintéticos (reentrenar con datos reales tras plan adquisición)"]
    )
    if ot:
        logger.info(f"  OT generada: {ot.ot_id} | Prioridad: {ot.priority}")

    preventive = PreventiveMaintenanceSchedule()
    df_prev = preventive.generate_preventive_schedule("BOILER")

    return {
        "dataframe":       df_boiler,
        "X":               X,
        "y":               y,
        "features":        feat_names,
        "model":           boiler_model,
        "preprocessor":    preprocessor,
        "prediction":      pred,
        "rul":             rul,
        "work_order":      ot,
        "preventive":      df_prev,
        "scheduler":       engine,
        "physical_alerts": physical_alerts,
    }


def generate_global_report(results: dict) -> pd.DataFrame:
    """
    Genera el informe consolidado del estado de mantenimiento de todos los activos.
    Salida: FOUNDATION layer (Monitoring, Visualisation & Data Sharing)
    """
    logger.info("\n" + "=" * 60)
    logger.info("FOUNDATION: MONITORING & DATA SHARING - INFORME GLOBAL")
    logger.info("=" * 60)

    summary_rows = []
    for asset, res in results.items():
        if res is None:
            continue
        pred = res.get("prediction", {})
        rul  = res.get("rul", {})
        ot   = res.get("work_order")
        model = res.get("model")

        hi_mean = float(np.mean(pred.get("health_index", [50])))
        row = {
            "asset":          asset.upper(),
            "health_index":   round(hi_mean, 1),
            "rul_hours":      rul.get("rul_hours", "∞") if rul else "N/A",
            "rul_status":     rul.get("status", "N/A") if rul else "N/A",
            "ot_priority":    ot.priority if ot else "—",
            "ot_action":      ot.action[:60] + "..." if ot and len(ot.action) > 60 else (ot.action if ot else "Sin acción"),
            "ot_deadline":    ot.deadline_date if ot else "—",
            "model_accuracy": model.metrics.get("accuracy", "N/A") if model else "N/A",
            "model_roc_auc":  model.metrics.get("roc_auc", model.metrics.get("roc_auc_binary", "N/A")) if model else "N/A",
            "data_source":    "LBNL FDD" if asset == "fcu" else ("ASHRAE AFDD" if asset == "ahu" else "Sintético"),
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)

    logger.info("\n[RESUMEN ESTADO DE ACTIVOS HVAC]")
    for _, row in df_summary.iterrows():
        hi_bar = "█" * int(row["health_index"] / 10)
        logger.info(f"\n  {row['asset']}")
        logger.info(f"    HI: [{hi_bar:<10}] {row['health_index']}/100")
        logger.info(f"    RUL: {row['rul_hours']} h | Estado: {row['rul_status']}")
        logger.info(f"    Prioridad OT: {row['ot_priority']} | Fecha: {row['ot_deadline']}")
        logger.info(f"    Modelo: Acc={row['model_accuracy']} | AUC={row['model_roc_auc']}")

    # Guardar CSV del informe
    report_path = REPORTS_DIR / f"hvac_maintenance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_summary.to_csv(report_path, index=False, encoding="utf-8-sig")
    logger.info(f"\n  Informe guardado: {report_path}")

    return df_summary


# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="HVAC Predictive Maintenance Pipeline - TFM Juan Francisco Jácome"
    )
    parser.add_argument("--asset",    choices=["fcu", "ahu", "boiler", "all"], default="all")
    parser.add_argument("--no-train", action="store_true", help="Cargar modelos guardados")
    parser.add_argument("--demo",     action="store_true", help="Muestra reducida (demo rápida)")
    parser.add_argument("--samples",  type=int, default=3000, help="Muestras por escenario FCU")
    args = parser.parse_args()

    load_model = args.no_train
    samples    = 500 if args.demo else args.samples

    logger.info("=" * 70)
    logger.info("  HVAC PREDICTIVE MAINTENANCE SYSTEM")
    logger.info("  TFM: Juan Francisco Jácome | UAH")
    logger.info(f"  Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)
    logger.info(f"  Framework: Data-driven PM Pipeline (5 etapas)")
    logger.info(f"  Activos:   FCU (LBNL) | AHU (ASHRAE) | Caldera (sintético)")
    logger.info(f"  Modo:      {'Demo rápida' if args.demo else 'Ejecución completa'}")

    results = {}

    if args.asset in ["fcu", "all"]:
        try:
            results["fcu"] = run_fcu_pipeline(samples_per_fault=samples, load_model=load_model)
        except Exception as e:
            logger.error(f"[FCU] Error en pipeline: {e}", exc_info=True)
            results["fcu"] = None

    if args.asset in ["ahu", "all"]:
        try:
            results["ahu"] = run_ahu_pipeline(load_model=load_model)
        except Exception as e:
            logger.error(f"[AHU] Error en pipeline: {e}", exc_info=True)
            results["ahu"] = None

    if args.asset in ["boiler", "all"]:
        try:
            n_boiler = 10000 if args.demo else 30000
            results["boiler"] = run_boiler_pipeline(n_samples=n_boiler, load_model=load_model)
        except Exception as e:
            logger.error(f"[CALDERA] Error en pipeline: {e}", exc_info=True)
            results["boiler"] = None

    # Informe global consolidado
    df_report = generate_global_report(results)

    logger.info("\n" + "=" * 70)
    logger.info("  PIPELINE COMPLETADO EXITOSAMENTE")
    logger.info(f"  Fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("  Revisar: hvac_pm_pipeline.log y reports/")
    logger.info("=" * 70)

    return results


if __name__ == "__main__":
    main()

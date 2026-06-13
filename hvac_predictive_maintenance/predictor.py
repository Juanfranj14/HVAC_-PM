"""
=============================================================================
STAGES 3-4: DATA MINING & PREDICTION - Modelos ML y Health Index
=============================================================================
Implementa:
  Stage 3 - Data Mining:
    · Detección de anomalías (Isolation Forest, One-Class SVM)
    · Clasificación supervisada de fallos (Random Forest)
    · Análisis de importancia de variables

  Stage 4 - Prediction & Modelling:
    · Índice de Salud del Activo (Health Index, HI ∈ [0, 100])
    · Estimación de Vida Útil Residual (RUL - Remaining Useful Life)
    · Predicción de horizonte de mantenimiento

Arquitectura homologable: AbstractAssetModel → FCUModel | AHUModel | BoilerModel
=============================================================================
"""

import logging
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, accuracy_score
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# Importación opcional de Prophet (no bloquea si no está instalado)
try:
    from prophet import Prophet as _Prophet
    _PROPHET_AVAILABLE = True
except ImportError:
    _PROPHET_AVAILABLE = False
    logger.warning("Prophet no disponible. estimate_rul_prophet() no estará operativo.")


# =============================================================================
# CLASE BASE ABSTRACTA - Interfaz homologable para cualquier activo
# =============================================================================
class AbstractAssetModel(ABC):
    """
    Modelo base para mantenimiento predictivo de activos HVAC.
    Garantiza que cualquier nuevo activo implemente la misma interfaz.
    """

    def __init__(self, asset_type: str, model_dir: Optional[Path] = None):
        self.asset_type  = asset_type
        self.model_dir   = Path(model_dir) if model_dir else Path("models_trained")
        self.classifier  = None
        self.anomaly_det = None
        self.feature_names: list = []
        self.is_trained  = False
        self.metrics: dict = {}

    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> dict:
        """Entrena los modelos del activo. Retorna métricas de evaluación."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> dict:
        """Genera predicciones para nuevos datos. Retorna dict con resultados."""
        pass

    def compute_health_index(self, fault_proba: np.ndarray) -> np.ndarray:
        """
        Calcula el Índice de Salud del Activo (HI ∈ [0, 100]).

        HI = 100 · (1 - P_fault)  donde P_fault es la probabilidad de estar
        en cualquier estado de fallo según el clasificador.

        Interpretación:
          [90, 100] → Excelente (operación normal)
          [75,  90) → Bueno (monitorización reforzada)
          [60,  75) → Advertencia (planificar inspección)
          [45,  60) → Alerta (inspección urgente)
          [ 0,  45) → Crítico (intervención inmediata)
        """
        p_fault = fault_proba[:, 1] if fault_proba.ndim > 1 else fault_proba
        return np.clip(100 * (1 - p_fault), 0, 100)

    def estimate_rul(self, health_index_series: np.ndarray,
                     threshold: float = 60.0,
                     window: int = 60) -> dict:
        """
        Estima la Vida Útil Residual (RUL) mediante regresión lineal
        sobre la tendencia del Health Index en una ventana temporal.

        Args:
            health_index_series: Serie temporal de HI reciente
            threshold:           HI umbral que define "fin de vida útil"
            window:              Ventana de puntos para la regresión

        Returns:
            dict con RUL estimado en timesteps, confianza y estado
        """
        if len(health_index_series) < 5:
            return {"rul_steps": None, "confidence": 0.0, "status": "insufficient_data"}

        recent = health_index_series[-window:]
        x = np.arange(len(recent))
        slope, intercept = np.polyfit(x, recent, 1)

        current_hi = recent[-1]

        if slope >= 0:  # HI estable o mejorando
            return {
                "rul_steps": float("inf"),
                "rul_hours": float("inf"),
                "slope_per_hour": slope,
                "current_hi": float(current_hi),
                "confidence": 0.85,
                "status": "stable"
            }

        # Extrapolación: pasos hasta cruzar el umbral
        if slope < 0:
            steps_to_threshold = (threshold - current_hi) / slope
            if steps_to_threshold < 0:
                steps_to_threshold = 0

            # Confianza basada en R² de la regresión lineal
            residuals = recent - (slope * x + intercept)
            ss_res = np.sum(residuals ** 2)
            ss_tot = np.sum((recent - np.mean(recent)) ** 2)
            r2 = max(0, 1 - ss_res / (ss_tot + 1e-10))

            return {
                "rul_steps": float(steps_to_threshold),
                "rul_hours": float(steps_to_threshold / 60),  # asumiendo 1 muestra/min
                "slope_per_hour": float(slope * 60),
                "current_hi": float(current_hi),
                "confidence": float(r2),
                "status": "degrading"
            }

    def estimate_rul_prophet(
        self,
        health_index_series: np.ndarray,
        freq_minutes: int = 60,
        horizon_steps: int = 168,
        threshold: float = 60.0,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        changepoint_prior_scale: float = 0.15,
    ) -> dict:
        """
        Estima la Vida Útil Residual (RUL) mediante Prophet Forecasting.

        Prophet modela la serie temporal del Health Index como:
            y(t) = g(t) + s(t) + h(t) + ε(t)
        donde g(t) es la tendencia (piecewise linear/logistic), s(t) la
        estacionalidad (Fourier series), h(t) los efectos de días especiales
        y ε(t) el término de error. Esta descomposición es especialmente
        adecuada para series con estacionalidad anual (ciclos calefacción /
        refrigeración) y paradas programadas (fines de semana, vacaciones).

        Ventaja frente a regresión lineal:
          - Captura tendencias no lineales (cambios de pendiente abruptos).
          - Produce intervalos de credibilidad (IC 80 % y IC 95 %) mediante
            simulación Monte Carlo.
          - Robusto ante valores atípicos y datos faltantes.
          - El cruce del umbral se interpola sobre la mediana de la previsión
            y sobre los límites del IC para obtener un RUL optimista/pesimista.

        Args:
            health_index_series : Array 1-D con la serie de HI observado.
            freq_minutes        : Resolución temporal en minutos (default: 60 → horario).
            horizon_steps       : Pasos a pronosticar (default: 168 = 1 semana horaria).
            threshold           : Umbral de HI que define el fin de vida útil (default: 60).
            yearly_seasonality  : Incluir estacionalidad anual (recomendado si hay ≥1 año de datos).
            weekly_seasonality  : Incluir estacionalidad semanal (días laborables vs. fin de semana).
            changepoint_prior_scale : Flexibilidad de la tendencia [0.01, 0.5].

        Returns:
            dict con las siguientes claves:
              - "forecast_df"    : DataFrame Prophet con ds, yhat, yhat_lower, yhat_upper.
              - "rul_median_h"   : RUL en horas basado en la mediana de la previsión.
              - "rul_optimistic_h": RUL optimista (límite superior IC).
              - "rul_pessimistic_h": RUL pesimista (límite inferior IC).
              - "current_hi"     : Último HI observado.
              - "slope_per_hour" : Tasa de degradación media (HI/h) calculada por Prophet.
              - "status"         : "degrading" | "stable" | "critical" | "insufficient_data".
              - "mape_insample"  : Error porcentual absoluto medio en muestra (diagnóstico del ajuste).
              - "prophet_available": Booleano indicando si Prophet estaba disponible.

        Ejemplo de uso:
            hi_series = model.compute_health_index(fault_proba)   # array HI
            rul_info  = model.estimate_rul_prophet(hi_series, freq_minutes=60)
            print(f"RUL mediana: {rul_info['rul_median_h']:.1f} h")
        """
        if not _PROPHET_AVAILABLE:
            return {
                "prophet_available": False,
                "status": "prophet_not_installed",
                "rul_median_h": None,
                "rul_optimistic_h": None,
                "rul_pessimistic_h": None,
                "current_hi": float(health_index_series[-1]) if len(health_index_series) else None,
            }

        N = len(health_index_series)
        if N < 10:
            return {
                "prophet_available": True,
                "status": "insufficient_data",
                "rul_median_h": None,
                "rul_optimistic_h": None,
                "rul_pessimistic_h": None,
                "current_hi": float(health_index_series[-1]) if N else None,
            }

        # ── 1. Construir DataFrame Prophet ──────────────────────────────────────
        freq_str = f"{freq_minutes}min"
        dates = pd.date_range(end=pd.Timestamp.now().floor("h"),
                              periods=N, freq=freq_str)
        df_train = pd.DataFrame({
            "ds": dates,
            "y":  np.clip(health_index_series, 0, 100).astype(float),
        })

        # ── 2. Ajustar modelo Prophet ────────────────────────────────────────────
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _Prophet(
                growth="linear",
                yearly_seasonality=yearly_seasonality,
                weekly_seasonality=weekly_seasonality,
                daily_seasonality=False,
                changepoint_prior_scale=changepoint_prior_scale,
                seasonality_prior_scale=10.0,
                interval_width=0.95,            # IC al 95 %
                mcmc_samples=0,                 # MAP estimation (rápido)
            )
            m.fit(df_train, iter=500)

        # ── 3. Generar previsión ─────────────────────────────────────────────────
        future = m.make_future_dataframe(periods=horizon_steps, freq=freq_str,
                                         include_history=True)
        forecast = m.predict(future)

        # Restringir a [0, 100]
        for col in ["yhat", "yhat_lower", "yhat_upper"]:
            forecast[col] = np.clip(forecast[col], 0, 100)

        # Solo el horizonte futuro
        fc_future = forecast[forecast["ds"] > df_train["ds"].iloc[-1]].copy()

        # ── 4. Calcular RUL como cruce del umbral ────────────────────────────────
        def _steps_to_threshold(series: pd.Series) -> Optional[float]:
            """Interpolación lineal del cruce del umbral en la serie."""
            vals = series.values
            for i in range(len(vals) - 1):
                if vals[i] >= threshold and vals[i + 1] < threshold:
                    # Interpolación lineal entre puntos i e i+1
                    frac = (vals[i] - threshold) / (vals[i] - vals[i + 1])
                    return (i + frac) * freq_minutes / 60.0  # en horas
            if vals[-1] < threshold:
                return 0.0  # ya por debajo del umbral
            return float("inf")   # nunca cruza en el horizonte

        rul_median    = _steps_to_threshold(fc_future["yhat"])
        rul_pessimist = _steps_to_threshold(fc_future["yhat_lower"])
        rul_optimist  = _steps_to_threshold(fc_future["yhat_upper"])

        # ── 5. Tasa de degradación media ────────────────────────────────────────
        if len(fc_future) >= 2:
            slope_h = (fc_future["yhat"].iloc[-1] - fc_future["yhat"].iloc[0]) / \
                      (len(fc_future) * freq_minutes / 60.0)
        else:
            slope_h = 0.0

        current_hi = float(df_train["y"].iloc[-1])

        # ── 6. Estado ───────────────────────────────────────────────────────────
        if current_hi < threshold:
            status = "critical"
        elif slope_h >= -0.01:
            status = "stable"
        else:
            status = "degrading"

        # ── 7. MAPE en muestra (diagnóstico del ajuste) ─────────────────────────
        fc_insample = forecast[forecast["ds"].isin(df_train["ds"])].copy()
        merged      = df_train.merge(fc_insample[["ds","yhat"]], on="ds", how="inner")
        denom       = merged["y"].replace(0, np.nan)
        mape_val    = float(np.nanmean(np.abs((merged["y"] - merged["yhat"]) / denom) * 100))

        logger.info(
            f"  [ProphetRUL] N={N} | HI actual={current_hi:.1f} | "
            f"RUL mediana={rul_median:.1f}h | MAPE in-sample={mape_val:.2f}% | Estado={status}"
        )

        return {
            "prophet_available":  True,
            "forecast_df":        forecast,
            "rul_median_h":       float(rul_median)     if rul_median != float("inf") else None,
            "rul_optimistic_h":   float(rul_optimist)   if rul_optimist != float("inf") else None,
            "rul_pessimistic_h":  float(rul_pessimist)  if rul_pessimist != float("inf") else None,
            "current_hi":         current_hi,
            "slope_per_hour":     float(slope_h),
            "status":             status,
            "mape_insample":      mape_val,
            "prophet_model":      m,
            "df_train":           df_train,
        }

    def save(self, filepath: Optional[Path] = None):
        """Serializa el modelo entrenado en disco."""
        path = filepath or (self.model_dir / f"{self.asset_type}_model.pkl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"  Modelo guardado en: {path}")

    @classmethod
    def load(cls, filepath: Path) -> "AbstractAssetModel":
        """Carga un modelo previamente serializado."""
        with open(filepath, "rb") as f:
            return pickle.load(f)


# =============================================================================
# MODELO FCU - Random Forest Supervisado (LBNL dataset etiquetado)
# =============================================================================
class FCUModel(AbstractAssetModel):
    """
    Modelo predictivo para Fan Coil Units.

    Estrategia: clasificación supervisada multi-clase con Random Forest.
    Dataset: LBNL FDD con 49 escenarios de fallo etiquetados.
    Salida: clase de fallo + probabilidad + Health Index + RUL.
    """

    def __init__(self, model_dir: Optional[Path] = None):
        super().__init__("FCU", model_dir)
        self.classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            class_weight="balanced",   # Compensa desbalanceo entre fallos
            random_state=42,
            n_jobs=-1
        )
        self.anomaly_det = IsolationForest(
            n_estimators=200,
            contamination=0.10,        # ~10% de anomalías esperadas en operación
            random_state=42,
            n_jobs=-1
        )
        # Mapa para agrupar fallos similares en superclases (binario fault/no-fault)
        self.fault_groups = {
            0: "normal",
            **{k: "filtro"        for k in range(1, 4)},
            **{k: "ensuciamiento" for k in range(4, 16)},
            **{k: "valvula"       for k in range(16, 24)},
            **{k: "compuerta"     for k in range(24, 31)},
            28: "sensor",
            29: "ventilador",
            30: "compuerta",
            31: "control",
        }

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[list] = None) -> dict:
        """
        Entrena clasificador RF multi-clase + detector de anomalías.

        Args:
            X: Features preprocesadas (n_samples, n_features)
            y: Etiquetas de fallo (0 = sin fallo, 1-31 = tipo de fallo)
            feature_names: Nombres de las features (para importancia)

        Returns:
            dict con métricas de evaluación en test set
        """
        if feature_names:
            self.feature_names = feature_names

        logger.info(f"\n[FCU Model] Entrenando | {len(X):,} muestras | {len(np.unique(y))} clases")

        # Split estratificado (mantiene proporción de clases)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )

        # ── Clasificador supervisado multi-clase ──────────────────────────
        logger.info("  Entrenando Random Forest clasificador multi-clase...")
        self.classifier.fit(X_train, y_train)

        # ── Detector de anomalías (no supervisado en datos normales) ────────
        X_normal = X_train[y_train == 0]
        if len(X_normal) < 10:
            logger.warning("  Pocas muestras normales; Isolation Forest se entrena con todo X_train")
            X_normal = X_train
        logger.info(f"  Entrenando Isolation Forest en {len(X_normal):,} muestras normales...")
        self.anomaly_det.fit(X_normal)

        # ── Evaluación ──────────────────────────────────────────────────────
        y_pred  = self.classifier.predict(X_test)
        y_proba = self.classifier.predict_proba(X_test)

        # Convertir a binario para calcular AUC
        y_bin = (y_test > 0).astype(int)
        p_fault_bin = 1 - y_proba[:, 0]  # P(cualquier fallo) = 1 - P(clase 0)

        acc    = accuracy_score(y_test, y_pred)
        f1_mac = f1_score(y_test, y_pred, average="macro",  zero_division=0)
        f1_wgt = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        auc    = roc_auc_score(y_bin, p_fault_bin)

        self.metrics = {
            "accuracy":          round(acc, 4),
            "f1_macro":          round(f1_mac, 4),
            "f1_weighted":       round(f1_wgt, 4),
            "roc_auc_binary":    round(auc, 4),
            "n_train":           len(X_train),
            "n_test":            len(X_test),
            "n_classes":         len(np.unique(y)),
            "n_features":        X.shape[1],
        }

        self.is_trained = True

        logger.info(f"  [RESULTADOS FCU]")
        logger.info(f"    Accuracy:     {acc:.4f}")
        logger.info(f"    F1 (macro):   {f1_mac:.4f}")
        logger.info(f"    F1 (wgt):     {f1_wgt:.4f}")
        logger.info(f"    ROC-AUC:      {auc:.4f}")
        logger.info(f"\n{classification_report(y_test, y_pred, zero_division=0)[:800]}")

        # Importancia de features
        self._log_feature_importance(top_n=10)

        return self.metrics

    def predict(self, X: np.ndarray) -> dict:
        """Genera predicciones completas para nuevas observaciones FCU."""
        if not self.is_trained:
            raise RuntimeError("Modelo FCU no entrenado.")

        fault_class = self.classifier.predict(X)
        fault_proba = self.classifier.predict_proba(X)

        # P(fallo) = 1 - P(clase 0 = normal)
        p_fault = 1 - fault_proba[:, 0]
        proba_fault_normal = np.column_stack([1 - p_fault, p_fault])

        # Score anomalía (negativo = más anómalo)
        anomaly_score = self.anomaly_det.score_samples(X)
        is_anomaly    = self.anomaly_det.predict(X)  # -1=anomalía, 1=normal

        health_index = self.compute_health_index(proba_fault_normal)

        return {
            "fault_class":       fault_class,           # Clase específica de fallo
            "fault_proba":       fault_proba,           # Probabilidades multi-clase
            "p_fault":           p_fault,               # P(cualquier fallo)
            "health_index":      health_index,          # HI ∈ [0, 100]
            "anomaly_score":     anomaly_score,         # Score Isolation Forest
            "is_anomaly":        is_anomaly == -1,      # Booleano anomalía
            "fault_group":       [self.fault_groups.get(int(c), "unknown") for c in fault_class],
        }

    def _log_feature_importance(self, top_n: int = 10):
        """Registra las features más discriminativas."""
        if not self.feature_names:
            return
        importances = self.classifier.feature_importances_
        top_idx = np.argsort(importances)[::-1][:top_n]
        logger.info(f"\n  Top {top_n} features más importantes (FCU):")
        for i, idx in enumerate(top_idx):
            name = self.feature_names[idx] if idx < len(self.feature_names) else f"feat_{idx}"
            logger.info(f"    {i+1:2d}. {name:<40} {importances[idx]:.4f}")


# =============================================================================
# MODELO AHU - Random Forest Supervisado (ASHRAE AFDD dataset)
# =============================================================================
class AHUModel(AbstractAssetModel):
    """
    Modelo predictivo para Air Handling Units.

    Estrategia: clasificación binaria fault/no-fault + análisis por reglas ASHRAE.
    Dataset: ASHRAE AFDD Evaluation con ground truth de fallo.
    """

    def __init__(self, model_dir: Optional[Path] = None):
        super().__init__("AHU", model_dir)
        self.classifier = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        self.anomaly_det = IsolationForest(
            n_estimators=150,
            contamination=0.08,
            random_state=42,
            n_jobs=-1
        )
        self.rule_results: Optional[pd.DataFrame] = None

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[list] = None) -> dict:
        """Entrena modelo AHU con clasificación binaria."""
        if feature_names:
            self.feature_names = feature_names

        # Convertir a binario si es multi-clase
        y_bin = (y > 0).astype(int)
        logger.info(f"\n[AHU Model] Entrenando | {len(X):,} muestras | "
                    f"{y_bin.sum():,} con fallo ({y_bin.mean():.1%})")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_bin, test_size=0.20, stratify=y_bin, random_state=42
        )

        self.classifier.fit(X_train, y_train)

        X_normal = X_train[y_train == 0]
        if len(X_normal) < 10:
            logger.warning("  Pocas muestras normales AHU; Isolation Forest entrena con X_train completo")
            X_normal = X_train
        self.anomaly_det.fit(X_normal)

        y_pred  = self.classifier.predict(X_test)
        y_proba = self.classifier.predict_proba(X_test)

        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        # AUC solo si hay ambas clases en test
        try:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        except ValueError:
            auc = float('nan')

        self.metrics = {
            "accuracy":       round(acc, 4),
            "f1_binary":      round(f1, 4),
            "roc_auc":        round(auc, 4) if not np.isnan(auc) else "N/A",
            "n_train":        len(X_train),
            "n_test":         len(X_test),
            "fault_rate_pct": round(y_bin.mean() * 100, 2),
        }
        self.is_trained = True

        logger.info(f"  [RESULTADOS AHU]")
        logger.info(f"    Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        return self.metrics

    def predict(self, X: np.ndarray) -> dict:
        """Genera predicciones para nuevas observaciones AHU."""
        if not self.is_trained:
            raise RuntimeError("Modelo AHU no entrenado.")

        fault_class = self.classifier.predict(X)
        fault_proba = self.classifier.predict_proba(X)
        p_fault     = fault_proba[:, 1]

        anomaly_score = self.anomaly_det.score_samples(X)
        is_anomaly    = self.anomaly_det.predict(X)

        proba_2col = np.column_stack([1 - p_fault, p_fault])
        health_index = self.compute_health_index(proba_2col)

        return {
            "fault_class":   fault_class,
            "fault_proba":   fault_proba,
            "p_fault":       p_fault,
            "health_index":  health_index,
            "anomaly_score": anomaly_score,
            "is_anomaly":    is_anomaly == -1,
        }

    def apply_ashrae_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica reglas diagnósticas de ASHRAE Guideline 36 para FDD.
        Complementa el modelo ML con lógica experta.

        Fallos cubiertos:
          R1: Uso simultáneo calefacción + refrigeración
          R2: Balance de mezcla de aire incorrecto (compuerta OA defectuosa)
          R3: Temperatura impulsión fuera de consigna con válvulas saturadas
          R4: Presión estática fuera de rango con ventilador a máxima velocidad
        """
        rules = pd.DataFrame(index=df.index)

        # R1: Heating and cooling simultaneously active (compuerta control)
        ccv = "AHU: Cooling Coil Valve Control Signal"
        hcv = "AHU: Heating Coil Valve Control Signal"
        if all(c in df.columns for c in [ccv, hcv]):
            rules["rule_R1_simultaneous_HC"] = ((df[ccv] > 10) & (df[hcv] > 10)).astype(int)

        # R2: MAT balance error > 5°F (compuerta OA/retorno defectuosa)
        if "feat_mat_balance_error" in df.columns:
            rules["rule_R2_mat_balance"] = (df["feat_mat_balance_error"].abs() > 5).astype(int)

        # R3: SAT error > 3°F con válvula 100% abierta (batería sucia)
        sat = "AHU: Supply Air Temperature"
        satsp = "AHU: Supply Air Temperature Set Point"
        if all(c in df.columns for c in [sat, satsp, ccv]):
            sat_err = (df[sat] - df[satsp]).abs()
            rules["rule_R3_coil_degraded"] = ((sat_err > 3) & (df[ccv] > 95)).astype(int)

        # R4: Presión estática baja con ventilador a máxima velocidad (filtro obstruido)
        sp   = "AHU: Supply Air Duct Static Pressure"
        spsp = "AHU: Supply Air Duct Static Pressure Set Point"
        fan_speed = "AHU: Supply Air Fan Speed Control Signal"
        if all(c in df.columns for c in [sp, spsp, fan_speed]):
            rules["rule_R4_filter_blocked"] = (
                ((df[spsp] - df[sp]) > 0.2) & (df[fan_speed] > 90)
            ).astype(int)

        rules["any_rule_triggered"] = rules.max(axis=1)
        self.rule_results = rules
        return rules


# =============================================================================
# MODELO CALDERA - Isolation Forest No Supervisado
# =============================================================================
class BoilerModel(AbstractAssetModel):
    """
    Modelo predictivo para calderas.

    Estrategia: detección de anomalías no supervisada (Isolation Forest)
    complementada con umbrales físicos basados en RITE y EN 12953.
    Sin dataset real → se entrena con datos sintéticos hasta que el plan
    de adquisición genere datos medidos del activo.
    """

    # Umbrales físicos para alarmas directas (normativa RITE / EN 12953)
    PHYSICAL_THRESHOLDS = {
        "BOILER_FLUE_CO":     {"max": 100,  "unit": "ppm",   "severity": "critical"},
        "BOILER_GAS_PRESSURE":{"min": 15,   "max": 30, "unit": "mbar", "severity": "critical"},
        "BOILER_SUPPLY_TEMP": {"max": 95,   "unit": "°C",    "severity": "warning"},
        "BOILER_EFFICIENCY":  {"min": 80,   "unit": "%",     "severity": "warning"},
        "BOILER_VIBRATION":   {"max": 4.5,  "unit": "mm/s",  "severity": "warning"},
        "BOILER_FLAME_SIGNAL":{"min": 2.0,  "unit": "µA",    "severity": "critical"},
        "BOILER_FLUE_TEMP":   {"max": 250,  "unit": "°C",    "severity": "warning"},
    }

    def __init__(self, model_dir: Optional[Path] = None):
        super().__init__("BOILER", model_dir)
        self.classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        self.anomaly_det = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        )

    def train(self, X: np.ndarray, y: np.ndarray,
              feature_names: Optional[list] = None) -> dict:
        """Entrena modelos caldera (supervisado con sintéticos + Isolation Forest)."""
        if feature_names:
            self.feature_names = feature_names

        logger.info(f"\n[Boiler Model] Entrenando | {len(X):,} muestras | {len(np.unique(y))} clases")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=42
        )

        # Clasificador supervisado (datos sintéticos)
        self.classifier.fit(X_train, y_train)

        # Isolation Forest sobre operación normal
        X_normal = X_train[y_train == 0]
        if len(X_normal) < 10:
            X_normal = X_train
        self.anomaly_det.fit(X_normal)

        y_pred  = self.classifier.predict(X_test)
        y_proba = self.classifier.predict_proba(X_test)
        y_bin   = (y_test > 0).astype(int)
        p_fault = 1 - y_proba[:, 0]

        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
        try:
            auc = roc_auc_score(y_bin, p_fault)
        except ValueError:
            auc = float('nan')

        self.metrics = {
            "accuracy":    round(acc, 4),
            "f1_macro":    round(f1, 4),
            "roc_auc":     round(auc, 4) if not np.isnan(auc) else "N/A",
            "note":        "Modelo inicial con datos sintéticos - actualizar con datos reales",
            "data_source": "synthetic"
        }
        self.is_trained = True

        logger.info(f"  [RESULTADOS CALDERA (sintético)]")
        logger.info(f"    Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        logger.info("  NOTA: Reentrenar con datos reales del plan de adquisición")
        return self.metrics

    def predict(self, X: np.ndarray) -> dict:
        """Genera predicciones para nuevas observaciones de caldera."""
        if not self.is_trained:
            raise RuntimeError("Modelo Caldera no entrenado.")

        fault_class = self.classifier.predict(X)
        fault_proba = self.classifier.predict_proba(X)
        p_fault     = 1 - fault_proba[:, 0]

        anomaly_score = self.anomaly_det.score_samples(X)
        is_anomaly    = self.anomaly_det.predict(X)

        proba_2col   = np.column_stack([1 - p_fault, p_fault])
        health_index = self.compute_health_index(proba_2col)

        return {
            "fault_class":   fault_class,
            "fault_proba":   fault_proba,
            "p_fault":       p_fault,
            "health_index":  health_index,
            "anomaly_score": anomaly_score,
            "is_anomaly":    is_anomaly == -1,
        }

    def check_physical_thresholds(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Verifica umbrales físicos normativos (RITE / EN 12953).
        Genera alertas directas independientes del modelo ML.
        """
        alerts = pd.DataFrame(index=df.index)
        for var, limits in self.PHYSICAL_THRESHOLDS.items():
            if var not in df.columns:
                continue
            if "max" in limits:
                alerts[f"alert_{var}_high"] = (df[var] > limits["max"]).astype(int)
            if "min" in limits:
                alerts[f"alert_{var}_low"]  = (df[var] < limits["min"]).astype(int)
        alerts["any_physical_alert"] = alerts.max(axis=1)
        return alerts


# =============================================================================
# FUNCIÓN DE CONVENIENCIA - Entrenar todos los modelos
# =============================================================================
def train_all_models(datasets: dict, preprocessed: dict,
                     models_dir: Path) -> Dict[str, AbstractAssetModel]:
    """
    Entrena los modelos para FCU, AHU y Caldera.

    Args:
        datasets:    dict con DataFrames de cada activo
        preprocessed: dict con (X, feature_names) preprocesados
        models_dir:  directorio de salida para los modelos

    Returns:
        dict con modelos entrenados: {"fcu": FCUModel, "ahu": AHUModel, "boiler": BoilerModel}
    """
    logger.info("\n" + "=" * 60)
    logger.info("STAGES 3-4: DATA MINING & PREDICTION")
    logger.info("=" * 60)

    models = {}

    # ── FCU ──────────────────────────────────────────────────────────────────
    if "fcu" in preprocessed:
        X_fcu, feat_fcu = preprocessed["fcu"]["X"], preprocessed["fcu"]["features"]
        y_fcu = datasets["fcu"]["fault_label"].values[:len(X_fcu)]
        fcu_model = FCUModel(model_dir=models_dir)
        fcu_model.train(X_fcu, y_fcu, feature_names=feat_fcu)
        fcu_model.save()
        models["fcu"] = fcu_model

    # ── AHU ──────────────────────────────────────────────────────────────────
    if "ahu" in preprocessed:
        X_ahu, feat_ahu = preprocessed["ahu"]["X"], preprocessed["ahu"]["features"]
        y_ahu = datasets["ahu"]["fault_label"].values[:len(X_ahu)]
        ahu_model = AHUModel(model_dir=models_dir)
        ahu_model.train(X_ahu, y_ahu, feature_names=feat_ahu)
        ahu_model.save()
        models["ahu"] = ahu_model

    # ── Caldera ───────────────────────────────────────────────────────────────
    if "boiler" in preprocessed:
        X_boiler, feat_boiler = preprocessed["boiler"]["X"], preprocessed["boiler"]["features"]
        y_boiler = datasets["boiler"]["fault_label"].values[:len(X_boiler)]
        boiler_model = BoilerModel(model_dir=models_dir)
        boiler_model.train(X_boiler, y_boiler, feature_names=feat_boiler)
        boiler_model.save()
        models["boiler"] = boiler_model

    # Resumen de métricas
    logger.info("\n[RESUMEN DE MÉTRICAS DE MODELOS]")
    for asset, model in models.items():
        logger.info(f"  {asset.upper():<10}: {model.metrics}")

    return models

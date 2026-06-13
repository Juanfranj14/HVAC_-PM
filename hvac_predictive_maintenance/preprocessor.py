"""
=============================================================================
STAGE 2: DATA MANIPULATION - Preprocesado y Transformación
=============================================================================
Implementa el pipeline de preprocesado y feature engineering siguiendo
el framework de mantenimiento predictivo:
  - Filtrado y limpieza de datos
  - Transformación y normalización
  - Ingeniería de características (features derivadas)
  - Generación de features temporales y estadísticas de ventana deslizante

Diseño homologable: AssetPreprocessor configurable por tipo de activo.
=============================================================================
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class AssetPreprocessor:
    """
    Pipeline de preprocesado genérico para activos HVAC.
    Configurable por tipo de activo mediante parámetros de inicialización.
    """

    def __init__(self, asset_type: str, scaler_type: str = "robust"):
        """
        Args:
            asset_type:   "fcu", "ahu" o "boiler"
            scaler_type:  "standard" (Z-score) o "robust" (IQR, recomendado con outliers)
        """
        self.asset_type  = asset_type
        self.scaler_type = scaler_type
        self.scaler      = RobustScaler() if scaler_type == "robust" else StandardScaler()
        self.imputer     = SimpleImputer(strategy="median")
        self.feature_cols: list = []
        self.is_fitted   = False

    # =========================================================================
    # PIPELINE PRINCIPAL
    # =========================================================================
    def fit_transform(self, df: pd.DataFrame, feature_cols: list) -> Tuple[np.ndarray, list]:
        """
        Ajusta el preprocesador y transforma los datos (conjunto de entrenamiento).

        Returns:
            (X_scaled, feature_names_out): Array normalizado + nombres de features
        """
        logger.info(f"[Preprocessor/{self.asset_type.upper()}] fit_transform | {len(df):,} muestras")

        df_clean  = self._clean_data(df, feature_cols)
        df_feat   = self._engineer_features(df_clean, feature_cols)
        all_feats = self._get_all_feature_names(feature_cols, df_feat)

        X = df_feat[all_feats].values
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)

        self.feature_cols = all_feats
        self.is_fitted = True

        logger.info(f"  Features totales tras ingeniería: {len(all_feats)}")
        return X, all_feats

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transforma nuevos datos usando el preprocesador ya ajustado.
        Uso: datos de producción o conjunto de test.
        """
        if not self.is_fitted:
            raise RuntimeError("El preprocesador no ha sido ajustado. Ejecute fit_transform primero.")

        base_cols = [c for c in self.feature_cols if c in df.columns]
        df_clean  = self._clean_data(df, base_cols)
        df_feat   = self._engineer_features(df_clean, base_cols)

        # Asegurar mismas columnas en el mismo orden
        for col in self.feature_cols:
            if col not in df_feat.columns:
                df_feat[col] = 0.0

        X = df_feat[self.feature_cols].values
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        return X

    # =========================================================================
    # ETAPA 2a: FILTRADO Y LIMPIEZA
    # =========================================================================
    def _clean_data(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """
        Limpieza de datos:
        - Eliminación de duplicados temporales
        - Tratamiento de valores fuera de rango físico
        - Manejo de NaN con imputación contextual
        """
        df = df.copy()

        # Nota: no eliminamos duplicados de índice aquí porque el DataFrame
        # combinado de múltiples escenarios de fallo puede tener intencionalmente
        # el mismo timestamp con distinta etiqueta de fallo.
        # Si el índice es DatetimeIndex, ordenar para facilitar rolling posterior.
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()

        # Filtros físicos por tipo de activo
        if self.asset_type == "fcu":
            df = self._apply_fcu_physical_filters(df)
        elif self.asset_type == "ahu":
            df = self._apply_ahu_physical_filters(df)
        elif self.asset_type == "boiler":
            df = self._apply_boiler_physical_filters(df)

        # Clipping estadístico: eliminar outliers extremos (>5 IQR)
        for col in feature_cols:
            if col not in df.columns:
                continue
            if df[col].dtype in [np.float64, np.float32, float]:
                q1, q3 = df[col].quantile([0.01, 0.99])
                iqr = q3 - q1
                lower, upper = q1 - 5 * iqr, q3 + 5 * iqr
                df[col] = df[col].clip(lower=lower, upper=upper)

        return df

    def _apply_fcu_physical_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filtros físicos específicos para Fan Coil Units."""
        # Temperaturas en °F: rango operativo posible
        temp_cols = ["RM_TEMP", "FCU_MAT", "FCU_DAT", "FCU_RAT",
                     "FCU_CLG_EWT", "FCU_CLG_RWT", "FCU_HTG_EWT", "FCU_HTG_RWT", "FCU_OAT"]
        for col in temp_cols:
            if col in df.columns:
                df[col] = df[col].clip(-20, 200)

        # Porcentajes: 0-100%
        pct_cols = ["FCU_CVLV", "FCU_CVLV_DM", "FCU_HVLV", "FCU_HVLV_DM",
                    "FCU_DMPR", "FCU_DMPR_DM", "FCU_SPD",
                    "FCU_MA_HUMD", "FCU_OA_HUMD", "FCU_DA_HUMD", "FCU_RA_HUMD"]
        for col in pct_cols:
            if col in df.columns:
                df[col] = df[col].clip(0, 100)

        # Caudales: no negativos
        flow_cols = ["FCU_CLG_GPM", "FCU_HTG_GPM", "FCU_DA_CFM", "FCU_OA_CFM"]
        for col in flow_cols:
            if col in df.columns:
                df[col] = df[col].clip(lower=0)

        return df

    def _apply_ahu_physical_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filtros físicos específicos para Air Handling Units."""
        temp_cols = [c for c in df.columns if "Temperature" in c]
        for col in temp_cols:
            df[col] = df[col].clip(-20, 200)

        pct_cols = [c for c in df.columns if "Control Signal" in c or "Speed" in c]
        for col in pct_cols:
            df[col] = df[col].clip(0, 100)

        if "AHU: Supply Air Duct Static Pressure" in df.columns:
            df["AHU: Supply Air Duct Static Pressure"] = df["AHU: Supply Air Duct Static Pressure"].clip(0, 5)

        return df

    def _apply_boiler_physical_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filtros físicos específicos para calderas."""
        if "BOILER_SUPPLY_TEMP" in df.columns:
            df["BOILER_SUPPLY_TEMP"] = df["BOILER_SUPPLY_TEMP"].clip(20, 120)
        if "BOILER_EFFICIENCY" in df.columns:
            df["BOILER_EFFICIENCY"] = df["BOILER_EFFICIENCY"].clip(0, 100)
        if "BOILER_FLUE_CO" in df.columns:
            df["BOILER_FLUE_CO"] = df["BOILER_FLUE_CO"].clip(0, 1000)
        if "BOILER_VIBRATION" in df.columns:
            df["BOILER_VIBRATION"] = df["BOILER_VIBRATION"].clip(0, 50)
        return df

    # =========================================================================
    # ETAPA 2b-3a: INGENIERÍA DE CARACTERÍSTICAS
    # =========================================================================
    def _engineer_features(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """
        Genera features derivadas que aumentan la capacidad discriminativa
        de los modelos para detección de fallos.
        """
        df = df.copy()

        if self.asset_type == "fcu":
            df = self._fcu_derived_features(df)
        elif self.asset_type == "ahu":
            df = self._ahu_derived_features(df)
        elif self.asset_type == "boiler":
            df = self._boiler_derived_features(df)

        # Features estadísticas de ventana deslizante (captura tendencias)
        # Se aplican siempre que haya suficientes datos; el índice puede ser entero o datetime.
        numeric_cols = [c for c in feature_cols if c in df.columns
                        and pd.api.types.is_numeric_dtype(df[c])]
        if len(df) > 120:
            df = self._rolling_statistics(df, numeric_cols[:8], windows=[15, 60])

        return df

    def _fcu_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Features derivadas para FCU basadas en balances energéticos y
        relaciones físicas entre variables operacionales.
        """
        eps = 1e-6  # Evitar división por cero

        # Delta T batería fría: ΔT_cooling = DAT - CLG_EWT
        if all(c in df.columns for c in ["FCU_DAT", "FCU_CLG_EWT"]):
            df["feat_delta_T_cooling"] = df["FCU_DAT"] - df["FCU_CLG_EWT"]

        # Delta T batería calor: ΔT_heating = DAT - HTG_EWT
        if all(c in df.columns for c in ["FCU_DAT", "FCU_HTG_EWT"]):
            df["feat_delta_T_heating"] = df["FCU_DAT"] - df["FCU_HTG_EWT"]

        # Eficacia de intercambio de calor frío (NTU approach)
        if all(c in df.columns for c in ["FCU_CLG_RWT", "FCU_CLG_EWT", "FCU_MAT"]):
            denominator = (df["FCU_MAT"] - df["FCU_CLG_EWT"]).abs() + eps
            df["feat_clg_effectiveness"] = (df["FCU_CLG_RWT"] - df["FCU_CLG_EWT"]) / denominator

        # Desviación válvula: diferencia entre señal de mando y posición real
        if all(c in df.columns for c in ["FCU_CVLV", "FCU_CVLV_DM"]):
            df["feat_clg_valve_error"] = (df["FCU_CVLV"] - df["FCU_CVLV_DM"]).abs()
        if all(c in df.columns for c in ["FCU_HVLV", "FCU_HVLV_DM"]):
            df["feat_htg_valve_error"] = (df["FCU_HVLV"] - df["FCU_HVLV_DM"]).abs()

        # Desviación compuerta OA
        if all(c in df.columns for c in ["FCU_DMPR", "FCU_DMPR_DM"]):
            df["feat_damper_error"] = (df["FCU_DMPR"] - df["FCU_DMPR_DM"]).abs()

        # Desviación temperatura ambiente vs consigna
        if all(c in df.columns for c in ["RM_TEMP", "RMCLGSPT"]):
            df["feat_room_dev_cooling"] = df["RM_TEMP"] - df["RMCLGSPT"]
        if all(c in df.columns for c in ["RM_TEMP", "RMHTGSPT"]):
            df["feat_room_dev_heating"] = df["RMHTGSPT"] - df["RM_TEMP"]

        # Ratio caudal de aire (señal de obstrucción de filtro/ventilador)
        if all(c in df.columns for c in ["FCU_DA_CFM", "FCU_SPD"]):
            df["feat_cfm_per_speed"] = df["FCU_DA_CFM"] / (df["FCU_SPD"] + eps)

        # Diferencia temperatura mixta - exterior (señal fuga compuerta)
        if all(c in df.columns for c in ["FCU_MAT", "FCU_OAT", "FCU_RAT"]):
            df["feat_mat_deviation"] = df["FCU_MAT"] - (
                0.1 * df["FCU_OAT"] + 0.9 * df["FCU_RAT"]  # mezcla esperada 10% OA
            )

        return df

    def _ahu_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features derivadas para AHU basadas en diagnóstico ASHRAE."""
        eps = 1e-6

        sat  = "AHU: Supply Air Temperature"
        satsp= "AHU: Supply Air Temperature Set Point"
        oat  = "AHU: Outdoor Air Temperature"
        mat  = "AHU: Mixed Air Temperature"
        rat  = "AHU: Return Air Temperature"
        oasc = "AHU: Outdoor Air Damper Control Signal"
        ccv  = "AHU: Cooling Coil Valve Control Signal"
        hcv  = "AHU: Heating Coil Valve Control Signal"
        sp   = "AHU: Supply Air Duct Static Pressure"
        spsp = "AHU: Supply Air Duct Static Pressure Set Point"

        # Desviación temperatura impulsión vs consigna
        if all(c in df.columns for c in [sat, satsp]):
            df["feat_sat_error"] = df[sat] - df[satsp]

        # Balance mezcla de aire (verifica integridad compuerta OA)
        if all(c in df.columns for c in [mat, oat, rat, oasc]):
            oaf = df[oasc] / 100.0  # fracción de aire exterior
            df["feat_mat_balance_error"] = df[mat] - (oaf * df[oat] + (1 - oaf) * df[rat])

        # Diferencia temperatura exterior vs retorno (régimen económico)
        if all(c in df.columns for c in [oat, rat]):
            df["feat_economizer_potential"] = df[rat] - df[oat]

        # Uso simultáneo calefacción y refrigeración (fallo de control)
        if all(c in df.columns for c in [ccv, hcv]):
            df["feat_simultaneous_heating_cooling"] = (
                (df[ccv] > 10) & (df[hcv] > 10)
            ).astype(float)

        # Desviación presión estática vs consigna
        if all(c in df.columns for c in [sp, spsp]):
            df["feat_static_pressure_error"] = df[sp] - df[spsp]

        return df

    def _boiler_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features derivadas para caldera basadas en análisis de combustión."""
        eps = 1e-6

        # ΔT del intercambiador (degradación por incrustaciones)
        if all(c in df.columns for c in ["BOILER_SUPPLY_TEMP", "BOILER_RETURN_TEMP"]):
            df["feat_delta_T_boiler"] = df["BOILER_SUPPLY_TEMP"] - df["BOILER_RETURN_TEMP"]

        # Temperatura humos sobre temperatura impulsión (incrustaciones/suciedad)
        if all(c in df.columns for c in ["BOILER_FLUE_TEMP", "BOILER_SUPPLY_TEMP"]):
            df["feat_flue_excess"] = df["BOILER_FLUE_TEMP"] - df["BOILER_SUPPLY_TEMP"]

        # Exceso de aire de combustión (a partir de CO₂)
        if "BOILER_FLUE_CO2" in df.columns:
            # Fórmula simplificada para gas natural: EA ≈ (20.9 - CO2%) / CO2% * 100
            co2 = df["BOILER_FLUE_CO2"].clip(1, 20)
            df["feat_excess_air"] = (20.9 - co2) / co2 * 100

        # Ratio CO/CO₂ (indicador de combustión incompleta)
        if all(c in df.columns for c in ["BOILER_FLUE_CO", "BOILER_FLUE_CO2"]):
            df["feat_co_co2_ratio"] = df["BOILER_FLUE_CO"] / (df["BOILER_FLUE_CO2"] * 100 + eps)

        # Potencia térmica relativa (fracción de carga)
        if "BOILER_HEAT_OUTPUT" in df.columns:
            max_power = df["BOILER_HEAT_OUTPUT"].quantile(0.99)
            df["feat_load_fraction"] = df["BOILER_HEAT_OUTPUT"] / (max_power + eps)

        return df

    def _rolling_statistics(self, df: pd.DataFrame, cols: list, windows: list) -> pd.DataFrame:
        """
        Calcula estadísticas en ventana deslizante para capturar tendencias
        de degradación y anomalías persistentes vs. transitorias.
        Nota: se limita a media y std (el cálculo de tendencia via polyfit es
        computacionalmente costoso y se reserva para análisis offline).
        """
        for col in cols:
            if col not in df.columns:
                continue
            series = df[col].ffill()  # pandas 2.x compatible
            for w in windows:
                df[f"{col}_mean_{w}m"] = series.rolling(w, min_periods=1).mean()
                df[f"{col}_std_{w}m"]  = series.rolling(w, min_periods=1).std().fillna(0)
        return df

    def _get_all_feature_names(self, base_cols: list, df: pd.DataFrame) -> list:
        """Retorna todas las features disponibles (base + derivadas)."""
        feat_derived = [c for c in df.columns if c.startswith("feat_")]
        roll_feats   = [c for c in df.columns if "_mean_" in c or "_std_" in c or "_trend_" in c]
        base_available = [c for c in base_cols if c in df.columns]
        all_features = base_available + feat_derived + roll_feats
        # Eliminar duplicados manteniendo orden
        seen = set()
        return [f for f in all_features if not (f in seen or seen.add(f))]


# =============================================================================
# FUNCIÓN DE CONVENIENCIA
# =============================================================================
def preprocess_asset(df: pd.DataFrame, asset_type: str,
                     feature_cols: list) -> Tuple[np.ndarray, list, "AssetPreprocessor"]:
    """
    Preprocesa un dataset de activo HVAC.

    Returns:
        (X_scaled, feature_names, preprocessor_fitted)
    """
    logger.info(f"\n[STAGE 2] Preprocesando {asset_type.upper()} | {len(df):,} muestras")
    preprocessor = AssetPreprocessor(asset_type=asset_type)
    X, feat_names = preprocessor.fit_transform(df, feature_cols)
    logger.info(f"  Salida: array {X.shape} | {len(feat_names)} features")
    return X, feat_names, preprocessor

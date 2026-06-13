"""
=============================================================================
STAGE 2 (v2): PREPROCESADO SIN FUGA DE INFORMACION
=============================================================================
Mejoras respecto a preprocessor.py:

  1. SEPARACION ESCALADO/FEATURES. La ingenieria de features (transformaciones
     deterministas fila a fila) se separa del escalado. El escalado y la
     imputacion se delegan a un Pipeline de scikit-learn que se ajusta UNICAMENTE
     sobre el conjunto de entrenamiento (ver model_v2.build_estimator), eliminando
     la fuga del preprocessor original, que ajustaba RobustScaler/Imputer sobre
     TODO el dataset antes del split.

  2. ROLLING POR GRUPO. Las estadisticas de ventana deslizante se calculan dentro
     de cada grupo (clase/ensayo), evitando que una ventana mezcle filas de
     escenarios distintos en las fronteras de la concatenacion.

  3. CLIPPING SOLO FISICO. Se conservan los limites fisicos por sensor y se elimina
     el recorte estadistico data-driven (q01/q99 sobre todo el dataset), que
     introducia una fuga leve test->train.

  4. FEATURES FCU AMPLIADAS. Se anaden descriptores pensados para separar los
     subtipos de "restriccion de caudal" (filtro, fouling, compuerta, ventilador)
     que en la v1 colapsaban en una sola familia indistinguible.

Diseno homologable con la v1: hereda de AssetPreprocessor y reutiliza sus
formulas fisicas, sobreescribiendo el pipeline para hacerlo leakage-safe.
=============================================================================
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List

from preprocessor import AssetPreprocessor  # reutiliza filtros fisicos y formulas v1

logger = logging.getLogger(__name__)


class AssetFeatureBuilder(AssetPreprocessor):
    """
    Constructor de features SIN escalado. Devuelve un DataFrame con las columnas
    crudas + derivadas + rolling. El escalado/imputacion los aplica despues un
    Pipeline de sklearn ajustado solo en train.
    """

    # ------------------------------------------------------------------ API
    def build_features(self, df: pd.DataFrame, feature_cols: List[str],
                       group_col: Optional[str] = None
                       ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Args:
            df            : DataFrame de entrada (todas las clases concatenadas)
            feature_cols  : columnas crudas de sensor a usar
            group_col     : columna de agrupacion para el rolling (p.ej. 'fault_label'
                            o 'group_id'). Si None, se usa 'fault_label' si existe.
        Returns:
            (df_feat, all_feature_names)
        """
        df_clean = self._clean_physical_only(df, feature_cols)
        if group_col is None:
            group_col = "fault_label" if "fault_label" in df_clean.columns else None
        df_feat = self._engineer_grouped(df_clean, feature_cols, group_col)
        all_feats = self._get_all_feature_names(feature_cols, df_feat)
        return df_feat, all_feats

    # ----------------------------------------------- limpieza solo fisica
    def _clean_physical_only(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Aplica unicamente filtros fisicos por sensor (sin recorte estadistico)."""
        df = df.copy()
        if self.asset_type == "fcu":
            df = self._apply_fcu_physical_filters(df)
        elif self.asset_type == "ahu":
            df = self._apply_ahu_physical_filters(df)
        elif self.asset_type == "boiler":
            df = self._apply_boiler_physical_filters(df)
        return df

    # ------------------------------------- ingenieria con rolling por grupo
    def _engineer_grouped(self, df: pd.DataFrame, feature_cols: List[str],
                          group_col: Optional[str]) -> pd.DataFrame:
        """Features derivadas + rolling calculado dentro de cada grupo."""
        df = df.copy()

        # 1) features derivadas deterministas (fila a fila) -- reutiliza v1
        if self.asset_type == "fcu":
            df = self._fcu_derived_features(df)
            df = self._fcu_extra_features(df)          # <-- nuevas en v2
        elif self.asset_type == "ahu":
            df = self._ahu_derived_features(df)
        elif self.asset_type == "boiler":
            df = self._boiler_derived_features(df)

        # 2) rolling por grupo (no cruza fronteras de clase/ensayo)
        numeric_cols = [c for c in feature_cols if c in df.columns
                        and pd.api.types.is_numeric_dtype(df[c])]
        roll_cols = numeric_cols[:8]
        if group_col and group_col in df.columns and len(df) > 120:
            df = self._rolling_by_group(df, roll_cols, group_col, windows=[15, 60])
        elif len(df) > 120:
            df = self._rolling_statistics(df, roll_cols, windows=[15, 60])

        return df

    def _rolling_by_group(self, df: pd.DataFrame, cols: List[str],
                          group_col: str, windows: List[int]) -> pd.DataFrame:
        """Media/std de ventana deslizante calculadas independientemente por grupo."""
        for col in cols:
            if col not in df.columns:
                continue
            filled = df.groupby(group_col)[col].transform(lambda s: s.ffill())
            tmp = df[[group_col]].copy()
            tmp["_t"] = filled.values
            for w in windows:
                df[f"{col}_mean_{w}m"] = (
                    tmp.groupby(group_col)["_t"]
                       .transform(lambda s: s.rolling(w, min_periods=1).mean()).values
                )
                df[f"{col}_std_{w}m"] = (
                    tmp.groupby(group_col)["_t"]
                       .transform(lambda s: s.rolling(w, min_periods=1).std().fillna(0)).values
                )
        return df

    # ---------------------------------------------- FEATURES FCU NUEVAS (v2)
    def _fcu_extra_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Descriptores adicionales orientados a SEPARAR los subtipos de restriccion
        de caudal de aire, que en la v1 eran indistinguibles. La idea fisica:
        - filtro / fouling aerolico -> caen CFM y la relacion CFM/velocidad
        - fouling lado agua          -> cae la eficacia de la bateria, no el CFM
        - compuerta OA               -> altera el balance de mezcla MAT
        - bloqueo ventilador         -> CFM muy bajo a velocidad alta (no lineal)
        Distintos cocientes hacen estas firmas separables para el arbol.
        """
        eps = 1e-6
        c = df.columns

        # Caudal de aire normalizado por demanda de velocidad (filtro vs ventilador)
        if all(x in c for x in ["FCU_DA_CFM", "FCU_SPD"]):
            spd = df["FCU_SPD"].clip(lower=1)
            df["feat_airflow_eff"] = df["FCU_DA_CFM"] / (spd + eps)

        # Fraccion de aire exterior aparente (firma de fuga de compuerta OA)
        if all(x in c for x in ["FCU_MAT", "FCU_OAT", "FCU_RAT"]):
            denom = (df["FCU_OAT"] - df["FCU_RAT"]).replace(0, np.nan)
            df["feat_oa_fraction_apparent"] = ((df["FCU_MAT"] - df["FCU_RAT"]) / denom).clip(-0.5, 1.5)

        # Eficacia termica de la bateria de frio normalizada por apertura de valvula
        if all(x in c for x in ["FCU_MAT", "FCU_DAT", "FCU_CVLV"]):
            df["feat_clg_output_per_valve"] = (df["FCU_MAT"] - df["FCU_DAT"]) / (df["FCU_CVLV"] + 1.0)

        # Carga del lado de agua (fouling lado agua vs lado aire)
        if all(x in c for x in ["FCU_CLG_GPM", "FCU_CLG_RWT", "FCU_CLG_EWT"]):
            df["feat_water_side_load"] = df["FCU_CLG_GPM"] * (df["FCU_CLG_RWT"] - df["FCU_CLG_EWT"])

        # Error de seguimiento de consigna ambiente (control inestable)
        if all(x in c for x in ["RM_TEMP", "RMCLGSPT", "RMHTGSPT"]):
            mid = (df["RMCLGSPT"] + df["RMHTGSPT"]) / 2.0
            df["feat_setpoint_tracking_err"] = (df["RM_TEMP"] - mid).abs()

        # Variacion de humedad mezcla->impulsion (firma de bateria/fouling agua)
        if all(x in c for x in ["FCU_DA_HUMD", "FCU_MA_HUMD"]):
            df["feat_humidity_swing"] = df["FCU_MA_HUMD"] - df["FCU_DA_HUMD"]

        return df


# =============================================================================
# UTILIDAD: descripcion de la mejora para trazabilidad academica
# =============================================================================
def mejoras_v2() -> str:
    return (
        "preprocessor_v2: (1) escalado/imputacion fuera del fit global -> sin fuga; "
        "(2) rolling por grupo; (3) clipping solo fisico; "
        "(4) +6 features FCU para separar subtipos de restriccion de caudal."
    )

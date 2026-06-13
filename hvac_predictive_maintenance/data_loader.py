"""
=============================================================================
STAGE 1: DATA COLLECTION - Módulo de Carga de Datos
=============================================================================
Carga y etiqueta datos de:
  - LBNL FDD Dataset (FCU/Fan Coils) - 49 escenarios de fallo
  - ASHRAE AFDD Evaluation Dataset (AHU) - 6 tipos de unidades
  - Datos sintéticos para calderas (basados en literatura)

Diseño homologable: clase base AbstractAssetLoader → implementaciones
específicas por tipo de activo.
=============================================================================
"""

import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


# =============================================================================
# CLASE BASE ABSTRACTA - Garantiza homologabilidad del sistema
# =============================================================================
class AbstractAssetLoader(ABC):
    """
    Clase base para cargadores de datos de activos HVAC.
    Cualquier nuevo activo (UTA, CRAC, bomba de calor, etc.) debe
    implementar esta interfaz para integrarse al pipeline.
    """

    def __init__(self, data_dir: Path, asset_type: str):
        self.data_dir = Path(data_dir)
        self.asset_type = asset_type
        self.raw_data: Optional[pd.DataFrame] = None
        self.metadata: dict = {}

    @abstractmethod
    def load(self, **kwargs) -> pd.DataFrame:
        """Carga los datos crudos del activo."""
        pass

    @abstractmethod
    def label_faults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Asigna etiquetas de fallo al DataFrame."""
        pass

    def get_data_summary(self) -> dict:
        """Retorna un resumen estadístico del dataset cargado."""
        if self.raw_data is None:
            return {"status": "No data loaded"}
        return {
            "asset_type": self.asset_type,
            "total_samples": len(self.raw_data),
            "features": list(self.raw_data.columns),
            "date_range": {
                "start": str(self.raw_data.index.min()) if isinstance(self.raw_data.index, pd.DatetimeIndex) else "N/A",
                "end":   str(self.raw_data.index.max()) if isinstance(self.raw_data.index, pd.DatetimeIndex) else "N/A",
            },
            "fault_distribution": self.raw_data["fault_label"].value_counts().to_dict()
                                  if "fault_label" in self.raw_data.columns else {},
            "missing_pct": (self.raw_data.isnull().sum() / len(self.raw_data) * 100).round(2).to_dict(),
        }


# =============================================================================
# LOADER FCU - LBNL FDD Dataset
# Lawrence Berkeley National Laboratory
# =============================================================================
class FCUDataLoader(AbstractAssetLoader):
    """
    Carga el dataset LBNL FDD para Fan Coil Units.

    Estructura del dataset:
    - 49 archivos CSV, uno por escenario de fallo
    - ~525.600 filas por archivo (1 año, intervalo 1 minuto)
    - 30 variables operacionales (temperaturas, caudales, válvulas, etc.)

    Fuente: Lawrence Berkeley National Laboratory (LBNL)
    Referencia: Kim, W. et al. (2018). A Fault Detection and Diagnosis Dataset
                for Fan Coil Units. LBNL Technical Report.
    """

    # Mapa archivo → código de fallo (ver config.py para taxonomía completa)
    FILE_FAULT_MAP = {
        "FCU_FaultFree":                          0,
        "FCU_FilterRestriction_10%":              1,
        "FCU_FilterRestriction_20%":              2,
        "FCU_FilterRestriction_50%":              3,
        "FCU_Fouling_Cooling_Airside_Minor":      4,
        "FCU_Fouling_Cooling_Airside_Moderate":   5,
        "FCU_Fouling_Cooling_Airside_Severe":     6,
        "FCU_Fouling_Cooling_Waterside_Minor":    7,
        "FCU_Fouling_Cooling_Waterside_Moderate": 8,
        "FCU_Fouling_Cooling_Waterside_Severe":   9,
        "FCU_Fouling_Heating_Airside_Minor":      10,
        "FCU_Fouling_Heating_Airside_Moderate":   11,
        "FCU_Fouling_Heating_Airside_Severe":     12,
        "FCU_Fouling_Heating_Waterside_Minor":    13,
        "FCU_Fouling_Heating_Waterside_Moderate": 14,
        "FCU_Fouling_Heating_Waterside_Severe":   15,
        "FCU_VLVLeak_Cooling_20":                 16,
        "FCU_VLVLeak_Cooling_50":                 17,
        "FCU_VLVLeak_Cooling_80":                 18,
        "FCU_VLVLeak_Heating_20":                 19,
        "FCU_VLVLeak_Heating_50":                 20,
        "FCU_VLVLeak_Heating_80":                 21,
        "FCU_VLVStuck_Cooling_0":                 22,
        "FCU_VLVStuck_Cooling_20":                22,
        "FCU_VLVStuck_Cooling_50":                22,
        "FCU_VLVStuck_Cooling_80":                22,
        "FCU_VLVStuck_Cooling_100":               22,
        "FCU_VLVStuck_Heating_0":                 23,
        "FCU_VLVStuck_Heating_20":                23,
        "FCU_VLVStuck_Heating_50":                23,
        "FCU_VLVStuck_Heating_80":                23,
        "FCU_VLVStuck_Heating_100":               23,
        "FCU_OADMPRLeak_20":                      24,
        "FCU_OADMPRLeak_50":                      25,
        "FCU_OADMPRLeak_80":                      26,
        "FCU_OADMPRStuck_0":                      27,
        "FCU_OADMPRStuck_30":                     27,
        "FCU_OADMPRStuck_50":                     27,
        "FCU_OADMPRStuck_80":                     27,
        "FCU_OADMPRStuck_100":                    27,
        "FCU_SensorBias_RMTemp_+2C":              28,
        "FCU_SensorBias_RMTemp_+4C":              28,
        "FCU_SensorBias_RMTemp_-2C":              28,
        "FCU_SensorBias_RMTemp_-4C":              28,
        "FCU_FanOutletBlockage":                  29,
        "FCU_OABlockage":                         30,
        "FCU_Control_CoolingReverse":             31,
        "FCU_Control_HeatingReverse":             31,
        "FCU_Control_Unstable":                   31,
    }

    def __init__(self, data_dir: Path):
        super().__init__(data_dir, "FCU")
        self.features = [
            "FCU_CTRL", "FAN_CTRL", "RM_TEMP", "RMCLGSPT", "RMHTGSPT",
            "FCU_MAT", "FCU_DAT", "FCU_RAT",
            "FCU_CVLV", "FCU_CVLV_DM", "FCU_CLG_GPM", "FCU_CLG_EWT", "FCU_CLG_RWT",
            "FCU_HVLV", "FCU_HVLV_DM", "FCU_HTG_GPM", "FCU_HTG_EWT", "FCU_HTG_RWT",
            "FCU_DA_CFM", "FCU_OA_CFM", "FCU_DMPR", "FCU_DMPR_DM",
            "FCU_SPD", "FCU_OAT", "FCU_WAT",
            "FCU_MA_HUMD", "FCU_OA_HUMD", "FCU_DA_HUMD", "FCU_RA_HUMD"
        ]

    def load(self, max_samples_per_fault: int = 5000,
             fault_filter: Optional[list] = None) -> pd.DataFrame:
        """
        Carga todos los escenarios del dataset LBNL FCU.

        Args:
            max_samples_per_fault: Número máximo de muestras por escenario
                                   (balanceo del dataset). None = todas.
            fault_filter: Lista de códigos de fallo a cargar. None = todos.

        Returns:
            DataFrame combinado con columnas de features + fault_label + fault_file
        """
        csv_files = list(self.data_dir.glob("FCU_*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No se encontraron archivos FCU en: {self.data_dir}")

        logger.info(f"[FCU Loader] Encontrados {len(csv_files)} archivos de escenarios")
        dfs = []

        for fpath in sorted(csv_files):
            stem = fpath.stem
            fault_code = self.FILE_FAULT_MAP.get(stem, -1)

            if fault_code == -1:
                logger.warning(f"  Archivo sin código de fallo asignado: {stem}")
                continue

            if fault_filter is not None and fault_code not in fault_filter:
                continue

            try:
                df = pd.read_csv(fpath, parse_dates=["Datetime"], index_col="Datetime")

                # Filtrar solo durante operación del equipo (FCU_CTRL != 0)
                df = df[df["FCU_CTRL"] != 0].copy()

                # Muestreo balanceado
                if max_samples_per_fault and len(df) > max_samples_per_fault:
                    df = df.sample(n=max_samples_per_fault, random_state=42)

                df["fault_label"] = fault_code
                df["fault_file"]  = stem
                df["asset_type"]  = "FCU"

                # Conservar Datetime como columna (el índice se reseteará al combinar
                # para evitar colisiones de timestamp entre distintos escenarios de fallo)
                df = df.reset_index()
                dfs.append(df)
                logger.info(f"  Cargado: {stem:<45} → fallo={fault_code:2d} | muestras={len(df):>6,}")

            except Exception as e:
                logger.error(f"  Error cargando {stem}: {e}")

        if not dfs:
            raise ValueError("No se cargaron datos FCU. Verificar rutas y filtros.")

        combined = pd.concat(dfs, ignore_index=True)  # índice único entero
        combined = self.label_faults(combined)
        self.raw_data = combined

        logger.info(f"[FCU Loader] Total muestras cargadas: {len(combined):,}")
        logger.info(f"[FCU Loader] Distribución de fallos:\n{combined['fault_label'].value_counts().sort_index()}")
        return combined

    def label_faults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Asigna etiquetas adicionales de severidad y categoría de fallo."""
        from config import FCU_FAULT_TAXONOMY

        df["is_fault"]       = (df["fault_label"] > 0).astype(int)
        df["fault_severity"] = df["fault_label"].map(
            lambda x: FCU_FAULT_TAXONOMY.get(x, {}).get("severity", 0)
        )
        df["fault_category"] = df["fault_label"].map(
            lambda x: FCU_FAULT_TAXONOMY.get(x, {}).get("category", "unknown")
        )
        return df

    def get_feature_columns(self) -> list:
        """Retorna la lista de variables de entrada para los modelos."""
        return [f for f in self.features if f in (self.raw_data.columns if self.raw_data is not None else [])]


# =============================================================================
# LOADER AHU - ASHRAE AFDD Evaluation Dataset
# =============================================================================
class AHUDataLoader(AbstractAssetLoader):
    """
    Carga el dataset ASHRAE AFDD para Air Handling Units.

    Estructura del dataset:
    - 6 archivos CSV (MZVAV-1, MZVAV-2-1, MZVAV-2-2, RTU, SZCAV, SZVAV)
    - Tipos: MZVAV (Multi-Zone VAV), RTU (Rooftop), SZCAV/SZVAV (Single-Zone)
    - 17 variables + columna de ground truth de fallo
    - Resolución: 1 minuto

    Fuente: ASHRAE Research Project RP-1455 / AFDD Evaluation
    Referencia: Dezfouli, M. et al. (2020). ASHRAE AFDD Evaluation Datasets.
    """

    # Archivos con esquema "AHU:" estándar compatible con el modelo
    # RTU se excluye (esquema "RTU:" diferente - 69 variables propias)
    AHU_FILES = {
        "MZVAV-1":   "Multi-Zone VAV (sistema 1)",
        "MZVAV-2-1": "Multi-Zone VAV (sistema 2 - parte 1)",
        "MZVAV-2-2": "Multi-Zone VAV (sistema 2 - parte 2)",
        "SZCAV":     "Single-Zone CAV",
        "SZVAV":     "Single-Zone VAV",
    }
    # RTU disponible como dataset separado (esquema "RTU:" - 69 variables)
    RTU_FILE = "RTU"

    def __init__(self, data_dir: Path):
        super().__init__(data_dir, "AHU")
        # Columnas canónicas (sin espacios extra - se aplica strip() al cargar)
        # Subconjunto común a todos los archivos con esquema AHU estándar
        self.feature_cols = [
            "AHU: Supply Air Temperature",
            "AHU: Outdoor Air Temperature",
            "AHU: Mixed Air Temperature",
            "AHU: Return Air Temperature",
            "AHU: Supply Air Fan Status",
            "AHU: Supply Air Fan Speed Control Signal",
            "AHU: Outdoor Air Damper Control Signal",
            "AHU: Return Air Damper Control Signal",
            "AHU: Cooling Coil Valve Control Signal",
            "AHU: Heating Coil Valve Control Signal",
            "Occupancy Mode Indicator",
        ]
        # Columnas opcionales presentes solo en MZVAV
        self.optional_feature_cols = [
            "AHU: Supply Air Temperature Set Point",
            "AHU: Return Air Fan Status",
            "AHU: Return Air Fan Speed Control Signal",
            "AHU: Supply Air Duct Static Pressure Set Point",
            "AHU: Supply Air Duct Static Pressure",
        ]
        self.target_col = "Fault Detection Ground Truth"

    def load(self, ahu_types: Optional[list] = None,
             max_samples: Optional[int] = None) -> pd.DataFrame:
        """
        Carga los datasets de AHU del ASHRAE AFDD.

        Args:
            ahu_types: Lista de tipos a cargar (p.ej. ["MZVAV-1", "RTU"]).
                       None = todos.
            max_samples: Límite total de muestras. None = todas.

        Returns:
            DataFrame combinado con variables operacionales y ground truth.
        """
        files_to_load = list(self.AHU_FILES.keys()) if ahu_types is None else ahu_types
        dfs = []

        for ahu_id in files_to_load:
            fpath = self.data_dir / f"{ahu_id}.csv"
            if not fpath.exists():
                logger.warning(f"[AHU Loader] Archivo no encontrado: {fpath}")
                continue

            try:
                df = pd.read_csv(fpath, parse_dates=["Datetime"], index_col="Datetime")

                # Normalizar espacios extra en nombres de columna
                # Nota: conservamos la versión canónica sin espacios extras
                df.columns = [c.strip() for c in df.columns]

                df["ahu_type"]    = ahu_id
                df["asset_type"]  = "AHU"
                df["fault_label"] = df[self.target_col].fillna(0).astype(int)

                if max_samples and len(df) > max_samples:
                    df = df.sample(n=max_samples, random_state=42)

                dfs.append(df)
                logger.info(f"  Cargado: {ahu_id:<12} ({self.AHU_FILES[ahu_id]}) | muestras={len(df):>7,} | fallos={df['fault_label'].sum():>5,}")

            except Exception as e:
                logger.error(f"  Error cargando AHU {ahu_id}: {e}")

        if not dfs:
            raise ValueError("No se cargaron datos AHU. Verificar rutas.")

        combined = pd.concat(dfs, ignore_index=False)
        combined = self.label_faults(combined)
        self.raw_data = combined

        logger.info(f"[AHU Loader] Total muestras: {len(combined):,}")
        return combined

    def label_faults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Asigna etiqueta binaria de fallo (0=normal, 1=fallo)."""
        df["is_fault"]       = (df["fault_label"] > 0).astype(int)
        df["fault_severity"] = df["fault_label"].apply(lambda x: min(int(x), 3) if x > 0 else 0)
        df["fault_category"] = "ahu_fault"
        return df

    def get_feature_columns(self) -> list:
        """Retorna columnas de features disponibles en el dataset cargado."""
        if self.raw_data is None:
            return self.feature_cols
        # Combinar columnas obligatorias y opcionales disponibles
        all_possible = self.feature_cols + self.optional_feature_cols
        return [c for c in all_possible if c in self.raw_data.columns]


# =============================================================================
# LOADER CALDERA - Datos Sintéticos + Esquema de Adquisición Futura
# =============================================================================
class BoilerDataLoader(AbstractAssetLoader):
    """
    Genera datos sintéticos para calderas basados en modelos físicos
    y rangos paramétricos de la literatura (ASHRAE, EN 15378, UNE 100155).

    Metodología:
    1. Estado normal: distribuciones gaussianas alrededor de valores nominales
    2. Fallos: perturbaciones estadísticas específicas por tipo de avería
    3. Degradación progresiva: tendencias temporales que simulan envejecimiento

    Nota: Este módulo se sustituirá por datos reales cuando se implante
    el plan de adquisición de sensores (ver acquisition_plan.py).
    """

    FAULT_PROFILES = {
        0: "normal",
        1: "fouling_heat_exchanger",    # Incrustaciones intercambiador
        2: "burner_misfire",            # Fallo de encendido quemador
        3: "flue_blockage",             # Obstrucción vía de humos
        4: "gas_pressure_anomaly",      # Anomalía presión gas
        5: "pump_degradation",          # Degradación bomba circulación
        6: "flame_instability",         # Inestabilidad de llama
    }

    def __init__(self, data_dir: Optional[Path] = None):
        super().__init__(data_dir or Path("."), "BOILER")

    def load(self, n_samples: int = 50000, fault_ratio: float = 0.20,
             random_state: int = 42) -> pd.DataFrame:
        """
        Genera dataset sintético de caldera.

        Args:
            n_samples:    Número total de muestras a generar
            fault_ratio:  Fracción de muestras con fallo (0.20 = 20%)
            random_state: Semilla para reproducibilidad

        Returns:
            DataFrame con variables operacionales sintéticas + etiquetas
        """
        rng = np.random.default_rng(random_state)
        logger.info(f"[Boiler Loader] Generando {n_samples:,} muestras sintéticas (fault_ratio={fault_ratio:.0%})")

        n_normal = int(n_samples * (1 - fault_ratio))
        n_fault  = n_samples - n_normal
        dfs = []

        # ── Datos normales ──────────────────────────────────────────────────
        df_normal = self._generate_normal_operation(rng, n_normal)
        df_normal["fault_label"] = 0
        dfs.append(df_normal)

        # ── Datos con fallo (distribuidos entre tipos) ───────────────────────
        fault_types = list(self.FAULT_PROFILES.keys())[1:]  # excluir 0 (normal)
        n_per_fault = n_fault // len(fault_types)

        for fault_code in fault_types:
            df_f = self._generate_fault_data(rng, n_per_fault, fault_code)
            df_f["fault_label"] = fault_code
            dfs.append(df_f)

        combined = pd.concat(dfs, ignore_index=True)
        combined = combined.sample(frac=1, random_state=random_state).reset_index(drop=True)
        combined = self.label_faults(combined)
        combined["asset_type"] = "BOILER"

        # Índice temporal sintético (muestreo 30 segundos)
        combined.index = pd.date_range("2024-01-01", periods=len(combined), freq="30s")

        self.raw_data = combined
        logger.info(f"[Boiler Loader] Dataset generado: {len(combined):,} muestras")
        logger.info(f"[Boiler Loader] Distribución fallos: {combined['fault_label'].value_counts().sort_index().to_dict()}")
        return combined

    def _generate_normal_operation(self, rng, n: int) -> pd.DataFrame:
        """Genera muestras de operación normal con variación estacional."""
        hour = rng.integers(0, 24, n)
        month = rng.integers(1, 13, n)
        is_winter = np.isin(month, [11, 12, 1, 2, 3]).astype(float)
        is_occupied = ((hour >= 7) & (hour <= 22)).astype(float)

        supply_base = 75 + 5 * is_winter
        return pd.DataFrame({
            "BOILER_SUPPLY_TEMP":    rng.normal(supply_base, 1.5, n),
            "BOILER_RETURN_TEMP":    rng.normal(supply_base - 10, 1.2, n),
            "BOILER_FLOW_RATE":      rng.normal(8 * is_occupied + 3 * (1-is_occupied), 0.5, n).clip(0),
            "BOILER_GAS_PRESSURE":   rng.normal(20, 0.5, n),
            "BOILER_FLUE_TEMP":      rng.normal(120, 8, n),
            "BOILER_FLUE_CO2":       rng.normal(9.5, 0.4, n).clip(6, 13),
            "BOILER_FLUE_CO":        rng.exponential(5, n).clip(0, 30),
            "BOILER_EFFICIENCY":     rng.normal(93, 1.5, n).clip(85, 99),
            "BOILER_BURNER_CYCLES":  rng.poisson(2, n).clip(0, 6).astype(float),
            "BOILER_WATER_PRESSURE": rng.normal(2.0, 0.1, n),
            "BOILER_FLAME_SIGNAL":   rng.normal(6, 0.5, n).clip(2, 10),
            "BOILER_AMBIENT_TEMP":   rng.normal(20, 3, n),
            "BOILER_VIBRATION":      rng.exponential(0.8, n).clip(0, 3),
            "BOILER_HEAT_OUTPUT":    rng.normal(180 * is_occupied + 50 * (1-is_occupied), 20, n).clip(0),
        })

    def _generate_fault_data(self, rng, n: int, fault_code: int) -> pd.DataFrame:
        """Genera datos con perfil de fallo específico."""
        base = self._generate_normal_operation(rng, n)

        if fault_code == 1:    # Fouling intercambiador (pérdida eficiencia gradual)
            base["BOILER_EFFICIENCY"]  *= rng.uniform(0.80, 0.92, n)
            base["BOILER_FLUE_TEMP"]   += rng.uniform(20, 50, n)
            base["BOILER_SUPPLY_TEMP"] -= rng.uniform(3, 8, n)

        elif fault_code == 2:  # Fallo quemador (arranques múltiples, CO elevado)
            base["BOILER_BURNER_CYCLES"] += rng.uniform(3, 8, n)
            base["BOILER_FLUE_CO"]       += rng.exponential(80, n).clip(0, 300)
            base["BOILER_FLAME_SIGNAL"]  -= rng.uniform(1, 3, n)

        elif fault_code == 3:  # Obstrucción vía de humos (T° humos elevada)
            base["BOILER_FLUE_TEMP"]   += rng.uniform(40, 100, n)
            base["BOILER_EFFICIENCY"]  -= rng.uniform(8, 20, n)
            base["BOILER_FLUE_CO2"]    += rng.uniform(1, 4, n)

        elif fault_code == 4:  # Anomalía presión gas
            direction = rng.choice([-1, 1], n)
            base["BOILER_GAS_PRESSURE"] += direction * rng.uniform(3, 7, n)
            base["BOILER_EFFICIENCY"]   -= rng.uniform(3, 10, n)

        elif fault_code == 5:  # Degradación bomba circulación
            base["BOILER_FLOW_RATE"]     *= rng.uniform(0.60, 0.85, n)
            base["BOILER_VIBRATION"]     += rng.uniform(2, 5, n)
            base["BOILER_SUPPLY_TEMP"]   += rng.uniform(5, 15, n)  # sobrecalentamiento

        elif fault_code == 6:  # Inestabilidad llama
            base["BOILER_FLAME_SIGNAL"]  -= rng.uniform(2, 5, n)
            base["BOILER_FLUE_CO"]       += rng.exponential(40, n).clip(0, 200)
            base["BOILER_BURNER_CYCLES"] += rng.uniform(1, 4, n)

        return base.clip(lower=0)  # No hay valores negativos físicamente posibles

    def label_faults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Asigna categorías y severidades a los fallos sintéticos."""
        severity_map = {0: 0, 1: 2, 2: 3, 3: 2, 4: 2, 5: 2, 6: 3}
        category_map = {
            0: "normal", 1: "ensuciamiento", 2: "quemador",
            3: "vias_humos", 4: "gas", 5: "bomba", 6: "llama"
        }
        df["is_fault"]       = (df["fault_label"] > 0).astype(int)
        df["fault_severity"] = df["fault_label"].map(severity_map).fillna(1)
        df["fault_category"] = df["fault_label"].map(category_map).fillna("unknown")
        return df


# =============================================================================
# FUNCIÓN DE CONVENIENCIA
# =============================================================================
def load_all_assets(fcu_dir: Path, ahu_dir: Path,
                    fcu_samples: int = 5000,
                    boiler_samples: int = 50000) -> dict:
    """
    Carga todos los activos HVAC en un solo paso.

    Returns:
        dict con claves 'fcu', 'ahu', 'boiler' → DataFrames correspondientes
    """
    logger.info("=" * 60)
    logger.info("STAGE 1: DATA COLLECTION - Iniciando carga de activos HVAC")
    logger.info("=" * 60)

    datasets = {}

    # Fan Coil Units (LBNL)
    fcu_loader = FCUDataLoader(fcu_dir)
    datasets["fcu"] = fcu_loader.load(max_samples_per_fault=fcu_samples)
    datasets["fcu_loader"] = fcu_loader

    # Air Handling Units (ASHRAE)
    ahu_loader = AHUDataLoader(ahu_dir)
    datasets["ahu"] = ahu_loader.load()
    datasets["ahu_loader"] = ahu_loader

    # Calderas (sintético)
    boiler_loader = BoilerDataLoader()
    datasets["boiler"] = boiler_loader.load(n_samples=boiler_samples)
    datasets["boiler_loader"] = boiler_loader

    logger.info("\n[DATA COLLECTION COMPLETADA]")
    for asset, df in [("FCU", datasets["fcu"]), ("AHU", datasets["ahu"]), ("Caldera", datasets["boiler"])]:
        logger.info(f"  {asset:<10}: {len(df):>8,} muestras | {df['fault_label'].nunique()} clases de fallo")

    return datasets

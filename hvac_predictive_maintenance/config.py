"""
=============================================================================
HVAC PREDICTIVE MAINTENANCE SYSTEM - CONFIGURATION MODULE
=============================================================================
TFM: Desarrollo de un Plan de Mantenimiento Integral Basado en Datos para
     Instalaciones de Climatización mediante Técnicas de Machine Learning

Framework base: Data-driven Predictive Maintenance Pipeline (5 etapas)
  Stage 1: Data Collection
  Stage 2: Data Manipulation
  Stage 3: Data Mining
  Stage 4: Prediction & Modelling
  Stage 5: Maintenance Scheduling

Fuentes de datos iniciales:
  - LBNL FDD Dataset (FCU) - Lawrence Berkeley National Laboratory
  - ASHRAE RP-1043 / AFDD Evaluation Dataset (AHU)

Author: Juan Francisco Jácome
=============================================================================
"""

from pathlib import Path

# =============================================================================
# RUTAS DE DATOS (ajustar según entorno de despliegue)
# =============================================================================
BASE_DIR = Path(__file__).parent.parent

# Rutas a los datasets de investigación (fuente inicial)
LBNL_FCU_DIR = BASE_DIR / "datasets" / "LBNL_FDD_Dataset_FCU"
ASHRAE_AHU_DIR = BASE_DIR / "datasets" / "ASHRAE_AFDD_AHU"
ASHRAE_CHILLER_DIR = BASE_DIR / "datasets" / "ASHRAE_RP1043_Chiller"

# Ruta de salida de modelos entrenados
MODELS_DIR = BASE_DIR / "models_trained"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

# =============================================================================
# TAXONOMÍA DE FALLOS - Fan Coil Units (FCU)
# Basada en LBNL FDD Dataset (Lawrence Berkeley National Laboratory)
# =============================================================================
FCU_FAULT_TAXONOMY = {
    0:  {"code": "FAULT_FREE",                   "label": "Sin fallo",                       "severity": 0, "category": "normal"},
    1:  {"code": "FILTER_RESTRICTION_MINOR",      "label": "Restricción de filtro (10%)",     "severity": 1, "category": "filtro"},
    2:  {"code": "FILTER_RESTRICTION_MODERATE",   "label": "Restricción de filtro (20%)",     "severity": 2, "category": "filtro"},
    3:  {"code": "FILTER_RESTRICTION_SEVERE",     "label": "Restricción de filtro (50%)",     "severity": 3, "category": "filtro"},
    4:  {"code": "FOULING_CLG_AIRSIDE_MINOR",     "label": "Ensuciamiento bat.fría aire (leve)",   "severity": 1, "category": "ensuciamiento"},
    5:  {"code": "FOULING_CLG_AIRSIDE_MODERATE",  "label": "Ensuciamiento bat.fría aire (mod.)",   "severity": 2, "category": "ensuciamiento"},
    6:  {"code": "FOULING_CLG_AIRSIDE_SEVERE",    "label": "Ensuciamiento bat.fría aire (severo)", "severity": 3, "category": "ensuciamiento"},
    7:  {"code": "FOULING_CLG_WATERSIDE_MINOR",   "label": "Ensuciamiento bat.fría agua (leve)",   "severity": 1, "category": "ensuciamiento"},
    8:  {"code": "FOULING_CLG_WATERSIDE_MODERATE","label": "Ensuciamiento bat.fría agua (mod.)",   "severity": 2, "category": "ensuciamiento"},
    9:  {"code": "FOULING_CLG_WATERSIDE_SEVERE",  "label": "Ensuciamiento bat.fría agua (severo)", "severity": 3, "category": "ensuciamiento"},
    10: {"code": "FOULING_HTG_AIRSIDE_MINOR",     "label": "Ensuciamiento bat.calor aire (leve)",  "severity": 1, "category": "ensuciamiento"},
    11: {"code": "FOULING_HTG_AIRSIDE_MODERATE",  "label": "Ensuciamiento bat.calor aire (mod.)",  "severity": 2, "category": "ensuciamiento"},
    12: {"code": "FOULING_HTG_AIRSIDE_SEVERE",    "label": "Ensuciamiento bat.calor aire (severo)","severity": 3, "category": "ensuciamiento"},
    13: {"code": "FOULING_HTG_WATERSIDE_MINOR",   "label": "Ensuciamiento bat.calor agua (leve)",  "severity": 1, "category": "ensuciamiento"},
    14: {"code": "FOULING_HTG_WATERSIDE_MODERATE","label": "Ensuciamiento bat.calor agua (mod.)",  "severity": 2, "category": "ensuciamiento"},
    15: {"code": "FOULING_HTG_WATERSIDE_SEVERE",  "label": "Ensuciamiento bat.calor agua (severo)","severity": 3, "category": "ensuciamiento"},
    16: {"code": "VLV_LEAK_COOLING_20",           "label": "Fuga válvula enfriamiento (20%)",      "severity": 1, "category": "valvula"},
    17: {"code": "VLV_LEAK_COOLING_50",           "label": "Fuga válvula enfriamiento (50%)",      "severity": 2, "category": "valvula"},
    18: {"code": "VLV_LEAK_COOLING_80",           "label": "Fuga válvula enfriamiento (80%)",      "severity": 3, "category": "valvula"},
    19: {"code": "VLV_LEAK_HEATING_20",           "label": "Fuga válvula calefacción (20%)",       "severity": 1, "category": "valvula"},
    20: {"code": "VLV_LEAK_HEATING_50",           "label": "Fuga válvula calefacción (50%)",       "severity": 2, "category": "valvula"},
    21: {"code": "VLV_LEAK_HEATING_80",           "label": "Fuga válvula calefacción (80%)",       "severity": 3, "category": "valvula"},
    22: {"code": "VLV_STUCK_COOLING",             "label": "Válvula enfriamiento bloqueada",       "severity": 3, "category": "valvula"},
    23: {"code": "VLV_STUCK_HEATING",             "label": "Válvula calefacción bloqueada",        "severity": 3, "category": "valvula"},
    24: {"code": "DAMPER_LEAK_20",                "label": "Fuga compuerta OA (20%)",              "severity": 1, "category": "compuerta"},
    25: {"code": "DAMPER_LEAK_50",                "label": "Fuga compuerta OA (50%)",              "severity": 2, "category": "compuerta"},
    26: {"code": "DAMPER_LEAK_80",                "label": "Fuga compuerta OA (80%)",              "severity": 3, "category": "compuerta"},
    27: {"code": "DAMPER_STUCK",                  "label": "Compuerta OA bloqueada",               "severity": 3, "category": "compuerta"},
    28: {"code": "SENSOR_BIAS_ROOM_TEMP",         "label": "Desviación sensor T° ambiente",        "severity": 2, "category": "sensor"},
    29: {"code": "FAN_OUTLET_BLOCKAGE",           "label": "Bloqueo salida ventilador",            "severity": 3, "category": "ventilador"},
    30: {"code": "OA_BLOCKAGE",                   "label": "Bloqueo entrada aire exterior",        "severity": 3, "category": "compuerta"},
    31: {"code": "CONTROL_FAULT",                 "label": "Fallo de control (inversión/inestable)","severity": 2, "category": "control"},
}

# Mapa: nombre de archivo CSV → código de fallo
FCU_FILE_FAULT_MAP = {
    "FCU_FaultFree":                     0,
    "FCU_FilterRestriction_10%":         1,
    "FCU_FilterRestriction_20%":         2,
    "FCU_FilterRestriction_50%":         3,
    "FCU_Fouling_Cooling_Airside_Minor": 4,
    "FCU_Fouling_Cooling_Airside_Moderate": 5,
    "FCU_Fouling_Cooling_Airside_Severe":   6,
    "FCU_Fouling_Cooling_Waterside_Minor":  7,
    "FCU_Fouling_Cooling_Waterside_Moderate": 8,
    "FCU_Fouling_Cooling_Waterside_Severe":   9,
    "FCU_Fouling_Heating_Airside_Minor":   10,
    "FCU_Fouling_Heating_Airside_Moderate":11,
    "FCU_Fouling_Heating_Airside_Severe":  12,
    "FCU_Fouling_Heating_Waterside_Minor": 13,
    "FCU_Fouling_Heating_Waterside_Moderate": 14,
    "FCU_Fouling_Heating_Waterside_Severe":   15,
    "FCU_VLVLeak_Cooling_20": 16,
    "FCU_VLVLeak_Cooling_50": 17,
    "FCU_VLVLeak_Cooling_80": 18,
    "FCU_VLVLeak_Heating_20": 19,
    "FCU_VLVLeak_Heating_50": 20,
    "FCU_VLVLeak_Heating_80": 21,
    "FCU_VLVStuck_Cooling_0":   22, "FCU_VLVStuck_Cooling_20": 22,
    "FCU_VLVStuck_Cooling_50":  22, "FCU_VLVStuck_Cooling_80": 22,
    "FCU_VLVStuck_Cooling_100": 22,
    "FCU_VLVStuck_Heating_0":   23, "FCU_VLVStuck_Heating_20": 23,
    "FCU_VLVStuck_Heating_50":  23, "FCU_VLVStuck_Heating_80": 23,
    "FCU_VLVStuck_Heating_100": 23,
    "FCU_OADMPRLeak_20": 24, "FCU_OADMPRLeak_50": 25, "FCU_OADMPRLeak_80": 26,
    "FCU_OADMPRStuck_0":  27, "FCU_OADMPRStuck_30": 27,
    "FCU_OADMPRStuck_50": 27, "FCU_OADMPRStuck_80": 27,
    "FCU_OADMPRStuck_100":27,
    "FCU_SensorBias_RMTemp_+2C": 28, "FCU_SensorBias_RMTemp_+4C": 28,
    "FCU_SensorBias_RMTemp_-2C": 28, "FCU_SensorBias_RMTemp_-4C": 28,
    "FCU_FanOutletBlockage":     29,
    "FCU_OABlockage":            30,
    "FCU_Control_CoolingReverse": 31,
    "FCU_Control_HeatingReverse": 31,
    "FCU_Control_Unstable":       31,
}

# =============================================================================
# VARIABLES FCU - Descripción y umbrales de operación normal
# =============================================================================
FCU_VARIABLE_SCHEMA = {
    "FCU_CTRL":     {"desc": "Estado de control FCU (0=off, 1=calef., 2=enf.)", "unit": "enum",   "sensor": "BMS/SCADA"},
    "FAN_CTRL":     {"desc": "Estado ventilador (0=parado, 1=marcha)",           "unit": "enum",   "sensor": "BMS/SCADA"},
    "RM_TEMP":      {"desc": "Temperatura ambiente de la sala",                  "unit": "°F",     "sensor": "Sonda T° sala",   "range": [60, 85]},
    "RMCLGSPT":     {"desc": "Consigna de refrigeración de sala",                "unit": "°F",     "sensor": "Termostato"},
    "RMHTGSPT":     {"desc": "Consigna de calefacción de sala",                  "unit": "°F",     "sensor": "Termostato"},
    "FCU_MAT":      {"desc": "Temperatura de mezcla de aire (MAT)",              "unit": "°F",     "sensor": "Sonda T° mezcla", "range": [40, 90]},
    "FCU_DAT":      {"desc": "Temperatura de impulsión (DAT)",                   "unit": "°F",     "sensor": "Sonda T° impulsión","range": [40, 90]},
    "FCU_RAT":      {"desc": "Temperatura de retorno de aire (RAT)",             "unit": "°F",     "sensor": "Sonda T° retorno","range": [60, 85]},
    "FCU_CVLV":     {"desc": "Señal real válvula enfriamiento (%)",              "unit": "%",      "sensor": "Actuador válvula", "range": [0, 100]},
    "FCU_CVLV_DM":  {"desc": "Señal de mando válvula enfriamiento (%)",          "unit": "%",      "sensor": "BMS"},
    "FCU_CLG_GPM":  {"desc": "Caudal agua enfriamiento",                         "unit": "GPM",    "sensor": "Caudalímetro",    "range": [0, 10]},
    "FCU_CLG_EWT":  {"desc": "Temperatura entrada agua enfriamiento",            "unit": "°F",     "sensor": "Sonda T° agua",   "range": [40, 55]},
    "FCU_CLG_RWT":  {"desc": "Temperatura retorno agua enfriamiento",            "unit": "°F",     "sensor": "Sonda T° agua",   "range": [50, 65]},
    "FCU_HVLV":     {"desc": "Señal real válvula calefacción (%)",               "unit": "%",      "sensor": "Actuador válvula", "range": [0, 100]},
    "FCU_HVLV_DM":  {"desc": "Señal de mando válvula calefacción (%)",           "unit": "%",      "sensor": "BMS"},
    "FCU_HTG_GPM":  {"desc": "Caudal agua calefacción",                          "unit": "GPM",    "sensor": "Caudalímetro",    "range": [0, 10]},
    "FCU_HTG_EWT":  {"desc": "Temperatura entrada agua calefacción",             "unit": "°F",     "sensor": "Sonda T° agua",   "range": [120, 160]},
    "FCU_HTG_RWT":  {"desc": "Temperatura retorno agua calefacción",             "unit": "°F",     "sensor": "Sonda T° agua",   "range": [110, 150]},
    "FCU_DA_CFM":   {"desc": "Caudal de impulsión de aire",                      "unit": "CFM",    "sensor": "Sonda caudal aire","range": [0, 500]},
    "FCU_OA_CFM":   {"desc": "Caudal de aire exterior",                          "unit": "CFM",    "sensor": "Sonda caudal aire","range": [0, 100]},
    "FCU_DMPR":     {"desc": "Posición real compuerta OA (%)",                   "unit": "%",      "sensor": "Actuador compuerta","range": [0, 100]},
    "FCU_DMPR_DM":  {"desc": "Señal de mando compuerta OA (%)",                  "unit": "%",      "sensor": "BMS"},
    "FCU_SPD":      {"desc": "Velocidad ventilador (% VFD)",                     "unit": "%",      "sensor": "Variador/BMS",     "range": [0, 100]},
    "FCU_OAT":      {"desc": "Temperatura exterior (OAT)",                       "unit": "°F",     "sensor": "Sonda T° exterior"},
    "FCU_WAT":      {"desc": "Temperatura de rocío del agua",                    "unit": "°F",     "sensor": "Sonda T° agua"},
    "FCU_MA_HUMD":  {"desc": "Humedad relativa aire mezcla",                     "unit": "%HR",    "sensor": "Sonda HR"},
    "FCU_OA_HUMD":  {"desc": "Humedad relativa aire exterior",                   "unit": "%HR",    "sensor": "Sonda HR"},
    "FCU_DA_HUMD":  {"desc": "Humedad relativa impulsión",                       "unit": "%HR",    "sensor": "Sonda HR"},
    "FCU_RA_HUMD":  {"desc": "Humedad relativa retorno",                         "unit": "%HR",    "sensor": "Sonda HR"},
}

# =============================================================================
# VARIABLES AHU - Descripción y umbrales
# =============================================================================
AHU_VARIABLE_SCHEMA = {
    "AHU: Supply Air Temperature":              {"desc": "Temperatura impulsión AHU",          "unit": "°F", "range": [50, 75]},
    "AHU: Supply Air Temperature Set Point":    {"desc": "Consigna temperatura impulsión",     "unit": "°F"},
    "AHU: Outdoor Air Temperature":             {"desc": "Temperatura exterior",               "unit": "°F"},
    "AHU: Mixed Air Temperature":               {"desc": "Temperatura mezcla",                 "unit": "°F", "range": [40, 90]},
    "AHU: Return Air Temperature":              {"desc": "Temperatura retorno",                "unit": "°F", "range": [65, 80]},
    "AHU: Supply Air Fan Status":               {"desc": "Estado ventilador impulsión",        "unit": "enum"},
    "AHU: Return Air Fan Status":               {"desc": "Estado ventilador retorno",          "unit": "enum"},
    "AHU: Supply Air Fan Speed Control Signal": {"desc": "Señal velocidad ventilador impulsión","unit": "%"},
    "AHU: Return Air Fan Speed Control Signal": {"desc": "Señal velocidad ventilador retorno", "unit": "%"},
    "AHU: Outdoor Air Damper Control Signal":   {"desc": "Señal compuerta aire exterior",      "unit": "%", "range": [0, 100]},
    "AHU: Return Air Damper Control Signal":    {"desc": "Señal compuerta retorno",            "unit": "%", "range": [0, 100]},
    "AHU: Cooling Coil Valve Control Signal":   {"desc": "Señal válvula batería frío",         "unit": "%", "range": [0, 100]},
    "AHU: Heating Coil Valve Control Signal":   {"desc": "Señal válvula batería calor",        "unit": "%", "range": [0, 100]},
    "AHU: Supply Air Duct Static Pressure Set Point": {"desc": "Consigna presión conducto",   "unit": "inWC"},
    "AHU: Supply Air Duct Static Pressure":     {"desc": "Presión estática conducto impulsión","unit": "inWC", "range": [0.5, 2.5]},
    "Occupancy Mode Indicator":                 {"desc": "Indicador modo ocupación",           "unit": "enum"},
    "Fault Detection Ground Truth":             {"desc": "Etiqueta fallo AFDD (ground truth)", "unit": "enum"},
}

# =============================================================================
# ESQUEMA DE VARIABLES PARA CALDERAS
# (Sin dataset inicial - fuente: literatura ASHRAE/EN 15378)
# =============================================================================
BOILER_VARIABLE_SCHEMA = {
    # Variables medibles con sensores estándar
    "BOILER_SUPPLY_TEMP":     {"desc": "Temperatura agua impulsión",           "unit": "°C", "range": [60, 90],  "sensor": "PT100/Termopar", "priority": "critical"},
    "BOILER_RETURN_TEMP":     {"desc": "Temperatura agua retorno",             "unit": "°C", "range": [40, 70],  "sensor": "PT100/Termopar", "priority": "critical"},
    "BOILER_FLOW_RATE":       {"desc": "Caudal agua circuito primario",        "unit": "m³/h","range": [2, 20],   "sensor": "Caudalímetro ultrasónico","priority": "high"},
    "BOILER_GAS_PRESSURE":    {"desc": "Presión gas entrada",                  "unit": "mbar","range": [18, 25],  "sensor": "Presostato gas",  "priority": "critical"},
    "BOILER_FLUE_TEMP":       {"desc": "Temperatura gases de combustión",      "unit": "°C", "range": [80, 200], "sensor": "Termopar tipo K",  "priority": "high"},
    "BOILER_FLUE_CO2":        {"desc": "Concentración CO₂ en gases de humos",  "unit": "%",  "range": [8, 12],   "sensor": "Analizador combustión","priority": "high"},
    "BOILER_FLUE_CO":         {"desc": "Concentración CO en gases de humos",   "unit": "ppm","range": [0, 50],   "sensor": "Sensor electroquímico","priority": "critical"},
    "BOILER_EFFICIENCY":      {"desc": "Rendimiento térmico calculado",        "unit": "%",  "range": [85, 99],  "sensor": "Calculado",        "priority": "high"},
    "BOILER_BURNER_CYCLES":   {"desc": "Ciclos de encendido/hora",             "unit": "cyc/h","range": [0, 6],  "sensor": "Contador BMS",     "priority": "medium"},
    "BOILER_WATER_PRESSURE":  {"desc": "Presión agua circuito",                "unit": "bar","range": [1.5, 3],  "sensor": "Manómetro/Presostato","priority": "high"},
    "BOILER_FLAME_SIGNAL":    {"desc": "Señal de llama (ionización)",          "unit": "µA", "range": [2, 10],   "sensor": "Electrodo ionización","priority": "critical"},
    "BOILER_AMBIENT_TEMP":    {"desc": "Temperatura sala de calderas",         "unit": "°C", "range": [5, 40],   "sensor": "Sonda T° ambiente","priority": "low"},
    "BOILER_VIBRATION":       {"desc": "Vibración quemador/bomba",             "unit": "mm/s","range": [0, 4.5], "sensor": "Acelerómetro",     "priority": "medium"},
    "BOILER_HEAT_OUTPUT":     {"desc": "Potencia térmica real",                "unit": "kW", "range": [0, 500],  "sensor": "Calculado",        "priority": "high"},
    # Fallos objetivo para modelo predictivo
    "_fault_types": [
        "fouling_heat_exchanger", "burner_misfire", "flue_blockage",
        "gas_pressure_anomaly", "pump_degradation", "flame_instability",
        "scale_buildup", "sensor_drift"
    ]
}

# =============================================================================
# PARÁMETROS DE MODELOS ML
# =============================================================================
ML_CONFIG = {
    "fcu": {
        "model_type": "random_forest",          # Supervisado - datos LBNL etiquetados
        "n_estimators": 200,
        "max_depth": 15,
        "test_size": 0.2,
        "random_state": 42,
        "sample_size_per_fault": 5000,          # Muestras por escenario de fallo (balanceo)
        "health_index_window": 60,              # Ventana temporal (minutos) para Health Index
        "rul_threshold_hi": 70,                 # Health Index < 70 → alerta mantenimiento
        "rul_threshold_critical": 50,           # Health Index < 50 → intervención urgente
    },
    "ahu": {
        "model_type": "random_forest",          # Supervisado - ground truth ASHRAE
        "n_estimators": 150,
        "max_depth": 12,
        "test_size": 0.2,
        "random_state": 42,
        "health_index_window": 30,
        "rul_threshold_hi": 70,
        "rul_threshold_critical": 50,
    },
    "boiler": {
        "model_type": "isolation_forest",       # No supervisado - sin dataset inicial
        "contamination": 0.05,                  # 5% de anomalías esperadas
        "n_estimators": 200,
        "random_state": 42,
        "health_index_window": 120,             # Ventana 2h para calderas
        "rul_threshold_hi": 75,
        "rul_threshold_critical": 55,
    },
}

# =============================================================================
# CONFIGURACIÓN DE MANTENIMIENTO
# Umbrales de decisión y prioridades según RITE y EN 13306
# =============================================================================
MAINTENANCE_CONFIG = {
    "health_index_bands": {
        "excellent": (90, 100, "Verde",    "Operación normal - mantenimiento preventivo programado"),
        "good":      (75,  90, "Verde-Amarillo", "Monitorización reforzada"),
        "warning":   (60,  75, "Amarillo", "Planificar inspección en 30 días"),
        "alert":     (45,  60, "Naranja",  "Inspección en 7 días - posible intervención"),
        "critical":  ( 0,  45, "Rojo",     "Intervención inmediata requerida"),
    },
    "maintenance_actions": {
        "filtro":        {"action": "Limpieza/sustitución de filtros",      "interval_days": 90},
        "ensuciamiento": {"action": "Limpieza de baterías de intercambio",  "interval_days": 180},
        "valvula":       {"action": "Inspección y reparación de válvulas",  "interval_days": 365},
        "compuerta":     {"action": "Revisión mecanismo compuertas",        "interval_days": 365},
        "sensor":        {"action": "Calibración/sustitución de sondas",    "interval_days": 365},
        "ventilador":    {"action": "Revisión ventilador y correas",        "interval_days": 180},
        "control":       {"action": "Revisión sistema de control BMS",      "interval_days": 365},
        "general":       {"action": "Inspección general del equipo",        "interval_days": 90},
    }
}

# =============================================================================
# PLAN DE ADQUISICIÓN DE DATOS FUTURA
# Protocolos y frecuencias de muestreo recomendadas
# =============================================================================
DATA_ACQUISITION_PLAN = {
    "fcu": {
        "sampling_rate_seconds": 60,            # 1 muestra/minuto (homologable con LBNL)
        "protocols": ["BACnet/IP", "Modbus TCP", "MQTT", "OPC-UA"],
        "bms_integration": True,
        "edge_processing": False,
        "cloud_sync": True,
        "data_retention_days": 365 * 3,         # 3 años de datos históricos
        "variables_priority": {
            "critical": ["RM_TEMP", "FCU_DAT", "FCU_MAT", "FCU_CVLV", "FCU_HVLV"],
            "high":     ["FCU_CLG_GPM", "FCU_HTG_GPM", "FCU_DA_CFM", "FAN_CTRL"],
            "medium":   ["FCU_MA_HUMD", "FCU_RA_HUMD", "FCU_DMPR", "FCU_SPD"],
        }
    },
    "ahu": {
        "sampling_rate_seconds": 60,
        "protocols": ["BACnet/IP", "Modbus TCP", "OPC-UA"],
        "bms_integration": True,
        "edge_processing": True,
        "cloud_sync": True,
        "data_retention_days": 365 * 3,
        "variables_priority": {
            "critical": ["Supply Air Temperature", "Mixed Air Temperature", "Outdoor Air Temperature"],
            "high":     ["Cooling Coil Valve", "Heating Coil Valve", "Static Pressure"],
            "medium":   ["Fan Speed", "Damper Signal", "Occupancy Mode"],
        }
    },
    "boiler": {
        "sampling_rate_seconds": 30,            # Más frecuente - seguridad crítica
        "protocols": ["Modbus RTU", "BACnet MSTP", "MQTT", "4-20mA + DAQ"],
        "bms_integration": True,
        "edge_processing": True,                # Procesamiento local por seguridad
        "cloud_sync": True,
        "data_retention_days": 365 * 5,         # 5 años - normativa
        "variables_priority": {
            "critical": ["BOILER_SUPPLY_TEMP", "BOILER_GAS_PRESSURE", "BOILER_FLUE_CO", "BOILER_FLAME_SIGNAL"],
            "high":     ["BOILER_RETURN_TEMP", "BOILER_EFFICIENCY", "BOILER_FLUE_TEMP", "BOILER_WATER_PRESSURE"],
            "medium":   ["BOILER_VIBRATION", "BOILER_BURNER_CYCLES", "BOILER_AMBIENT_TEMP"],
        }
    }
}

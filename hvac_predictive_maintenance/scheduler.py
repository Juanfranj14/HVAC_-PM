"""
=============================================================================
STAGE 5: MAINTENANCE SCHEDULING - Planificación de Mantenimiento
=============================================================================
Implementa el módulo de toma de decisiones de mantenimiento integrando:

  Track superior (Data-driven):
    · Health Index (HI) → estado actual del activo
    · RUL (Remaining Useful Life) → horizonte de intervención

  Track inferior (Experience-driven):
    · Reglas de mantenimiento preventivo periódico (EN 13306, RITE)
    · Conocimiento experto codificado en prioridades de acción
    · Integración con inspecciones periódicas

Salida: Órdenes de Trabajo (OT) priorizadas con urgencia y acción recomendada
=============================================================================
"""

import logging
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, List, Dict
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMERACIONES Y ESTRUCTURAS DE DATOS
# =============================================================================
class Priority(Enum):
    """Prioridad de intervención de mantenimiento."""
    CRITICAL  = 1   # Intervención inmediata (< 24h)
    HIGH      = 2   # Intervención urgente (< 7 días)
    MEDIUM    = 3   # Planificar en 30 días
    LOW       = 4   # Mantenimiento preventivo programado (próximo ciclo)
    MONITOR   = 5   # Solo monitorización reforzada


class MaintenanceType(Enum):
    """Tipo de acción de mantenimiento."""
    CORRECTIVE  = "correctivo"    # Reparación de fallo activo
    PREDICTIVE  = "predictivo"    # Acción antes de fallo (basada en HI/RUL)
    PREVENTIVE  = "preventivo"    # Mantenimiento periódico programado
    INSPECTION  = "inspeccion"    # Inspección técnica sin intervención


@dataclass
class WorkOrder:
    """
    Orden de Trabajo (OT) generada por el sistema de mantenimiento predictivo.
    Compatible con sistemas GMAO/CMMS (Maximo, SAP PM, eMaint).
    """
    # Identificación
    ot_id:           str
    asset_type:      str             # "FCU", "AHU", "BOILER"
    asset_id:        str             # Identificador del activo específico
    created_at:      str             # Timestamp de generación

    # Diagnóstico
    health_index:    float           # HI actual [0-100]
    rul_hours:       Optional[float] # Vida útil residual estimada (horas)
    fault_class:     int             # Código de fallo detectado
    fault_label:     str             # Descripción del fallo
    fault_category:  str             # Categoría del fallo
    anomaly_score:   float           # Score de anomalía (Isolation Forest)
    confidence:      float           # Confianza de la predicción [0-1]

    # Planificación
    priority:        str             # CRITICAL, HIGH, MEDIUM, LOW, MONITOR
    maintenance_type: str            # correctivo, predictivo, preventivo
    action:          str             # Descripción de la acción recomendada
    deadline_date:   str             # Fecha límite de intervención
    estimated_hours: float           # Horas de trabajo estimadas

    # Trazabilidad
    triggered_by:    str             # "ML_model", "physical_threshold", "ASHRAE_rule", "schedule"
    model_version:   str = "1.0"
    data_source:     str = "research_db"  # Fuente del dataset inicial

    # Contexto adicional
    notes:           List[str] = field(default_factory=list)
    related_variables: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


# =============================================================================
# MOTOR DE DECISIÓN DE MANTENIMIENTO
# =============================================================================
class MaintenanceDecisionEngine:
    """
    Motor de decisión que integra los outputs del modelo ML con reglas
    de mantenimiento basadas en experiencia (track inferior del framework).

    Implementa la lógica del framework híbrido:
      · Data-driven (HI + RUL) → cuándo intervenir
      · Experience-driven (reglas + periodicidad) → qué hacer y cómo
    """

    # Bandas del Health Index → prioridad de intervención
    HI_BANDS = [
        (90, 100, Priority.MONITOR,   "Operación excelente"),
        (75,  90, Priority.LOW,       "Monitorización reforzada"),
        (60,  75, Priority.MEDIUM,    "Planificar inspección en 30 días"),
        (45,  60, Priority.HIGH,      "Inspección urgente en 7 días"),
        ( 0,  45, Priority.CRITICAL,  "Intervención inmediata requerida"),
    ]

    # Acciones recomendadas por categoría de fallo
    FAULT_ACTIONS = {
        "filtro": {
            "action":           "Inspección, limpieza y/o sustitución de filtros",
            "estimated_hours":  1.5,
            "maintenance_type": MaintenanceType.PREDICTIVE,
        },
        "ensuciamiento": {
            "action":           "Limpieza de baterías de intercambio (aire y/o agua)",
            "estimated_hours":  3.0,
            "maintenance_type": MaintenanceType.PREDICTIVE,
        },
        "valvula": {
            "action":           "Inspección, purga y reparación/sustitución de válvulas",
            "estimated_hours":  2.5,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "no_condensables": {
            "action":           "Purga de incondensables y verificación del circuito frigorífico",
            "estimated_hours":  2.5,
            "maintenance_type": MaintenanceType.PREDICTIVE,
        },
        "compuerta": {
            "action":           "Revisión mecanismo actuador de compuerta y estanqueidad",
            "estimated_hours":  2.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "sensor": {
            "action":           "Calibración y/o sustitución de sondas de temperatura",
            "estimated_hours":  1.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "ventilador": {
            "action":           "Inspección ventilador, rodamientos, correas y motor",
            "estimated_hours":  2.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "control": {
            "action":           "Revisión lógica de control BMS y actuadores",
            "estimated_hours":  2.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "quemador": {
            "action":           "Inspección y ajuste del quemador (analítica combustión)",
            "estimated_hours":  4.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "vias_humos": {
            "action":           "Limpieza de vías de humos y análisis de combustión",
            "estimated_hours":  5.0,
            "maintenance_type": MaintenanceType.PREDICTIVE,
        },
        "gas": {
            "action":           "Verificación presión gas y ajuste válvula reguladora",
            "estimated_hours":  2.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "bomba": {
            "action":           "Inspección bomba: rodamientos, sello mecánico, caudal",
            "estimated_hours":  3.0,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "llama": {
            "action":           "Inspección electrodo de ionización y sistema de control llama",
            "estimated_hours":  2.5,
            "maintenance_type": MaintenanceType.CORRECTIVE,
        },
        "ahu_fault": {
            "action":           "Diagnóstico AHU: baterías, compuertas, presostatos y control",
            "estimated_hours":  3.0,
            "maintenance_type": MaintenanceType.PREDICTIVE,
        },
        "normal": {
            "action":           "Mantenimiento preventivo periódico según RITE",
            "estimated_hours":  1.0,
            "maintenance_type": MaintenanceType.PREVENTIVE,
        },
        "unknown": {
            "action":           "Inspección general y diagnóstico técnico completo",
            "estimated_hours":  2.0,
            "maintenance_type": MaintenanceType.INSPECTION,
        },
    }

    def __init__(self):
        self.ot_counter  = 0
        self.work_orders: List[WorkOrder] = []

    def _get_priority_from_hi(self, hi: float) -> tuple:
        """Determina prioridad e interpretación a partir del Health Index."""
        for lo, hi_max, priority, interpretation in self.HI_BANDS:
            if lo <= hi < hi_max:
                return priority, interpretation
        return Priority.CRITICAL, "Health Index fuera de rango"

    def _compute_deadline(self, priority: Priority, rul_hours: Optional[float]) -> str:
        """Calcula la fecha límite de intervención."""
        now = datetime.now()
        if priority == Priority.CRITICAL:
            deadline = now + timedelta(hours=24)
        elif priority == Priority.HIGH:
            deadline = now + timedelta(days=7)
        elif priority == Priority.MEDIUM:
            deadline = now + timedelta(days=30)
        elif priority == Priority.LOW:
            deadline = now + timedelta(days=90)
        else:
            deadline = now + timedelta(days=180)

        # Si el RUL es más restrictivo, ajustar deadline
        if rul_hours and rul_hours != float("inf") and rul_hours > 0:
            rul_deadline = now + timedelta(hours=rul_hours * 0.75)  # 25% margen
            if rul_deadline < deadline:
                deadline = rul_deadline

        return deadline.strftime("%Y-%m-%d %H:%M")

    def generate_work_order(self,
                            asset_type: str,
                            asset_id: str,
                            prediction: dict,
                            fault_taxonomy: dict,
                            rul_result: Optional[dict] = None,
                            triggered_by: str = "ML_model",
                            extra_notes: Optional[List[str]] = None) -> Optional[WorkOrder]:
        """
        Genera una Orden de Trabajo a partir de la predicción del modelo.

        Args:
            asset_type:   Tipo de activo ("FCU", "AHU", "BOILER")
            asset_id:     Identificador del activo (p.ej. "FCU-UAH-001")
            prediction:   Dict de salida del modelo (health_index, fault_class, etc.)
            fault_taxonomy: Mapa código → descripción de fallo
            rul_result:   Dict con estimación RUL (opcional)
            triggered_by: Origen del disparo ("ML_model", "physical_threshold", etc.)
            extra_notes:  Notas adicionales para la OT

        Returns:
            WorkOrder generada, o None si el activo está en estado óptimo
        """
        hi           = float(np.mean(prediction["health_index"]))
        fault_class  = int(prediction["fault_class"][0]) if len(prediction["fault_class"]) > 0 else 0
        fault_info   = fault_taxonomy.get(fault_class, {"label": "Desconocido", "category": "unknown"})
        fault_label  = fault_info.get("label",    "Desconocido")
        fault_cat    = fault_info.get("category", "unknown")
        p_fault_mean = float(np.mean(prediction.get("p_fault", [0])))
        anom_score   = float(np.mean(prediction.get("anomaly_score", [0])))

        priority, interpretation = self._get_priority_from_hi(hi)

        # Suprimir OT en estado MONITOR si no hay anomalía
        is_anomaly = bool(np.any(prediction.get("is_anomaly", [False])))
        if priority == Priority.MONITOR and not is_anomaly and fault_class == 0:
            return None

        # RUL
        rul_hours = None
        rul_confidence = 0.0
        if rul_result and rul_result.get("status") == "degrading":
            rul_hours      = rul_result.get("rul_hours")
            rul_confidence = rul_result.get("confidence", 0.0)

        # Acción recomendada
        fault_action = self.FAULT_ACTIONS.get(fault_cat, self.FAULT_ACTIONS["unknown"])

        # Construir notas
        notes = extra_notes or []
        notes.append(f"Health Index actual: {hi:.1f}/100 — {interpretation}")
        notes.append(f"Probabilidad fallo: {p_fault_mean:.1%}")
        if rul_hours and rul_hours != float("inf"):
            notes.append(f"RUL estimado: {rul_hours:.0f} horas (confianza: {rul_confidence:.0%})")
        if is_anomaly:
            notes.append(f"Anomalía detectada por Isolation Forest (score: {anom_score:.3f})")

        # Crear OT
        self.ot_counter += 1
        ot = WorkOrder(
            ot_id            = f"OT-{asset_type}-{self.ot_counter:05d}",
            asset_type       = asset_type,
            asset_id         = asset_id,
            created_at       = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            health_index     = round(hi, 2),
            rul_hours        = round(rul_hours, 1) if rul_hours else None,
            fault_class      = fault_class,
            fault_label      = fault_label,
            fault_category   = fault_cat,
            anomaly_score    = round(anom_score, 4),
            confidence       = round(p_fault_mean, 4),
            priority         = priority.name,
            maintenance_type = fault_action["maintenance_type"].value,
            action           = fault_action["action"],
            deadline_date    = self._compute_deadline(priority, rul_hours),
            estimated_hours  = fault_action["estimated_hours"],
            triggered_by     = triggered_by,
            notes            = notes,
        )
        self.work_orders.append(ot)
        return ot

    def get_maintenance_schedule(self) -> pd.DataFrame:
        """
        Retorna el plan de mantenimiento completo como DataFrame,
        ordenado por prioridad y fecha límite.
        """
        if not self.work_orders:
            return pd.DataFrame(columns=["ot_id", "asset_id", "priority",
                                         "deadline_date", "action", "health_index"])

        rows = [ot.to_dict() for ot in self.work_orders]
        df = pd.DataFrame(rows)

        # Ordenar por prioridad (CRITICAL primero) y fecha límite
        priority_order = {"CRITICAL": 1, "HIGH": 2, "MEDIUM": 3, "LOW": 4, "MONITOR": 5}
        df["priority_num"] = df["priority"].map(priority_order)
        df = df.sort_values(["priority_num", "deadline_date"]).drop("priority_num", axis=1)

        return df

    def print_maintenance_summary(self):
        """Imprime un resumen ejecutivo del estado de mantenimiento."""
        schedule = self.get_maintenance_schedule()
        if schedule.empty:
            logger.info("[SCHEDULER] Todos los activos en estado óptimo. Sin OTs generadas.")
            return

        logger.info("\n" + "=" * 70)
        logger.info("STAGE 5: MAINTENANCE SCHEDULING - PLAN DE MANTENIMIENTO")
        logger.info("=" * 70)
        logger.info(f"Total órdenes de trabajo generadas: {len(schedule)}")
        logger.info(f"\nDistribución por prioridad:")
        for prio, count in schedule["priority"].value_counts().items():
            logger.info(f"  {prio:<12}: {count} OT(s)")

        logger.info(f"\nÓrdenes de trabajo críticas y urgentes:")
        critical = schedule[schedule["priority"].isin(["CRITICAL", "HIGH"])]
        for _, ot in critical.iterrows():
            logger.info(f"\n  OT: {ot['ot_id']}")
            logger.info(f"  Activo:     {ot['asset_id']} ({ot['asset_type']})")
            logger.info(f"  HI:         {ot['health_index']:.1f}/100")
            logger.info(f"  Prioridad:  {ot['priority']}")
            logger.info(f"  Fallo:      {ot['fault_label']}")
            logger.info(f"  Acción:     {ot['action']}")
            logger.info(f"  Fecha lím.: {ot['deadline_date']}")
            for note in ot.get("notes", []):
                logger.info(f"  · {note}")

        logger.info("=" * 70)


# =============================================================================
# PLAN DE MANTENIMIENTO PREVENTIVO PERIÓDICO
# Basado en RITE (Real Decreto 1027/2007) y EN 13306
# =============================================================================
class PreventiveMaintenanceSchedule:
    """
    Gestiona el plan de mantenimiento preventivo periódico basado en
    normativa RITE, EN 13306 y recomendaciones de fabricantes.

    Complementa el track data-driven con el track experience-driven
    del framework de mantenimiento predictivo.
    """

    RITE_SCHEDULE = {
        "FCU": [
            {"task": "Limpieza de filtros",                    "interval_months": 1,  "priority": Priority.LOW},
            {"task": "Inspección visual y funcional general",  "interval_months": 3,  "priority": Priority.LOW},
            {"task": "Limpieza baterías enfriamiento",         "interval_months": 6,  "priority": Priority.LOW},
            {"task": "Limpieza baterías calefacción",          "interval_months": 12, "priority": Priority.LOW},
            {"task": "Verificación válvulas y actuadores",     "interval_months": 12, "priority": Priority.LOW},
            {"task": "Lubricación rodamientos ventilador",     "interval_months": 12, "priority": Priority.LOW},
            {"task": "Calibración sondas de temperatura",      "interval_months": 24, "priority": Priority.LOW},
        ],
        "AHU": [
            {"task": "Inspección y limpieza de filtros",              "interval_months": 1,  "priority": Priority.LOW},
            {"task": "Verificación compuertas y actuadores",          "interval_months": 3,  "priority": Priority.LOW},
            {"task": "Limpieza baterías de intercambio",              "interval_months": 6,  "priority": Priority.LOW},
            {"task": "Revisión correas y tensores",                   "interval_months": 6,  "priority": Priority.LOW},
            {"task": "Verificación presostatos y sondas",             "interval_months": 6,  "priority": Priority.LOW},
            {"task": "Inspección bandejas de condensados y drenajes", "interval_months": 6,  "priority": Priority.LOW},
            {"task": "Revisión general motor/rodamientos/acoplamientos","interval_months":12, "priority": Priority.LOW},
            {"task": "Prueba de estanqueidad conductos",              "interval_months": 24, "priority": Priority.LOW},
        ],
        "BOILER": [
            {"task": "Revisión visual y operacional diaria",           "interval_months": 0.03,"priority": Priority.LOW},
            {"task": "Análisis de combustión y ajuste quemador",       "interval_months": 6,  "priority": Priority.MEDIUM},
            {"task": "Limpieza hogar y vías de humos",                 "interval_months": 6,  "priority": Priority.MEDIUM},
            {"task": "Revisión electrodos encendido e ionización",     "interval_months": 12, "priority": Priority.MEDIUM},
            {"task": "Revisión válvula gas y elementos de seguridad",  "interval_months": 12, "priority": Priority.HIGH},
            {"task": "Limpieza y revisión intercambiador primario",    "interval_months": 12, "priority": Priority.MEDIUM},
            {"task": "Revisión bomba circulación y válvulas hidráulicas","interval_months":12,"priority": Priority.MEDIUM},
            {"task": "Prueba válvula seguridad y presostatos",         "interval_months": 6,  "priority": Priority.HIGH},
            {"task": "Análisis agua y tratamiento (pH, dureza)",       "interval_months": 6,  "priority": Priority.MEDIUM},
            {"task": "Certificación oficial caldera (normativa RITE)", "interval_months": 24, "priority": Priority.HIGH},
        ],
    }

    def generate_preventive_schedule(self, asset_type: str,
                                     last_maintenance_dates: Optional[dict] = None,
                                     reference_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Genera el calendario de mantenimiento preventivo para un tipo de activo.

        Args:
            asset_type:             "FCU", "AHU" o "BOILER"
            last_maintenance_dates: dict {tarea: última_fecha_realizada}
            reference_date:         Fecha de referencia (por defecto: hoy)

        Returns:
            DataFrame con el calendario de tareas preventivas ordenado por fecha
        """
        ref = reference_date or datetime.now()
        tasks = self.RITE_SCHEDULE.get(asset_type.upper(), [])
        rows = []

        for task in tasks:
            interval_months = task["interval_months"]
            last_done = None

            if last_maintenance_dates:
                last_done = last_maintenance_dates.get(task["task"])

            if last_done:
                next_due = last_done + timedelta(days=interval_months * 30.44)
            else:
                next_due = ref + timedelta(days=interval_months * 30.44)

            overdue = next_due < ref
            rows.append({
                "task":             task["task"],
                "interval_months":  interval_months,
                "next_due_date":    next_due.strftime("%Y-%m-%d"),
                "priority":         task["priority"].name,
                "overdue":          overdue,
                "days_until_due":   (next_due - ref).days,
            })

        df = pd.DataFrame(rows)
        return df.sort_values("days_until_due")

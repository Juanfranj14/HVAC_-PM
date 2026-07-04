# -*- coding: utf-8 -*-
"""Stage 5 (v2) — Cuadro de mando de mantenimiento usando las RUL REALES de Prophet
por activo (make_prophet_assets) y el HI real de cada activo (make_hi_fig).
Genera figures/v2_dashboard_stage5.png con las 4 órdenes de trabajo priorizadas."""
import pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from scheduler import MaintenanceDecisionEngine

F = Path(__file__).resolve().parent.parent / "figures"   # <raíz>/figures (portátil)

# HI real (mediana de la clase Normal = salud operativa) por activo
def hi_normal_median(key):
    d = pickle.load(open(F/f"res_{key}.pkl","rb"))
    classes=list(d["classes"]); proba=np.asarray(d["proba"]); y=np.asarray(d["y_true"])
    i0=classes.index(0); hi=100*proba[:,i0]
    return float(min(99.0, np.median(hi[y==0])))

HI = {k: hi_normal_median(k) for k in ["fcu","chiller","ahu","boiler"]}

# RUL de Prophet por activo (de make_prophet_assets); FCU arranca <60 -> urgente
RUL = {"fcu": 12.0, "chiller": 220.0, "ahu": 84.0, "boiler": 397.0}

# Estado actual representativo de cada activo (activo monitorizado + fallo incipiente)
ACTIVOS = [
    dict(asset_id="FCL-CT-080-001",   asset_type="FCU",     key="fcu",
         fault_class=2, p_fault=1-HI["fcu"]/100,  nota="HI Normal ya en zona de alerta"),
    dict(asset_id="ENF-CT-080-001",   asset_type="CHILLER", key="chiller",
         fault_class=3, p_fault=1-HI["chiller"]/100, nota="Fallo LATENTE (Active Fault=0)"),
    dict(asset_id="CLIMA-CT-080-001", asset_type="AHU",     key="ahu",
         fault_class=4, p_fault=1-HI["ahu"]/100, nota="Válvula de batería de calor"),
    dict(asset_id="CALD-CT-001-001",  asset_type="BOILER",  key="boiler",
         fault_class=8, p_fault=1-HI["boiler"]/100, nota="Margen amplio"),
]
# taxonomía mínima (código -> label/categoría compatible con scheduler.FAULT_ACTIONS)
TAX = {
    2: {"label":"Ensuciamiento batería (FCU)",   "category":"ensuciamiento"},
    3: {"label":"No-condensables [LATENTE]",     "category":"no_condensables"},
    4: {"label":"Válvula batería de calor (AHU)","category":"ahu_fault"},
    8: {"label":"Ajuste de combustión (caldera)","category":"quemador"},
}

eng = MaintenanceDecisionEngine()
ZONA = [(90,101,"Excelente","#1E8449"),(75,90,"Bueno","#239B56"),
        (60,75,"Advertencia","#D4AC0D"),(45,60,"Alerta","#E67E22"),(0,45,"Crítico","#C0392B")]
def zona(hi):
    for lo,h,lbl,col in ZONA:
        if lo<=hi<h: return lbl,col
    return "Crítico","#C0392B"

filas=[]; colores=[]
for a in ACTIVOS:
    hi=HI[a["key"]]; rul=RUL[a["key"]]
    pred=dict(health_index=np.array([hi]), fault_class=np.array([a["fault_class"]]),
              p_fault=np.array([a["p_fault"]]), anomaly_score=np.array([-0.2]),
              is_anomaly=np.array([True]))
    rr=dict(status="degrading", rul_hours=rul, confidence=0.8)
    ot=eng.generate_work_order(a["asset_type"], a["asset_id"], pred, TAX, rr)
    zl,zc=zona(hi)
    rul_txt=f"{rul:.0f} h ({rul/24:.1f} d)" if rul<10*24 else f"{rul:.0f} h"
    pr=ot.priority if ot else "MONITOR"
    mt=ot.maintenance_type if ot else "-"
    dl=ot.deadline_date if ot else "-"
    ac=(ot.action if ot else "-")
    filas.append([a["asset_id"], f"{hi:.0f}", zl, rul_txt, pr, mt, dl[:10], ac[:60]])
    colores.append(zc)

# ---------------- render tabla ----------------
fig, ax = plt.subplots(figsize=(21, 3.6)); ax.axis("off"); fig.patch.set_facecolor("white")
fig.suptitle("Stage 5 (v2) — Planificación del mantenimiento con RUL de Prophet por activo\n"
             "Órdenes de trabajo priorizadas (HI real del modelo + RUL = cruce de HI=60 proyectado por Prophet)",
             fontweight="bold", fontsize=12, y=1.12)
hdrs=["Activo","HI","Zona","RUL (Prophet)","Prioridad","Tipo","Deadline","Acción recomendada"]
tbl=ax.table(cellText=filas, colLabels=hdrs, cellLoc="center", loc="center", bbox=[0,0,1,1],
             colWidths=[0.15,0.05,0.10,0.13,0.10,0.10,0.11,0.26])
tbl.auto_set_font_size(False); tbl.set_fontsize(9)
for j in range(len(hdrs)):
    tbl[0,j].set_facecolor("#1A3A5C"); tbl[0,j].set_text_props(color="white", fontweight="bold"); tbl[0,j].set_height(0.16)
PRI_COL={"CRITICAL":"#F9EBEA","HIGH":"#FDEDEC","MEDIUM":"#FEF9E7","LOW":"#EAFAF1","MONITOR":"#D5F5E3"}
for i,(fila,zc) in enumerate(zip(filas,colores), start=1):
    for j in range(len(hdrs)):
        tbl[i,j].set_height(0.16)
        if j==2: tbl[i,j].set_text_props(color=zc, fontweight="bold")
        if j==4: tbl[i,j].set_facecolor(PRI_COL.get(fila[4], "white")); tbl[i,j].set_text_props(fontweight="bold")
plt.savefig(F/"v2_dashboard_stage5.png", dpi=150, bbox_inches="tight"); plt.close()
print("OK v2_dashboard_stage5.png")
for f in filas: print("  ", f[0], "| HI", f[1], "| RUL", f[3], "| prio", f[4], "| deadline", f[6])
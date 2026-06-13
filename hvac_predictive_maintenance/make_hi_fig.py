# -*- coding: utf-8 -*-
"""HI real de los 4 activos a partir de las probabilidades del clasificador:
HI = 100 * P(clase=0 | x) sobre el conjunto de test (holdout sin fuga).
Genera figures/v2_HI_4activos.png (2x2): distribución del HI por clase con zonas
de salud, y reporta la separación Normal vs Fallo por activo."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

F = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures")
res = pickle.load(open(F / "resultados_v2.pkl", "rb"))  # consolidado (se reconstruye abajo)
# usar los res_*.pkl individuales (tienen proba + y_true)
ASSETS = [("fcu", "FCU — LBNL FDD (12 clases)"),
          ("chiller", "Chiller — ASHRAE RP-1043 (9 clases)"),
          ("ahu", "AHU — ASHRAE AFDD (8 clases)"),
          ("boiler", "Caldera — sintético (7 clases)")]
data = {a: pickle.load(open(F / f"res_{a}.pkl", "rb")) for a, _ in ASSETS}

# zonas de salud (HI): (lo, hi, etiqueta, color)
ZONAS = [(90,100,"Excelente","#1E8449"),(75,90,"Bueno","#A9DFBF"),
         (60,75,"Advertencia","#F9E79F"),(45,60,"Alerta","#F5CBA7"),(0,45,"Crítico","#F5B7B1")]

fig, axes = plt.subplots(2, 2, figsize=(17, 11))
fig.suptitle("Stage 4 (v2) — Health Index real de los 4 activos  |  HI = 100·P(normal) sobre el test (holdout sin fuga)\n"
             "Un buen indicador debe dar HI alto en 'Normal' y HI bajo en los fallos",
             fontweight="bold", fontsize=13, y=1.00)

print(f"{'Activo':<10}{'HI medio Normal':>16}{'HI medio Fallos':>16}{'Separación':>12}")
print("-"*54)
for ax, (key, title) in zip(axes.flatten(), ASSETS):
    d = data[key]
    classes = list(d["classes"]); names = d["names"]
    proba = np.asarray(d["proba"]); y = np.asarray(d["y_true"])
    idx0 = classes.index(0) if 0 in classes else 0
    hi = 100.0 * proba[:, idx0]
    # bandas de zona
    for lo, hi_v, lbl, col in ZONAS:
        ax.axhspan(lo, hi_v, color=col, alpha=0.25, zorder=0)
    # boxplot de HI por clase (orden: Normal primero)
    order = sorted(range(len(classes)), key=lambda i: (classes[i] != 0, classes[i]))
    box_data = [hi[y == classes[i]] for i in order]
    labels = [names[i] for i in order]
    bp = ax.boxplot(box_data, vert=True, patch_artist=True, widths=0.6,
                    medianprops=dict(color="black", lw=1.5), showfliers=False)
    for i, patch in zip(order, bp["boxes"]):
        patch.set_facecolor("#1E8449" if classes[i] == 0 else "#C0392B")
        patch.set_alpha(0.75)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.axhline(60, color="#C0392B", lw=1.3, ls="--", alpha=0.8)
    ax.set_ylim(0, 100); ax.set_ylabel("Health Index [0-100]", fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=11)
    # separación Normal vs Fallos
    hi_norm = hi[y == 0]; hi_fault = hi[y != 0]
    mN = hi_norm.mean() if len(hi_norm) else float("nan")
    mF = hi_fault.mean() if len(hi_fault) else float("nan")
    ax.text(0.98, 0.04, f"Normal μ={mN:.0f}   Fallos μ={mF:.0f}   Δ={mN-mF:+.0f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round", fc="white", ec="#333", alpha=0.85))
    print(f"{key:<10}{mN:>16.1f}{mF:>16.1f}{mN-mF:>12.1f}")

leg = [Patch(fc="#1E8449", alpha=0.75, label="Clase Normal"),
       Patch(fc="#C0392B", alpha=0.75, label="Clases de fallo"),
       Patch(fc="#F9E79F", alpha=0.5, label="Umbral planificación HI=60")]
fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))
plt.tight_layout()
plt.savefig(F / "v2_HI_4activos.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nOK v2_HI_4activos.png")

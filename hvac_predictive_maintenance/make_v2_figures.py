"""Genera figuras comparativas v1 vs v2 a partir de figures/resultados_v2.pkl."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM")
F = PROJ / "figures"
res = pickle.load(open(F / "resultados_v2.pkl", "rb"))

# F1-macro v1 (registrado en el notebook original) vs v2 (sin fuga)
v1 = {"fcu": 0.369, "chiller": 0.9946, "ahu": 1.000, "boiler": 0.9187}
auc1 = {"fcu": 0.733, "chiller": 0.9999, "ahu": 1.000, "boiler": 0.9984}
labels = {"fcu": "FCU\n(12 cl.)", "chiller": "Chiller\n(9 cl.)",
          "ahu": "AHU\n(5 cl.)", "boiler": "Caldera*\n(7 cl., sint.)"}
order = ["fcu", "chiller", "ahu", "boiler"]

# ---------------- Figura 1: F1-macro y AUC, v1 vs v2 ----------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(len(order)); w = 0.38
NAVY, TEAL = "#1A3A5C", "#1E8449"

for ax, metric, d1, key in [(axes[0], "F1-macro", v1, "f1_macro"),
                            (axes[1], "OvR-AUC", auc1, "auc_ovr")]:
    b1 = [d1[a] for a in order]
    b2 = [res[a][key] for a in order]
    r1 = ax.bar(x - w/2, b1, w, label="v1 (split aleatorio)", color=NAVY, alpha=0.85, edgecolor="white")
    r2 = ax.bar(x + w/2, b2, w, label="v2 (sin fuga)", color=TEAL, alpha=0.9, edgecolor="white")
    for r in list(r1) + list(r2):
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.01,
                f"{r.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([labels[a] for a in order], fontsize=8.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel(metric, fontweight="bold")
    ax.set_title(f"{metric}: validacion v1 vs v2", fontweight="bold")
    ax.legend(fontsize=8, loc="lower left"); ax.grid(axis="y", alpha=0.3)

fig.suptitle("Stage 3 (v2) — Las cifras 'perfectas' de v1 en Chiller/AHU/Caldera reflejaban fuga;\n"
             "la v2 (holdout en bloque, sin fuga) revela el rendimiento real y MEJORA la FCU",
             fontweight="bold", fontsize=11, y=1.06)
fig.text(0.5, -0.04, "* Caldera: datos sinteticos i.i.d.; su score recupera el generador y no constituye validacion real.",
         ha="center", fontsize=8, style="italic", color="#666")
plt.tight_layout()
plt.savefig(F / "v2_comparativa_metricas.png", dpi=150, bbox_inches="tight")
plt.close()
print("OK v2_comparativa_metricas.png")

# ---------------- Figura 2: matriz de confusion FCU v2 ----------------
r = res["fcu"]; cm = np.array(r["confusion"]); names = r["names"]
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(names, fontsize=8)
for i in range(len(names)):
    for j in range(len(names)):
        v = cmn[i, j]
        if v > 0.04:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.5 else "#333")
ax.set_xlabel("Prediccion", fontweight="bold"); ax.set_ylabel("Clase real", fontweight="bold")
ax.set_title("FCU v2 — Matriz de confusion normalizada (holdout temporal sin fuga)\n"
             "La diagonal se refuerza; persiste solapamiento fisico entre subtipos de restriccion de caudal",
             fontweight="bold", fontsize=10)
plt.colorbar(im, fraction=0.046, pad=0.04, label="Proporcion por clase real")
plt.tight_layout()
plt.savefig(F / "v2_fcu_confusion.png", dpi=150, bbox_inches="tight")
plt.close()
print("OK v2_fcu_confusion.png")

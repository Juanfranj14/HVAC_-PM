# -*- coding: utf-8 -*-
"""Consolida resultados baseline/tuned, genera matrices de confusion de Chiller y
AHU, y una tabla default-vs-tuned."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM"); F = PROJ / "figures"
assets = ["fcu", "chiller", "ahu", "boiler"]
base = {a: pickle.load(open(F / f"res_{a}.pkl", "rb")) for a in assets}
tuned = {a: pickle.load(open(F / f"res_{a}_tuned.pkl", "rb")) for a in assets}
pickle.dump(base,  open(F / "resultados_v2.pkl", "wb"))
pickle.dump(tuned, open(F / "resultados_v2_tuned.pkl", "wb"))

# tabla default vs tuned
print(f"{'Activo':<20}{'F1m def':>9}{'F1m tun':>9}{'AUC def':>9}{'AUC tun':>9}")
for a in assets:
    b, t = base[a], tuned[a]
    print(f"{b['name']:<20}{b['f1_macro']:>9.3f}{t['f1_macro']:>9.3f}{b['auc_ovr']:>9.3f}{t['auc_ovr']:>9.3f}")

def confusion_fig(res, title, fname):
    cm = np.array(res["confusion"]).astype(float); names = res["names"]
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    n = len(names)
    fig, ax = plt.subplots(figsize=(max(7, n*0.8), max(6, n*0.7)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    for i in range(n):
        for j in range(n):
            v = cmn[i, j]
            if v > 0.04:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.5 else "#333")
    ax.set_xlabel("Predicción", fontweight="bold"); ax.set_ylabel("Clase real", fontweight="bold")
    ax.set_title(title, fontweight="bold", fontsize=10)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Proporción por clase real")
    plt.tight_layout(); plt.savefig(F / fname, dpi=150, bbox_inches="tight"); plt.close()
    print("OK", fname)

confusion_fig(base["chiller"],
    "Chiller v2 — Matriz de confusión normalizada (holdout en bloque por ensayo)\n"
    "Los fallos latentes (No-condensables, Exceso de aceite) se detectan pese a Active Fault=0",
    "v2_chiller_confusion.png")
confusion_fig(base["ahu"],
    "AHU v2 — Matriz de confusión normalizada (8 clases, holdout por DÍA)\n"
    "Más datos + taxonomía completa recuperada; validación dejando días enteros fuera",
    "v2_ahu_confusion.png")

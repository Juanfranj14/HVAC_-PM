# -*- coding: utf-8 -*-
"""Combina perm_<activo>.pkl en figures/v2_permutation.png (2x2, barras horizontales)."""
import pickle
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
F = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures")
ASSETS=[("fcu","FCU — LBNL FDD","#1A3A5C"),("chiller","Chiller — RP-1043","#C0392B"),
        ("ahu","AHU — AFDD","#1E8449"),("boiler","Caldera — sintético","#D68910")]
def short(s): return (s.replace("AHU: ","").replace("Control Signal","ctrl").replace("Temperature","T")
                      .replace("feat_","").replace("_"," "))[:30]
fig, axes = plt.subplots(2,2,figsize=(16,11))
fig.suptitle("Validación C — Importancia por permutación (caída de F1-macro al permutar cada variable)\n"
             "Menos sesgada que la importancia de Gini; valida la coherencia física de las variables",
             fontweight="bold", fontsize=12, y=1.0)
for ax,(k,title,col) in zip(axes.flatten(), ASSETS):
    d=pickle.load(open(F/f"perm_{k}.pkl","rb"))
    feats=[short(f) for f in d["feats"]][:10][::-1]
    imp=d["imp"][:10][::-1]; std=d["std"][:10][::-1]
    ax.barh(range(len(feats)), imp, xerr=std, color=col, alpha=0.85, edgecolor="white",
            error_kw=dict(ecolor="#666", lw=0.8))
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=8)
    ax.set_title(title, fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Δ F1-macro al permutar"); ax.grid(axis="x", alpha=0.3)
    if max(imp) < 1e-3:
        ax.text(0.5,0.5,"≈0: modelo saturado\n(señales redundantes)",transform=ax.transAxes,
                ha="center",va="center",fontsize=10,color="#888",style="italic")
plt.tight_layout(); plt.savefig(F/"v2_permutation.png", dpi=150, bbox_inches="tight"); plt.close()
print("OK v2_permutation.png")

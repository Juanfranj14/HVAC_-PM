# -*- coding: utf-8 -*-
"""Validación del modelo (etapa inicial):
 A) Calibración del Health Index -> figures/v2_calibracion.png  (reliability + Brier/ECE)
 B) Significancia frente a línea base -> figures/validacion_significancia.pkl (+ impresión)
Reutiliza figures/res_<activo>.pkl (proba, y_true). No reentrena."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
try:
    from scipy.stats import chi2; SCIPY=True
except Exception: SCIPY=False

F = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures")
ASSETS = [("fcu","FCU"),("chiller","Chiller"),("ahu","AHU"),("boiler","Caldera")]
rng = np.random.RandomState(42)

# ---------------- A) CALIBRACIÓN ----------------
fig, axes = plt.subplots(2, 2, figsize=(13, 11))
fig.suptitle("Validación A — Calibración del Health Index  (HI = 100·P(normal), vista binaria normal vs fallo)\n"
             "Curva de fiabilidad: la diagonal es calibración perfecta", fontweight="bold", fontsize=12, y=1.0)
calib = {}
for ax, (k, nm) in zip(axes.flatten(), ASSETS):
    d = pickle.load(open(F/f"res_{k}.pkl","rb"))
    cls=list(d["classes"]); P=np.asarray(d["proba"]); y=np.asarray(d["y_true"])
    i0=cls.index(0); pn=P[:,i0]; yb=(y==0).astype(int)
    brier=float(np.mean((pn-yb)**2))
    bins=np.linspace(0,1,11); xs=[]; ys=[]; ns=[]; ece=0.0
    for b in range(10):
        m=(pn>=bins[b])&(pn<bins[b+1]) if b<9 else (pn>=bins[b])&(pn<=bins[b+1])
        if m.sum()>0:
            conf=pn[m].mean(); acc=yb[m].mean()
            xs.append(conf); ys.append(acc); ns.append(int(m.sum()))
            ece+=m.sum()/len(pn)*abs(conf-acc)
    calib[k]={"brier":brier,"ece":float(ece)}
    ax.plot([0,1],[0,1],ls="--",color="#888",label="Calibración perfecta")
    ax.plot(xs,ys,"o-",color="#1A3A5C",lw=2,label="Modelo")
    for xi,yi,ni in zip(xs,ys,ns):
        if ni>=30: ax.annotate(str(ni),(xi,yi),fontsize=6,color="#555",xytext=(2,3),textcoords="offset points")
    ax.set_title(f"{nm}   Brier={brier:.3f} | ECE={ece:.3f}", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Probabilidad predicha de normalidad"); ax.set_ylabel("Fracción observada normal")
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(F/"v2_calibracion.png", dpi=150, bbox_inches="tight"); plt.close()
print("OK v2_calibracion.png")

# ---------------- B) SIGNIFICANCIA ----------------
sig = {}
print(f"\n{'Activo':<10}{'Acc mod':>9}{'Acc base':>9}{'F1m':>8}{'F1 IC95%':>18}{'McNemar p':>11}")
for k, nm in ASSETS:
    d = pickle.load(open(F/f"res_{k}.pkl","rb"))
    cls=np.array(d["classes"]); P=np.asarray(d["proba"]); y=np.asarray(d["y_true"])
    yp=cls[np.argmax(P,axis=1)]
    acc=float((yp==y).mean()); f1=float(f1_score(y,yp,average="macro"))
    vals,counts=np.unique(y,return_counts=True); pri=counts/counts.sum()
    ybase=rng.choice(vals,size=len(y),p=pri); accb=float((ybase==y).mean())
    bs=[f1_score(y[i],yp[i],average="macro") for i in (rng.randint(0,len(y),len(y)) for _ in range(300))]
    lo,hi=np.percentile(bs,[2.5,97.5])
    mc=(yp==y); bc=(ybase==y); b=int(np.sum(mc&~bc)); c=int(np.sum(~mc&bc))
    stat=(abs(b-c)-1)**2/(b+c) if (b+c)>0 else 0.0
    p=float(chi2.sf(stat,1)) if SCIPY else float('nan')
    sig[k]={"name":d["name"],"acc":acc,"acc_base":accb,"f1":f1,"f1_lo":float(lo),"f1_hi":float(hi),"mcnemar_p":p}
    print(f"{nm:<10}{acc:>9.3f}{accb:>9.3f}{f1:>8.3f}{f'[{lo:.3f},{hi:.3f}]':>18}{p:>11.1e}")
pickle.dump({"calib":calib,"sig":sig}, open(F/"validacion_significancia.pkl","wb"))
print("\nOK validacion_significancia.pkl")

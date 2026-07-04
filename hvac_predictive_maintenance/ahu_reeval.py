# -*- coding: utf-8 -*-
"""Reevaluacion del AHU: taxonomia por componente + condicionado por modo de operacion
   (como ahu_condicion.py) PERO con ajuste de hiperparametros (RandomizedSearchCV, F1-macro)
   del propio pipeline leakage-safe. Holdout por dia estratificado por fuente (sin fuga).
   Genera figures/v2_ahu_confusion_reeval.png y figures/res_ahu_reeval.pkl."""
import sys, pickle, numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import run_pipeline_v2 as r, model_v2 as mv2
from sklearn.metrics import f1_score

# Rutas portatiles (la sesion actual puede diferir de la codificada en run_pipeline_v2)
_ROOT = Path(__file__).resolve().parent.parent
for _base in [_ROOT.parent / "TFM" / "DATASET",
              Path("/sessions/vibrant-laughing-hamilton/mnt/TFM/DATASET"),
              Path.home() / "Downloads" / "TFM" / "DATASET"]:
    if _base.is_dir():
        r.DATA_BASE = _base
        r.AHU_DIR = _base / "Data Sets for AFDD Evauluation of Building FDD Algorithms"
        break
r.PROJ_DIR = _ROOT

MZ22={ "2007-09-05":2,"2007-09-06":2,"2008-02-12":2,"2008-05-07":2,"2008-05-08":2,
       "2007-08-28":3,"2007-08-29":3,"2007-08-30":3,
       "2007-08-31":4,"2007-09-01":4,"2007-09-02":4,"2008-05-06":4,"2008-05-15":4}
SZCAV={"2017-03-18":2,"2017-03-19":2,"2017-03-20":2,"2017-03-21":2,
       "2017-03-22":3,"2017-03-23":3,"2017-03-24":3,"2017-03-25":3,"2017-03-26":3,
       "2017-03-11":4,"2017-03-12":4,"2017-03-31":4,"2017-03-15":4,"2017-03-16":4}
SZVAV={"2017-09-18":2,"2017-09-19":2,"2017-09-14":3,"2017-09-15":3,"2017-09-12":3,
       "2017-09-11":4,"2017-09-22":4}
FILES=[("MZVAV-1.csv",None,1,40000),("MZVAV-2-1.csv",None,3,22000),
       ("MZVAV-2-2.csv",MZ22,1,38000),("SZCAV.csv",SZCAV,1,22000),("SZVAV.csv",SZVAV,1,16000)]
NAMES={0:"Normal",1:"SensorBiasOA",2:"CompuertaOA",3:"ValvulaCalor",4:"ValvulaFrio"}
MAXPC=2500; OAT="AHU: Outdoor Air Temperature"; HEAT_MAX=60.0; COOL_MIN=65.0

dfs=[]
for fname,dmap,fixed,nr in FILES:
    d=r.load_ahu(fname,date_map=dmap,fixed=fixed,step=1,nrows=nr)
    d=d[d["fault_label"]!=-1].copy(); d["src"]=fname; dfs.append(d)
df=pd.concat(dfs,ignore_index=True)
df[OAT]=pd.to_numeric(df[OAT],errors="coerce"); n0=len(df)
keep_heat = ~((df["fault_label"]==3) & ~(df[OAT]<HEAT_MAX))
keep_cool = ~((df["fault_label"]==4) & ~(df[OAT]>COOL_MIN))
df=df[keep_heat & keep_cool].reset_index(drop=True)
print(f"Filtrado por modo: {n0} -> {len(df)} filas")
parts=[]
for cl,g in df.groupby("fault_label"):
    if len(g)>MAXPC: g=g.iloc[::max(1,len(g)//MAXPC)].head(MAXPC)
    parts.append(g)
df=pd.concat(parts,ignore_index=True).reset_index(drop=True)
print("Distribucion:",{NAMES[k]:int(v) for k,v in df['fault_label'].value_counts().sort_index().items()})

cols=[c for c in df.columns if c.startswith("AHU:") or c=="Occupancy Mode Indicator"]
fb=r.AssetFeatureBuilder("ahu","robust"); df_feat,feats=fb.build_features(df,cols,group_col="fault_label")
X=df_feat[feats].values.astype(float); y=df["fault_label"].values
dates=df["_date"].astype(str).values; src=df["src"].values

# Holdout por dia estratificado por fuente (sin fuga)
rng=np.random.RandomState(42); tm=np.zeros(len(df),bool)
for s in np.unique(src):
    for cl in np.unique(y[src==s]):
        idx=np.where((src==s)&(y==cl))[0]; ud=np.unique(dates[idx]); rng.shuffle(ud)
        if len(ud)<2: continue
        td=set(ud[:max(1,int(round(len(ud)*0.30)))]); tm[idx]=np.isin(dates[idx],list(td))
itr,ite=np.where(~tm)[0],np.where(tm)[0]

# --- REEVALUACION: ajuste de hiperparametros sobre el train (sin tocar el holdout) ---
est_base=mv2.build_estimator(); est_base.fit(X[itr],y[itr])
f1_base=f1_score(y[ite],est_base.predict(X[ite]),average="macro")
est,best=mv2.tune(X[itr],y[itr],n_iter=8,cv_splits=2,search_subsample=2000)
res=mv2.evaluate(est,X[ite],y[ite],NAMES)
res.update({"name":"AHU_reeval","n_train":len(itr),"n_test":len(ite),"best_params":best})
print(f"\n[AHU reevaluado: componente + modo + tuning]  N_te={len(ite)}")
print(f"  F1_macro(sin tuning)={f1_base:.4f}  ->  F1_macro(tuning)={res['f1_macro']:.4f}")
print(f"  F1_w={res['f1_weighted']:.4f}  AUC={res['auc_ovr']:.4f}  acc={res['accuracy']:.4f}")
print("  Mejores hiperparametros:",best)
print(res['report'])
pickle.dump(res,open(r.PROJ_DIR/"figures"/"res_ahu_reeval.pkl","wb"))

# --- Figura: matriz de confusion normalizada por fila ---
cm=res['confusion'].astype(float); cmn=cm/cm.sum(axis=1,keepdims=True)
labels=[NAMES[c] for c in res['classes']]
fig,ax=plt.subplots(figsize=(8.2,7)); im=ax.imshow(cmn,cmap="Blues",vmin=0,vmax=1)
ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels,rotation=40,ha="right"); ax.set_yticklabels(labels)
ax.set_xlabel("Predicho"); ax.set_ylabel("Real")
ax.set_title("AHU reevaluado - componente + modo de operacion + ajuste de hiperparametros\n"
             f"Matriz de confusion normalizada (holdout por dia estratificado por fuente)\n"
             f"F1-macro={res['f1_macro']:.3f} - AUC-OvR={res['auc_ovr']:.3f} - N_test={len(ite)}",
             fontsize=10.5)
for i in range(len(labels)):
    for j in range(len(labels)):
        if cmn[i,j]>0.004:
            ax.text(j,i,f"{cmn[i,j]:.2f}",ha="center",va="center",
                    color="white" if cmn[i,j]>0.5 else "black",fontsize=10)
fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
plt.tight_layout(); plt.savefig(r.PROJ_DIR/"figures"/"v2_ahu_confusion_reeval.png",dpi=150,bbox_inches="tight"); plt.close()
print("guardado res_ahu_reeval.pkl y v2_ahu_confusion_reeval.png")

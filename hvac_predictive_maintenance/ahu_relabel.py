# -*- coding: utf-8 -*-
"""Reetiqueta el AHU por COMPONENTE+modo de forma coherente (corrigiendo el mapeo
   previo, erroneo segun el inventario LBNL) y reentrena con el mismo holdout por
   dia sin fuga. Taxonomia: 0 Normal, 1 SensorBiasOA, 2 CompuertaOA, 3 ValvulaCalor,
   4 ValvulaFrio."""
import sys, pickle, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_pipeline_v2 as r
import model_v2 as mv2

# --- mapeos por componente derivados del PDF LBNLDataSynthesisInventory (Tablas 1-2, 2-2, 3-3, 3-4) ---
# MZVAV-2-2 (simulado): OA=2, ValvCalor=3, ValvFrio=4
MZ22={ "2007-09-05":2,"2007-09-06":2,"2008-02-12":2,"2008-05-07":2,"2008-05-08":2,
       "2007-08-28":3,"2007-08-29":3,"2007-08-30":3,
       "2007-08-31":4,"2007-09-01":4,"2007-09-02":4,"2008-05-06":4,"2008-05-15":4}
# SZCAV (invierno 2017)
SZCAV={"2017-03-18":2,"2017-03-19":2,"2017-03-20":2,"2017-03-21":2,
       "2017-03-22":3,"2017-03-23":3,"2017-03-24":3,"2017-03-25":3,"2017-03-26":3,
       "2017-03-11":4,"2017-03-12":4,"2017-03-31":4,"2017-03-15":4,"2017-03-16":4}
# SZVAV (verano 2017)
SZVAV={"2017-09-18":2,"2017-09-19":2,
       "2017-09-14":3,"2017-09-15":3,"2017-09-12":3,
       "2017-09-11":4,"2017-09-22":4}
# MZVAV-1 (solo sesgo sensor OA) -> fixed=1 ; MZVAV-2-1 (solo fuga valvula calor) -> fixed=3
FILES=[("MZVAV-1.csv",None,1,40000),("MZVAV-2-1.csv",None,3,22000),
       ("MZVAV-2-2.csv",MZ22,1,38000),("SZCAV.csv",SZCAV,1,22000),("SZVAV.csv",SZVAV,1,16000)]
NAMES={0:"Normal",1:"SensorBiasOA",2:"CompuertaOA",3:"ValvulaCalor",4:"ValvulaFrio"}
MAXPC=2500

dfs=[]
for fname,dmap,fixed,nr in FILES:
    d=r.load_ahu(fname,date_map=dmap,fixed=fixed,step=1,nrows=nr)
    if d is None or not len(d): print("FALTA",fname); continue
    # diagnostico: faltantes en mapa (etiquetados -1 por load_ahu si no caen en dmap)
    if dmap is not None:
        drop=(d["fault_label"]==-1).sum()
        if drop: print(f"  AVISO {fname}: {drop} filas faltadas sin mapa")
    d=d[d["fault_label"]!=-1]
    print(f"  {fname:<14} filas={len(d):6d}  clases={sorted(d['fault_label'].unique())}")
    dfs.append(d)
df=pd.concat(dfs,ignore_index=True)
# balanceo por submuestreo sistematico
parts=[]
for cl,g in df.groupby("fault_label"):
    if len(g)>MAXPC: g=g.iloc[::max(1,len(g)//MAXPC)].head(MAXPC)
    parts.append(g)
df=pd.concat(parts,ignore_index=True).reset_index(drop=True)
print("Distribucion final:",{NAMES[k]:int(v) for k,v in df['fault_label'].value_counts().sort_index().items()})

cols=[c for c in df.columns if c.startswith("AHU:") or c=="Occupancy Mode Indicator"]
fb=r.AssetFeatureBuilder("ahu",scaler_type="robust")
df_feat,feats=fb.build_features(df,cols,group_col="fault_label")
X=df_feat[feats].values.astype(float); y=df["fault_label"].values
dates=df["_date"].astype(str).values
# HOLDOUT POR DIA (sin fuga): 30% de las fechas de cada clase a test
rng=np.random.RandomState(42); test_mask=np.zeros(len(df),bool)
for cl in np.unique(y):
    idx=np.where(y==cl)[0]; ud=np.unique(dates[idx]); rng.shuffle(ud)
    nte=max(1,int(round(len(ud)*0.30))); td=set(ud[:nte])
    test_mask[idx]=np.isin(dates[idx],list(td))
itr,ite=np.where(~test_mask)[0],np.where(test_mask)[0]
est=mv2.build_estimator(); est.fit(X[itr],y[itr])
res=mv2.evaluate(est,X[ite],y[ite],NAMES)
res.update({"name":"AHU_relabel","n_train":len(itr),"n_test":len(ite)})
print(f"\n[AHU reetiquetado]  N_train={len(itr)}  N_test={len(ite)}  Clases={len(res['classes'])}")
print(f"  Accuracy : {res['accuracy']:.4f}")
print(f"  F1 macro : {res['f1_macro']:.4f}   (8 clases previo: 0.7544)")
print(f"  F1 weight: {res['f1_weighted']:.4f}")
print(f"  AUC OvR  : {res['auc_ovr']:.4f}")
print(res['report'])
pickle.dump(res,open(r.PROJ_DIR/"figures"/"res_ahu_relabel.pkl","wb"))
print("guardado res_ahu_relabel.pkl")

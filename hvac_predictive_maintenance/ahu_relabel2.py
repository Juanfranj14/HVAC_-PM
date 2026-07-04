# -*- coding: utf-8 -*-
"""Variante: holdout por dia ESTRATIFICADO POR FUENTE (cada sistema/estacion presente
   en train y test) para separar el efecto del split del efecto fisico (estacion)."""
import sys, pickle, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_pipeline_v2 as r, model_v2 as mv2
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
MAXPC=2500
dfs=[]
for fname,dmap,fixed,nr in FILES:
    d=r.load_ahu(fname,date_map=dmap,fixed=fixed,step=1,nrows=nr)
    d=d[d["fault_label"]!=-1].copy(); d["src"]=fname; dfs.append(d)
df=pd.concat(dfs,ignore_index=True)
parts=[]
for (cl),g in df.groupby("fault_label"):
    if len(g)>MAXPC: g=g.iloc[::max(1,len(g)//MAXPC)].head(MAXPC)
    parts.append(g)
df=pd.concat(parts,ignore_index=True).reset_index(drop=True)
cols=[c for c in df.columns if c.startswith("AHU:") or c=="Occupancy Mode Indicator"]
fb=r.AssetFeatureBuilder("ahu","robust"); df_feat,feats=fb.build_features(df,cols,group_col="fault_label")
X=df_feat[feats].values.astype(float); y=df["fault_label"].values
dates=df["_date"].astype(str).values; src=df["src"].values
rng=np.random.RandomState(42); tm=np.zeros(len(df),bool)
# holdout 30% de dias por (fuente, clase)
for s in np.unique(src):
    for cl in np.unique(y[src==s]):
        idx=np.where((src==s)&(y==cl))[0]
        ud=np.unique(dates[idx]); rng.shuffle(ud)
        if len(ud)<2: continue  # si solo 1 dia, queda en train
        td=set(ud[:max(1,int(round(len(ud)*0.30)))]); tm[idx]=np.isin(dates[idx],list(td))
itr,ite=np.where(~tm)[0],np.where(tm)[0]
est=mv2.build_estimator(); est.fit(X[itr],y[itr])
res=mv2.evaluate(est,X[ite],y[ite],NAMES)
print(f"[AHU relabel + holdout estratificado por fuente]  N_te={len(ite)}")
print(f"  F1_macro={res['f1_macro']:.4f}  F1_w={res['f1_weighted']:.4f}  AUC={res['auc_ovr']:.4f}  acc={res['accuracy']:.4f}")
print(res['report'])
pickle.dump(res,open(r.PROJ_DIR/"figures"/"res_ahu_relabel_strat.pkl","wb"))

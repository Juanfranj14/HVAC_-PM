# -*- coding: utf-8 -*-
"""Importancia por permutación por activo (validación menos sesgada que Gini).
Uso: python make_permutation.py <fcu|chiller|ahu|boiler>
Reentrena el activo con su partición sin fuga y calcula permutation_importance
sobre una submuestra del test; guarda figures/perm_<activo>.pkl."""
import sys, os, pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.inspection import permutation_importance
sys.path.insert(0, str(Path(__file__).parent))
import run_pipeline_v2 as r
import model_v2 as mv2

F = r.PROJ_DIR / "figures"

def prep_fcu():
    df = r.load_fcu()
    fb = r.AssetFeatureBuilder("fcu", scaler_type="robust")
    dff, feats = fb.build_features(df, r.FCU_COLS, group_col="fault_label")
    X = dff[feats].values.astype(float); y = df["fault_label"].values
    order = pd.to_datetime(df["_t"]).astype("int64").values
    itr, ite = mv2.blocked_split(X, y, y, order, 0.25)
    return X, y, itr, ite, feats

def prep_chiller():
    rows = []
    for cls, files in r.CH_FAULTS.items():
        for fn in files:
            fp = r.CACHE_DIR / fn
            if not fp.exists(): continue
            raw = pickle.load(open(fp, "rb"))
            if r.CH_REQFAULT[cls] and "Active Fault" in raw.columns:
                raw = raw[raw["Active Fault"] != 0]
            if len(raw) == 0: continue
            raw = r.add_ch_derived(raw.copy())
            if len(raw) > r.N_PER_CH_FILE:
                raw = raw.iloc[::max(1, len(raw)//r.N_PER_CH_FILE)].head(r.N_PER_CH_FILE)
            raw["fault_label"]=cls; raw["group_id"]=fn; raw["_ord"]=np.arange(len(raw))
            rows.append(raw)
    df = pd.concat(rows, ignore_index=True)
    EXCL={"fault_label","Active Fault","Test #","Mode","Time","Filename","group_id","_ord"}
    cols=[c for c in df.columns if c not in EXCL and str(df[c].dtype) in ("float64","int64")]
    fb=r.AssetFeatureBuilder("chiller","robust"); dff,feats=fb.build_features(df,cols,group_col="group_id")
    X=dff[feats].values.astype(float); y=df["fault_label"].values
    itr,ite=mv2.blocked_split(X,y,df["group_id"].values,df["_ord"].values,0.25)
    return X,y,itr,ite,feats

def prep_ahu():
    dfs=[]
    for fname,dmap,fixed,step,nr in r.AHU_FILES_V3:
        d=r.load_ahu(fname,date_map=dmap,fixed=fixed,step=step,nrows=nr)
        if d is not None and len(d):
            d=d[d["fault_label"]!=-1]; dfs.append(d)
    df=pd.concat(dfs,ignore_index=True)
    parts=[]
    for cl,g in df.groupby("fault_label"):
        if len(g)>r.AHU_MAX_PER_CLASS: g=g.iloc[::max(1,len(g)//r.AHU_MAX_PER_CLASS)].head(r.AHU_MAX_PER_CLASS)
        parts.append(g)
    df=pd.concat(parts,ignore_index=True).reset_index(drop=True)
    cols=[c for c in df.columns if c.startswith("AHU:") or c=="Occupancy Mode Indicator"]
    fb=r.AssetFeatureBuilder("ahu","robust"); dff,feats=fb.build_features(df,cols,group_col="fault_label")
    X=dff[feats].values.astype(float); y=df["fault_label"].values; dates=df["_date"].astype(str).values
    rng=np.random.RandomState(42); tm=np.zeros(len(df),bool)
    for cl in np.unique(y):
        idx=np.where(y==cl)[0]; ud=np.unique(dates[idx]); rng.shuffle(ud)
        td=set(ud[:max(1,int(round(len(ud)*0.30)))]); tm[idx]=np.isin(dates[idx],list(td))
    return X,y,np.where(~tm)[0],np.where(tm)[0],feats

def prep_boiler():
    from sklearn.model_selection import train_test_split
    df=r.BoilerDataLoader().load(n_samples=4000,fault_ratio=0.20)
    cols=[c for c in df.columns if c.startswith("BOILER_") and c not in
          ["fault_label","is_fault","fault_severity","fault_category","asset_type"]]
    fb=r.AssetFeatureBuilder("boiler","robust"); dff,feats=fb.build_features(df,cols,group_col="fault_label")
    X=dff[feats].values.astype(float); y=df["fault_label"].values
    itr,ite=train_test_split(np.arange(len(y)),test_size=0.25,stratify=y,random_state=42)
    return X,y,itr,ite,feats

PREP={"fcu":prep_fcu,"chiller":prep_chiller,"ahu":prep_ahu,"boiler":prep_boiler}

if __name__=="__main__":
    key=sys.argv[1].lower()
    X,y,itr,ite,feats=PREP[key]()
    TREES=int(os.environ.get('PERM_TREES','300')); SUB=int(os.environ.get('PERM_SUB','500')); REP=int(os.environ.get('PERM_REP','3'))
    est=mv2.build_estimator(n_estimators=TREES); est.fit(X[itr],y[itr])
    # submuestra del test para acotar el coste
    rng=np.random.RandomState(42)
    if len(ite)>SUB: ite=rng.choice(ite,SUB,replace=False)
    pi=permutation_importance(est,X[ite],y[ite],scoring="f1_macro",n_repeats=REP,random_state=42,n_jobs=2)
    imp=pi.importances_mean; order=np.argsort(imp)[::-1][:12]
    out={"feats":[feats[i] for i in order],"imp":imp[order].tolist(),
         "std":pi.importances_std[order].tolist(),"name":key}
    pickle.dump(out, open(F/f"perm_{key}.pkl","wb"))
    print(f"OK perm_{key}.pkl  (top: {out['feats'][0]} {out['imp'][0]:.3f})")
    for fnm,v in zip(out["feats"][:8],out["imp"][:8]): print(f"   {fnm:<28}{v:.4f}")

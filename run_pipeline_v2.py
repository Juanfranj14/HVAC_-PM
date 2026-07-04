"""
=============================================================================
DRIVER PIPELINE v2 — carga representativa + modelado sin fuga (4 activos)
=============================================================================
Cambios clave de carga respecto a la v1:

  FCU  : la v1 leia solo las PRIMERAS 300 filas de cada CSV (= primeras 5 horas
         del 1 de enero, una unica condicion operativa). Cada fichero tiene
         525.600 filas (1 year-a a 1 min). Aqui se MUESTREA SISTEMATICAMENTE a lo
         largo de todo el anio (~1 de cada 'step' filas) para capturar estaciones,
         dia/noche y rangos de carga -> los subtipos de restriccion de caudal
         pasan a ser separables. La columna Datetime fija el orden temporal para
         el holdout en bloque (train = primeros meses, test = ultimos meses).

  Chiller: se conserva la trazabilidad del fichero de origen (group_id) para un
           holdout en bloque por ensayo.

  AHU  : holdout dejando FECHAS completas fuera (el etiquetado es por fecha),
         evitando que el mismo dia aparezca en train y test.

  Caldera: datos sinteticos i.i.d. -> split estratificado aleatorio (se documenta
           que es sintetico y no constituye validacion real).
=============================================================================
"""
import sys, os, pickle, platform
from pathlib import Path
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")

DO_TUNE = os.environ.get("DO_TUNE", "0") == "1"   # tuning opcional (lento)
N_ITER  = int(os.environ.get("N_ITER", "8"))

# ------------------------------------------------------------------ rutas
if platform.system() == "Windows":
    DATA_BASE = Path(r"C:\Users\juanf\Downloads\TFM\DATASET")
    # Raiz del proyecto = carpeta de este propio fichero (portable, no editar al mover la carpeta)
    PROJ_DIR  = Path(os.path.dirname(os.path.abspath(__file__)))
else:
    # Rutas portables: la raiz del proyecto es la carpeta de este propio fichero,
    # de modo que el pipeline se reproduce en cualquier equipo/sesion sin editar rutas.
    PROJ_DIR  = Path(os.environ.get("TFM_PROJ_DIR", os.path.dirname(os.path.abspath(__file__))))
    DATA_BASE = Path(os.environ.get("TFM_DATA_BASE", PROJ_DIR.parent / "TFM" / "DATASET"))
CACHE_DIR = PROJ_DIR / "chiller_cache"
FCU_DIR   = DATA_BASE / "LBNL_FDD_Data_Sets_FCU" / "LBNL_FDD_Dataset_FCU"
AHU_DIR   = DATA_BASE / "Data Sets for AFDD Evauluation of Building FDD Algorithms"
SRC_DIR   = PROJ_DIR / "hvac_predictive_maintenance"
sys.path.insert(0, str(SRC_DIR))

from preprocessor_v2 import AssetFeatureBuilder
import model_v2 as mv2
from data_loader import BoilerDataLoader

N_PER_FCU = 1500          # muestras/clase repartidas en todo el anio
FCU_COLS = ["FCU_CTRL","FAN_CTRL","RM_TEMP","RMCLGSPT","RMHTGSPT","FCU_MAT","FCU_DAT",
            "FCU_RAT","FCU_CVLV","FCU_CVLV_DM","FCU_CLG_GPM","FCU_CLG_EWT","FCU_CLG_RWT",
            "FCU_HVLV","FCU_HVLV_DM","FCU_HTG_GPM","FCU_HTG_EWT","FCU_HTG_RWT","FCU_DA_CFM",
            "FCU_OA_CFM","FCU_DMPR","FCU_DMPR_DM","FCU_SPD","FCU_OAT","FCU_WAT","FCU_MA_HUMD",
            "FCU_OA_HUMD","FCU_DA_HUMD","FCU_RA_HUMD"]
FCU_SCEN = [("FCU_FaultFree.csv",0),("FCU_FilterRestriction_10%.csv",1),
            ("FCU_FilterRestriction_50%.csv",3),("FCU_Fouling_Cooling_Airside_Minor.csv",4),
            ("FCU_Fouling_Cooling_Airside_Severe.csv",6),("FCU_Fouling_Heating_Waterside_Moderate.csv",14),
            ("FCU_VLVLeak_Cooling_50.csv",17),("FCU_VLVStuck_Cooling_0.csv",22),
            ("FCU_OADMPRLeak_50.csv",25),("FCU_SensorBias_RMTemp_+2C.csv",28),
            ("FCU_FanOutletBlockage.csv",29),("FCU_Control_Unstable.csv",31)]
FCU_NAMES = {0:"Normal",1:"Filtro10",3:"Filtro50",4:"FoulAireLeve",6:"FoulAireSevero",
             14:"FoulAguaCalor",17:"FugaValvula",22:"ValvulaBloqueada",25:"FugaCompOA",
             28:"SesgoSensor",29:"BloqueoVent",31:"ControlInestable"}


def load_fcu():
    """Muestreo sistematico a lo largo del anio con Datetime para orden temporal.
    Usa cache submuestreada (figures/fcu_sampled/) si existe; si no, lee los CSV."""
    cache = PROJ_DIR / "figures" / "fcu_sampled"
    total = 525600
    step = max(1, total // N_PER_FCU)
    usecols = ["Datetime"] + [c for c in FCU_COLS]
    dfs = []
    use_cache = cache.exists() and bool(list(cache.glob("*.pkl")))
    for fname, label in FCU_SCEN:
        if use_cache:
            fp = cache / f"{label}.pkl"
            if not fp.exists():
                continue
            d = pd.read_pickle(fp)
        else:
            fp = FCU_DIR / fname
            if not fp.exists():
                print("  FALTA", fname); continue
            d = pd.read_csv(fp, usecols=lambda c: c in usecols)
            d = d.iloc[::step].reset_index(drop=True)
            d["fault_label"] = label
        d["_t"] = pd.to_datetime(d["Datetime"], errors="coerce")
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    print(f"  FCU: {len(df):,} filas | {df['fault_label'].nunique()} clases | "
          f"{df['_t'].dt.month.nunique()} meses cubiertos")
    return df


def run_fcu():
    df = load_fcu()
    fb = AssetFeatureBuilder("fcu", scaler_type="robust")
    df_feat, feats = fb.build_features(df, FCU_COLS, group_col="fault_label")
    X = df_feat[feats].values.astype(float)
    y = df["fault_label"].values
    groups = y.copy()
    order = df["_t"].view("int64").values  # orden temporal dentro de cada clase
    return mv2.run_asset(X, y, groups, order=order, name="FCU",
                         class_names=FCU_NAMES, do_tune=DO_TUNE, n_iter=N_ITER,
                         cv_splits=2, search_subsample=3000), feats


# --------------------------------------------------------------- CHILLER
CH_FAULTS = {
 0:["_Benchmark_Tests_normal.pkl","_Benchmark_Tests_normal1.pkl","_Benchmark_Tests_normal2.pkl","_Benchmark_Tests_normal_b.pkl"],
 1:["_Refrigerant_leak_rl10.pkl","_Refrigerant_leak_rl20.pkl","_Refrigerant_leak_rl30.pkl","_Refrigerant_leak_rl40.pkl"],
 2:["_Refrigerant_overcharge_ro10.pkl","_Refrigerant_overcharge_ro20.pkl","_Refrigerant_overcharge_ro30.pkl","_Refrigerant_overcharge_ro40.pkl"],
 3:["_Non-condensables_in_refrigerant_nc1.pkl","_Non-condensables_in_refrigerant_nc2.pkl","_Non-condensables_in_refrigerant_nc3.pkl"],
 4:["_Condenser_fouling_cf12.pkl","_Condenser_fouling_cf20.pkl","_Condenser_fouling_cf30.pkl","_Condenser_fouling_cf45.pkl"],
 5:["_Reduced_condenser_water_flow_fwc10.pkl","_Reduced_condenser_water_flow_fwc20.pkl","_Reduced_condenser_water_flow_fwc30.pkl"],
 6:["_Reduced_evaporator_water_flow_fwe10.pkl","_Reduced_evaporator_water_flow_fwe20.pkl","_Reduced_evaporator_water_flow_fwe30.pkl"],
 7:["_Excess_oil_eo14_v2.pkl","_Excess_oil_eo32.pkl","_Excess_oil_eo50.pkl"],
 8:["_Defective_Pilot_Valve_defective_pilot_valve.pkl"],
}
CH_REQFAULT = {0:False,1:True,2:True,3:False,4:True,5:True,6:True,7:False,8:True}
CH_NAMES = {0:"Normal",1:"FugaRefrig",2:"Sobrecarga",3:"NoCondens[LAT]",4:"FoulCond",
            5:"CaudalCondRed",6:"CaudalEvapRed",7:"ExcesoAceite[LAT]",8:"ValvulaDef"}
N_PER_CH_FILE = 220

def add_ch_derived(df):
    eps=1e-6
    if "TEI" in df and "TEO" in df: df["feat_dT_evap"]=df["TEI"]-df["TEO"]
    if "TCO" in df and "TCI" in df: df["feat_dT_cond"]=df["TCO"]-df["TCI"]
    if "PRC" in df and "PRE" in df: df["feat_P_ratio"]=df["PRC"]/(df["PRE"]+eps)
    if "TR_dis" in df and "TRC" in df: df["feat_superheat_dis"]=df["TR_dis"]-df["TRC"]
    if "TEO" in df and "TRE" in df: df["feat_approach_evap"]=df["TEO"]-df["TRE"]
    if "TRC" in df and "TCI" in df: df["feat_approach_cond"]=df["TRC"]-df["TCI"]
    if "kW" in df and "COP" in df: df["feat_cooling_cap"]=df["kW"]*df["COP"]
    return df

def run_chiller():
    rows, gid = [], []
    for cls, files in CH_FAULTS.items():
        for fname in files:
            fp = CACHE_DIR / fname
            if not fp.exists(): continue
            raw = pickle.load(open(fp,"rb"))
            if CH_REQFAULT[cls] and "Active Fault" in raw.columns:
                raw = raw[raw["Active Fault"]!=0]
            if len(raw)==0: continue
            raw = add_ch_derived(raw.copy())
            if len(raw) > N_PER_CH_FILE:                 # muestreo SISTEMATICO (ordenado)
                raw = raw.iloc[::max(1,len(raw)//N_PER_CH_FILE)].head(N_PER_CH_FILE)
            raw["fault_label"]=cls
            raw["group_id"]=fname
            raw["_ord"]=np.arange(len(raw))
            rows.append(raw);
    df = pd.concat(rows, ignore_index=True)
    EXCL={"fault_label","Active Fault","Test #","Mode","Time","Filename","group_id","_ord"}
    ch_cols=[c for c in df.columns if c not in EXCL and str(df[c].dtype) in ("float64","int64")]
    fb = AssetFeatureBuilder("chiller", scaler_type="robust")
    df_feat, feats = fb.build_features(df, ch_cols, group_col="group_id")
    X=df_feat[feats].values.astype(float); y=df["fault_label"].values
    groups=df["group_id"].values; order=df["_ord"].values
    print(f"  Chiller: {len(df):,} filas | {df['group_id'].nunique()} ensayos | {len(feats)} feats")
    return mv2.run_asset(X,y,groups,order=order,name="Chiller",
                         class_names=CH_NAMES,do_tune=DO_TUNE,n_iter=N_ITER,cv_splits=3), feats


# --------------------------------------------------------------- AHU
def coerce_num(df):
    # NO convertir columnas de fecha/auxiliares (bug v1: _date pasaba a NaN)
    skip = {"_date", "Datetime"}
    for c in df.columns:
        if c in skip or c.startswith("_"): continue
        if df[c].dtype==object: df[c]=pd.to_numeric(df[c],errors="coerce")
    return df

# Mapas por COMPONENTE corregidos segun el inventario LBNL (Tablas 1-2,2-2,3-3,3-4):
# 1=SensorBiasOA, 2=CompuertaOA, 3=ValvulaCalor, 4=ValvulaFrio
MZ22={"2007-09-05":2,"2007-09-06":2,"2008-02-12":2,"2008-05-07":2,"2008-05-08":2,
 "2007-08-28":3,"2007-08-29":3,"2007-08-30":3,
 "2007-08-31":4,"2007-09-01":4,"2007-09-02":4,"2008-05-06":4,"2008-05-15":4}
SZCAV={"2017-03-18":2,"2017-03-19":2,"2017-03-20":2,"2017-03-21":2,
 "2017-03-22":3,"2017-03-23":3,"2017-03-24":3,"2017-03-25":3,"2017-03-26":3,
 "2017-03-11":4,"2017-03-12":4,"2017-03-31":4,"2017-03-15":4,"2017-03-16":4}
SZVAV={"2017-09-18":2,"2017-09-19":2,"2017-09-14":3,"2017-09-15":3,"2017-09-12":3,
 "2017-09-11":4,"2017-09-22":4}
AHU_NAMES={0:"Normal",1:"SensorBiasOA",2:"CompuertaOA",3:"ValvulaCalor",4:"ValvulaFrio"}

def load_ahu(fname,date_map=None,fixed=1,step=1,nrows=None):
    fp=AHU_DIR/fname
    if not fp.exists(): print("  FALTA",fname); return None
    df=pd.read_csv(fp,nrows=nrows); df.columns=[c.strip() for c in df.columns]
    if step>1: df=df.iloc[::step].reset_index(drop=True)
    df["_date"]=pd.to_datetime(df["Datetime"]).dt.strftime("%Y-%m-%d")
    df=coerce_num(df); df=df[df["Occupancy Mode Indicator"]==1].reset_index(drop=True)
    gt=df["Fault Detection Ground Truth"].astype(int)
    if date_map is not None:
        fc=df["_date"].map(date_map); keep=(gt==0)|((gt==1)&fc.notna())
        df=df[keep].reset_index(drop=True); gt=df["Fault Detection Ground Truth"].astype(int)
        fc=df["_date"].map(date_map); labels=np.where(gt==0,0,fc.fillna(-1).astype(int).values)
    else:
        labels=np.where(gt==0,0,fixed)
    df["fault_label"]=labels; return df

AHU_FILES_V3 = [("MZVAV-1.csv",None,1,1,40000),("MZVAV-2-1.csv",None,3,1,22000),
                ("MZVAV-2-2.csv",MZ22,1,1,38000),("SZCAV.csv",SZCAV,1,1,22000),
                ("SZVAV.csv",SZVAV,1,1,16000)]
AHU_MAX_PER_CLASS = 2500

def run_ahu():
    # v3: se carga MAS volumen (step=1, nrows alto) -> se recupera la taxonomia
    # completa de 8 clases y cada clase pasa a cubrir varias fechas, lo que permite
    # un holdout por DIA (gold standard, sin fuga por adyacencia ni extrapolacion).
    dfs=[]
    for fname,dmap,fixed,step,nr in AHU_FILES_V3:
        d=load_ahu(fname,date_map=dmap,fixed=fixed,step=step,nrows=nr)
        if d is not None and len(d):
            d=d[d["fault_label"]!=-1].copy(); d["src"]=fname; dfs.append(d)
    df=pd.concat(dfs,ignore_index=True)
    # balanceo por submuestreo sistematico (preserva orden temporal)
    parts=[]
    for cl,g in df.groupby("fault_label"):
        if len(g)>AHU_MAX_PER_CLASS:
            g=g.iloc[::max(1,len(g)//AHU_MAX_PER_CLASS)].head(AHU_MAX_PER_CLASS)
        parts.append(g)
    df=pd.concat(parts,ignore_index=True).reset_index(drop=True)
    cols=[c for c in df.columns if c.startswith("AHU:") or c=="Occupancy Mode Indicator"]
    fb=AssetFeatureBuilder("ahu",scaler_type="robust")
    df_feat,feats=fb.build_features(df,cols,group_col="fault_label")
    X=df_feat[feats].values.astype(float); y=df["fault_label"].values
    dates=df["_date"].astype(str).values; src=df["src"].values
    # HOLDOUT POR DIA ESTRATIFICADO POR FUENTE: 30% de las fechas de cada (fuente,clase)
    # a test (dias completos fuera, sin fuga; cada sistema/estacion presente en train).
    rng=np.random.RandomState(42); test_mask=np.zeros(len(df),bool)
    for s_ in np.unique(src):
        for cl in np.unique(y[src==s_]):
            cls_idx=np.where((src==s_)&(y==cl))[0]; ud=np.unique(dates[cls_idx]); rng.shuffle(ud)
            if len(ud)<2: continue
            nte=max(1,int(round(len(ud)*0.30))); td=set(ud[:nte])
            test_mask[cls_idx]=np.isin(dates[cls_idx], list(td))
    idx_tr=np.where(~test_mask)[0]; idx_te=np.where(test_mask)[0]
    if DO_TUNE:
        est,best=mv2.tune(X[idx_tr],y[idx_tr],n_iter=N_ITER,cv_splits=2,search_subsample=4000)
    else:
        est=mv2.build_estimator(); est.fit(X[idx_tr],y[idx_tr]); best={}
    res=mv2.evaluate(est,X[idx_te],y[idx_te],AHU_NAMES)
    res.update({"name":"AHU","best_params":best,"n_train":len(idx_tr),"n_test":len(idx_te),"estimator":est})
    print(f"\n[AHU]  N_train={len(idx_tr):,}  N_test={len(idx_te):,}  Clases={len(res['classes'])} (holdout por FECHA)")
    print(f"  Accuracy   : {res['accuracy']:.4f}")
    print(f"  F1 macro   : {res['f1_macro']:.4f}")
    print(f"  F1 weighted: {res['f1_weighted']:.4f}")
    print(f"  OvR AUC    : {res['auc_ovr']:.4f}")
    if best: print(f"  Mejores hiperparametros: {best}")
    return res, feats


# --------------------------------------------------------------- CALDERA
def run_boiler():
    df=BoilerDataLoader().load(n_samples=4000,fault_ratio=0.20)
    b_cols=[c for c in df.columns if c.startswith("BOILER_") and
            c not in ["fault_label","is_fault","fault_severity","fault_category","asset_type"]]
    fb=AssetFeatureBuilder("boiler",scaler_type="robust")
    df_feat,feats=fb.build_features(df,b_cols,group_col="fault_label")
    X=df_feat[feats].values.astype(float); y=df["fault_label"].values
    from sklearn.model_selection import train_test_split
    itr,ite=train_test_split(np.arange(len(y)),test_size=0.25,stratify=y,random_state=42)
    if DO_TUNE:
        est,best=mv2.tune(X[itr],y[itr],n_iter=N_ITER,cv_splits=3)
    else:
        est=mv2.build_estimator(); est.fit(X[itr],y[itr]); best={}
    res=mv2.evaluate(est,X[ite],y[ite])
    res.update({"name":"Caldera(sintetico)","best_params":best,"n_train":len(itr),"n_test":len(ite),"estimator":est})
    print(f"\n[Caldera]  N_test={len(ite):,}  Clases={len(res['classes'])}  (SINTETICO - no validacion real)")
    print(f"  Accuracy {res['accuracy']:.4f} | F1 macro {res['f1_macro']:.4f} | "
          f"F1 weighted {res['f1_weighted']:.4f} | AUC {res['auc_ovr']:.4f}")
    return res, feats


RUNNERS = {"fcu": run_fcu, "chiller": run_chiller, "ahu": run_ahu, "boiler": run_boiler}

def _save(name, res):
    tag = os.environ.get("TAG", "")   # "" = baseline; "_tuned" = con tuning
    out = {kk: vv for kk, vv in res.items() if kk != 'estimator'}
    (PROJ_DIR / "figures").mkdir(parents=True, exist_ok=True)
    with open(PROJ_DIR / "figures" / f"res_{name}{tag}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"\n[OK] guardado figures/res_{name}{tag}.pkl")

if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(RUNNERS)
    for name in targets:
        name = name.lower()
        if name not in RUNNERS:
            print("activo desconocido:", name); continue
        print("="*70); print(f"PIPELINE v2 — {name.upper()}  (DO_TUNE={DO_TUNE}, N_ITER={N_ITER})"); print("="*70)
        res, _ = RUNNERS[name]()
        _save(name, res)

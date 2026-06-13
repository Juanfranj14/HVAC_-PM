"""Cachea una version submuestreada (todo el anio) de los CSV de FCU para que el
pipeline v2 cargue rapido. Uso: python build_fcu_cache.py <i_ini> <i_fin>"""
import sys, pickle
from pathlib import Path
import pandas as pd

FCU_DIR = Path("/sessions/intelligent-youthful-mendel/mnt/TFM/DATASET/LBNL_FDD_Data_Sets_FCU/LBNL_FDD_Dataset_FCU")
OUT = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures/fcu_sampled")
OUT.mkdir(parents=True, exist_ok=True)

FCU_COLS = ["FCU_CTRL","FAN_CTRL","RM_TEMP","RMCLGSPT","RMHTGSPT","FCU_MAT","FCU_DAT",
            "FCU_RAT","FCU_CVLV","FCU_CVLV_DM","FCU_CLG_GPM","FCU_CLG_EWT","FCU_CLG_RWT",
            "FCU_HVLV","FCU_HVLV_DM","FCU_HTG_GPM","FCU_HTG_EWT","FCU_HTG_RWT","FCU_DA_CFM",
            "FCU_OA_CFM","FCU_DMPR","FCU_DMPR_DM","FCU_SPD","FCU_OAT","FCU_WAT","FCU_MA_HUMD",
            "FCU_OA_HUMD","FCU_DA_HUMD","FCU_RA_HUMD"]
SCEN = [("FCU_FaultFree.csv",0),("FCU_FilterRestriction_10%.csv",1),
        ("FCU_FilterRestriction_50%.csv",3),("FCU_Fouling_Cooling_Airside_Minor.csv",4),
        ("FCU_Fouling_Cooling_Airside_Severe.csv",6),("FCU_Fouling_Heating_Waterside_Moderate.csv",14),
        ("FCU_VLVLeak_Cooling_50.csv",17),("FCU_VLVStuck_Cooling_0.csv",22),
        ("FCU_OADMPRLeak_50.csv",25),("FCU_SensorBias_RMTemp_+2C.csv",28),
        ("FCU_FanOutletBlockage.csv",29),("FCU_Control_Unstable.csv",31)]
N = 1500
USE = set(["Datetime"] + FCU_COLS)

i0 = int(sys.argv[1]); i1 = int(sys.argv[2])
step = 525600 // N
for fname, label in SCEN[i0:i1]:
    fp = FCU_DIR / fname
    d = pd.read_csv(fp, usecols=lambda c: c in USE)
    d = d.iloc[::step].reset_index(drop=True)
    d["fault_label"] = label
    d.to_pickle(OUT / f"{label}.pkl")
    print(f"  cache {fname} -> {label}.pkl  ({len(d)} filas)")
print("done", i0, i1)

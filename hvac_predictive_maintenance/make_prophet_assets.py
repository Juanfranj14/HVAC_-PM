# -*- coding: utf-8 -*-
"""Prophet Forecasting del HI REAL de cada activo.

Para cada activo se construye una TRAYECTORIA DE DEGRADACIÓN con muestras reales
del modelo: se calcula HI = 100·P(normal|x) en el test y se ordenan las muestras
por salud decreciente (clase Normal primero y fallos por HI medio descendente),
de modo que la secuencia reproduce una degradación con la DISPERSIÓN REAL del
clasificador. Sobre esa serie se ajusta Prophet (tendencia por tramos + IC 95 %)
y se estima la RUL como el cruce del umbral HI = 60.

Reutiliza figures/res_<activo>.pkl (que ya contienen 'proba' e 'y_true'); no
reentrena los modelos.
"""
import warnings, logging, pickle
warnings.filterwarnings("ignore")
for n in ("prophet", "cmdstanpy"): logging.getLogger(n).setLevel(logging.ERROR)
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet

F = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures")
UMBRAL = 60.0
ASSETS = [("fcu","FCU — LBNL FDD"),("chiller","Chiller — ASHRAE RP-1043"),
          ("ahu","AHU — ASHRAE AFDD"),("boiler","Caldera — sintético")]
C_BLUE,C_GREEN,C_RED = "#1A3A5C","#1E8449","#C0392B"

def hi_trajectory(d, n_target=480):
    """Construye la trayectoria de HI ordenada por salud decreciente."""
    classes=list(d["classes"]); proba=np.asarray(d["proba"]); y=np.asarray(d["y_true"])
    idx0=classes.index(0) if 0 in classes else 0
    hi=100.0*proba[:,idx0]
    # orden de clases por HI medio descendente (Normal primero)
    order_cls=sorted(classes, key=lambda c: -hi[y==c].mean() if (y==c).any() else 0)
    seq=[]
    rng=np.random.RandomState(42)
    for c in order_cls:
        vals=hi[y==c]
        if len(vals)==0: continue
        vals=vals.copy(); rng.shuffle(vals)
        seq.append(vals)
    seq=np.concatenate(seq)
    # downsample a n_target puntos (media por bloque) para acelerar Prophet
    if len(seq)>n_target:
        k=len(seq)//n_target
        seq=seq[:k*n_target].reshape(n_target,k).mean(axis=1)
    # suavizado para resaltar la tendencia conservando dispersión
    s=pd.Series(seq).rolling(max(3,len(seq)//40),min_periods=1,center=True).mean().values
    return s

def cruce(vals, freq_h=1.0):
    for i in range(len(vals)-1):
        if vals[i]>=UMBRAL and vals[i+1]<UMBRAL:
            frac=(vals[i]-UMBRAL)/(vals[i]-vals[i+1]); return (i+frac)*freq_h
    return None

fig, axes = plt.subplots(2,2,figsize=(18,11))
fig.suptitle("Stage 4 (v2) — Prophet Forecasting del HI real por activo\n"
             "Trayectoria de degradación construida con muestras del modelo (Normal→fallos); RUL = cruce de HI=60",
             fontweight="bold", fontsize=13, y=1.005)

summary=[]
for ax,(key,title) in zip(axes.flatten(), ASSETS):
    d=pickle.load(open(F/f"res_{key}.pkl","rb"))
    s=hi_trajectory(d); n=len(s)
    ds=pd.date_range("2024-01-01", periods=n, freq="h")
    dfph=pd.DataFrame({"ds":ds,"y":np.clip(s,0,100)})
    m=Prophet(growth="linear", yearly_seasonality=False, weekly_seasonality=False,
              daily_seasonality=False, changepoint_prior_scale=0.30, interval_width=0.95)
    m.fit(dfph)
    H=max(48,int(n*0.4))
    fc=m.predict(m.make_future_dataframe(periods=H, freq="h"))
    for c in ("yhat","yhat_lower","yhat_upper"): fc[c]=np.clip(fc[c],0,100)
    hh=np.arange(n); hf=np.arange(n,n+H)
    fcf=fc.iloc[n:]
    yhat_full=fc["yhat"].values            # historico ajustado + prevision
    rul=cruce(yhat_full); rul_p=cruce(fc["yhat_lower"].values)

    ax.axhspan(60,100,color="#D5F5E3",alpha=0.5,zorder=0); ax.axhspan(45,60,color="#FCF3CF",alpha=0.6,zorder=0)
    ax.axhspan(0,45,color="#FADBD8",alpha=0.6,zorder=0)
    ax.plot(hh,dfph["y"].values,color=C_BLUE,lw=1.0,alpha=0.55,label="HI histórico (test)")
    ax.plot(hh,fc["yhat"].values[:n],color=C_GREEN,lw=2,label="Ajuste Prophet")
    ax.plot(hf,fcf["yhat"].values,color=C_RED,lw=2.4,ls="--",label="Previsión")
    ax.fill_between(hf,fcf["yhat_lower"].values,fcf["yhat_upper"].values,color=C_RED,alpha=0.15,label="IC 95%")
    ax.axhline(60,color=C_RED,lw=1.3,ls="--",alpha=0.8)
    ax.axvspan(n,n+H,alpha=0.05,color=C_RED,zorder=0)
    if rul is not None:
        ax.axvline(rul,color=C_RED,lw=1.4,ls="-.",alpha=0.8)
        ax.annotate(f"cruza HI=60\nen t≈{rul:.0f} h",xy=(rul,60),xytext=(rul+0.04*n,78),
                    arrowprops=dict(arrowstyle="->",color=C_RED,lw=1.3),fontsize=8.5,color=C_RED,
                    fontweight="bold",bbox=dict(boxstyle="round",fc="white",ec=C_RED,alpha=0.85))
        marg=n-rul
        rul_txt=(f"umbral HI=60 en t≈{rul:.0f} h" +
                 (f"  (margen {marg:.0f} h antes del fin de histórico)" if marg>0 else "  (ya en el futuro proyectado)"))
    elif yhat_full[0] < UMBRAL:
        ax.annotate("HI<60 desde t=0",xy=(2,yhat_full[0]),xytext=(0.10*n,80),
                    arrowprops=dict(arrowstyle="->",color=C_RED,lw=1.2),fontsize=8.5,color=C_RED,
                    fontweight="bold",bbox=dict(boxstyle="round",fc="white",ec=C_RED,alpha=0.85))
        rul_txt="arranca en ALERTA (HI<60 desde el inicio)"
    else:
        rul_txt="se mantiene sano (no cruza HI=60)"
    ax.set_title(f"{title}  —  {rul_txt}", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Paso de la trayectoria (h)"); ax.set_ylabel("Health Index [0-100]"); ax.set_ylim(0,100)
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    summary.append((title, rul, rul_p))

plt.tight_layout()
plt.savefig(F/"v2_prophet_4activos.png", dpi=150, bbox_inches="tight"); plt.close()
print("OK v2_prophet_4activos.png")
for t,r,rp in summary:
    print(f"  {t:<26} RUL={'%.0f h'%r if r else 'estable':>10}" + (f"  pesimista {rp:.0f} h" if rp else ""))

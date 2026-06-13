# -*- coding: utf-8 -*-
"""Genera la figura RUL: Regresión Lineal vs Prophet Forecasting (Stage 4),
fiel a la del notebook t1. Guarda figures/v2_RUL_Prophet.png y devuelve los RUL."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet
import logging
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

F = Path("/sessions/intelligent-youthful-mendel/mnt/TFM HVAC PM/figures")
UMBRAL, CRIT = 60.0, 45.0
C_BLUE, C_RED, C_GREEN, C_ORA = "#1A3A5C", "#C0392B", "#1E8449", "#D68910"

# ----- RUL lineal -----
def rul_lineal(hi, umbral=60.0, ventana=60):
    rec = hi[-ventana:]; x = np.arange(len(rec), dtype=float)
    slope, ic = np.polyfit(x, rec, 1); hi_act = rec[-1]
    if slope >= 0: return dict(rul_horas=float("inf"), r2=1.0, current_hi=float(hi_act))
    pasos = max(0.0, (umbral - hi_act)/slope)
    yhat = slope*x+ic; ss_res=np.sum((rec-yhat)**2); ss_tot=np.sum((rec-rec.mean())**2)
    return dict(rul_horas=float(pasos/60), r2=float(max(0,1-ss_res/(ss_tot+1e-12))),
                slope=float(slope), ic=float(ic), sigma=float(np.std(rec-yhat)), current_hi=float(hi_act))

# ----- serie sintética HI (degradación + cambio de régimen + estacionalidad semanal) -----
rng = np.random.default_rng(42); n_obs = 720; t_p = np.arange(n_obs, dtype=float)
HI = (92.0 - 0.025*t_p - 0.018*np.maximum(0, t_p-400)
      + 3.0*np.sin(2*np.pi*t_p/168.0) + rng.normal(0, 1.5, n_obs))
HI = np.clip(HI, 0, 100)
fechas = pd.date_range(end="2024-12-01", periods=n_obs, freq="60min")
dfph = pd.DataFrame({"ds": fechas, "y": HI})

# ----- Prophet -----
m = Prophet(growth="linear", yearly_seasonality=False, weekly_seasonality=True,
            daily_seasonality=False, changepoint_prior_scale=0.20, interval_width=0.95)
m.fit(dfph, iter=500)
fut = m.make_future_dataframe(periods=168, freq="60min", include_history=True)
fc = m.predict(fut)
for c in ["yhat","yhat_lower","yhat_upper"]:
    fc[c] = np.clip(fc[c], 0, 100)
fc_fut = fc.iloc[n_obs:].copy()

def cruce(vals, freq_min=60):
    for i in range(len(vals)-1):
        if vals[i] >= UMBRAL and vals[i+1] < UMBRAL:
            frac = (vals[i]-UMBRAL)/(vals[i]-vals[i+1]); return (i+frac)*freq_min/60.0
    return None
rul_med = cruce(fc_fut["yhat"].values); rul_pes = cruce(fc_fut["yhat_lower"].values)
lin = rul_lineal(HI)

# ============================ FIGURA (3 paneles) ============================
fig, axes = plt.subplots(1, 3, figsize=(21, 6))
fig.suptitle("Stage 4 (v2) — Health Index y RUL: Regresión Lineal vs Prophet Forecasting\n"
             "HI = 100·(1 − P_fallo) | Umbral de planificación HI=60 | Umbral crítico HI=45",
             fontweight="bold", fontsize=12, y=1.02)

# Panel A: evolución HI por escenario (FCU)
ax = axes[0]; t = np.arange(0, 240)
ESC = {"Sin fallo (op. normal)":(97,0.010,0.0,C_GREEN,"-"),
       "Fouling bat. fría moderado":(92,0.07,0.5,C_ORA,"--"),
       "Restricción de filtro":(88,0.11,1.0,"#2E86C1","-."),
       "Fuga válvula enfriamiento 50%":(80,0.17,2.0,C_RED,":"),
       "Válvula enfriamiento bloqueada":(55,0.22,3.0,"#8E44AD","--")}
np.random.seed(42)
for lbl,(hi0,dec,noi,col,ls) in ESC.items():
    s = hi0*np.exp(-dec*t/240) + noi*np.random.randn(len(t))
    ax.plot(t, np.clip(s,0,100), color=col, lw=2, ls=ls, label=lbl, alpha=0.9)
for yv,col in [(60,C_RED),(45,"#8E44AD")]:
    ax.axhline(yv, color=col, lw=1.2, ls="--", alpha=0.65)
ax.set(title="A. Evolución HI — Escenarios FCU\nHI = 100·(1 − P_fallo)",
       xlabel="Tiempo (horas)", ylabel="Health Index [0-100]", xlim=[0,240], ylim=[-2,103])
ax.legend(loc="lower left", fontsize=7, framealpha=0.9)

# Panel B: RUL lineal
ax2 = axes[1]; t_obs=np.arange(0,120); t_pred=np.arange(120,220)
hi_b=np.clip(88-0.20*t_obs+1.5*np.random.randn(120),0,100)
sl,ic=np.polyfit(t_obs[-60:],hi_b[-60:],1); extrap=sl*t_pred+ic
std_r=np.std(hi_b[-60:]-(sl*t_obs[-60:]+ic)); t_rul=(60-ic)/sl if sl<0 else None
ax2.plot(t_obs,hi_b,color=C_BLUE,lw=2.5,label="HI observado",zorder=3)
ax2.plot(t_pred,extrap,color=C_ORA,lw=2.5,ls="--",label="Extrapolación lineal",zorder=3)
ax2.fill_between(t_pred,extrap-1.96*std_r,extrap+1.96*std_r,color=C_ORA,alpha=0.15,label="IC 95% (σ residual)")
ax2.axhline(60,color=C_RED,lw=1.5,ls="--",label="Umbral HI=60")
ax2.axhline(45,color="#8E44AD",lw=1.4,ls=":",label="Umbral crítico HI=45")
if t_rul and 120<t_rul<260:
    ax2.axvline(t_rul,color=C_RED,lw=1.5,ls="-.",alpha=0.7)
    ax2.annotate(f"RUL≈{t_rul-120:.0f} h\n(lineal)",xy=(t_rul,60),xytext=(t_rul-45,74),
                 arrowprops=dict(arrowstyle="->",color=C_RED,lw=1.4),fontsize=9,color=C_RED,
                 fontweight="bold",bbox=dict(boxstyle="round",fc="white",ec=C_RED,alpha=0.85))
ax2.axvspan(120,220,alpha=0.06,color=C_ORA,zorder=0)
ax2.set(title="B. RUL — Regresión Lineal\n(tasa constante, sin estacionalidad)",
        xlabel="Tiempo (horas)", ylabel="Health Index [0-100]", xlim=[0,220], ylim=[-2,103])
ax2.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

# Panel C: Prophet
ax3 = axes[2]
h_hist=np.arange(n_obs); h_fut=np.arange(n_obs,n_obs+168)
ax3.plot(h_hist,dfph["y"].values,color=C_BLUE,lw=1.0,alpha=0.5,label="HI histórico (720 h)")
ax3.plot(h_hist,fc["yhat"].values[:n_obs],color=C_GREEN,lw=1.8,label="Ajuste Prophet")
ax3.plot(h_fut,fc_fut["yhat"].values,color=C_RED,lw=2.5,ls="--",label="Previsión Prophet (168 h)")
ax3.fill_between(h_fut,fc_fut["yhat_lower"].values,fc_fut["yhat_upper"].values,
                 color=C_RED,alpha=0.15,label="IC 95%")
ax3.axhline(60,color=C_RED,lw=1.5,ls="--",alpha=0.8); ax3.axhline(45,color="#8E44AD",lw=1.4,ls=":")
ax3.axvspan(n_obs,n_obs+168,alpha=0.06,color=C_RED,zorder=0)
ax3.axvline(400,color=C_GREY if (C_GREY:="#626567") else "#626567",lw=1.2,ls=":",alpha=0.6)
ax3.text(400,12,"cambio de\nrégimen t=400h",fontsize=7,color="#626567",ha="center")
if rul_med:
    xr=n_obs+rul_med
    ax3.axvline(xr,color=C_RED,lw=1.5,ls="-.",alpha=0.7)
    ax3.annotate(f"RUL≈{rul_med:.0f} h\n(Prophet)",xy=(xr,60),xytext=(xr-150,40),
                 arrowprops=dict(arrowstyle="->",color=C_RED,lw=1.4),fontsize=9,color=C_RED,
                 fontweight="bold",bbox=dict(boxstyle="round",fc="white",ec=C_RED,alpha=0.85))
ax3.set(title="C. RUL — Prophet Forecasting\n(changepoints + estacionalidad semanal + IC 95%)",
        xlabel="Tiempo (horas)", ylabel="Health Index [0-100]", ylim=[-2,103])
ax3.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

plt.tight_layout()
plt.savefig(F/"v2_RUL_Prophet.png", dpi=150, bbox_inches="tight"); plt.close()
print(f"OK v2_RUL_Prophet.png")
print(f"RUL lineal   : {lin['rul_horas']:.0f} h (R2={lin['r2']:.3f})")
print(f"RUL Prophet  : {rul_med:.0f} h (mediana) | pesimista {rul_pes:.0f} h" if rul_med else "Prophet estable")

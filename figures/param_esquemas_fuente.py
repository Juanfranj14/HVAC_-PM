# -*- coding: utf-8 -*-
import cairosvg
# tipos -> (color, etiqueta)
TY={"T":("#C0392B","Temp"),"Q":("#2E5FA3","Caudal"),"P":("#C77C0B","Presión"),
    "C":("#7D3C98","Señal/control"),"H":("#138D75","Humedad"),"R":("#5F6B7A","Rendim."),
    "S":("#3E8E4E","Consigna"),"A":("#9AA0A6","Auxiliar")}
def chipw(t): return int(len(t)*6.4)+30
def build(fname,title,subtitle,zones):
    # zones: list of (zone_name, [(code,type),...])
    PAD=18; ZW=0; gap=16
    # ancho de cada zona segun chip mas ancho
    zwidths=[max(150,max([chipw(c) for c,_ in items]+[len(zn)*6])+24) for zn,items in zones]
    W=PAD*2+sum(zwidths)+gap*(len(zones)-1)
    maxchips=max(len(items) for _,items in zones)
    ztop=96; chh=26; cgap=7
    ZH=34+ maxchips*(chh+cgap)+12
    H=ztop+ZH+70
    S=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, Helvetica, sans-serif">']
    S.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    S.append(f'<text x="{W/2}" y="36" text-anchor="middle" font-size="19" font-weight="700" fill="#1A1A1A">{title}</text>')
    S.append(f'<text x="{W/2}" y="58" text-anchor="middle" font-size="12.5" fill="#666">{subtitle}</text>')
    x=PAD
    for i,(zn,items) in enumerate(zones):
        w=zwidths[i]
        S.append(f'<rect x="{x}" y="{ztop}" width="{w}" height="{ZH}" rx="9" fill="#F7F9FB" stroke="#C9D2DA" stroke-width="1.3"/>')
        S.append(f'<rect x="{x}" y="{ztop}" width="{w}" height="30" rx="9" fill="#1A3A5C"/>')
        S.append(f'<rect x="{x}" y="{ztop+14}" width="{w}" height="16" fill="#1A3A5C"/>')
        S.append(f'<text x="{x+w/2}" y="{ztop+20}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">{zn}</text>')
        cy=ztop+42
        for code,ty in items:
            col=TY[ty][0]
            S.append(f'<rect x="{x+10}" y="{cy}" width="{w-20}" height="{chh}" rx="6" fill="#FFFFFF" stroke="{col}" stroke-width="1.1"/>')
            S.append(f'<circle cx="{x+22}" cy="{cy+chh/2}" r="4.5" fill="{col}"/>')
            S.append(f'<text x="{x+34}" y="{cy+17}" font-size="11.3" fill="#222">{code}</text>')
            cy+=chh+cgap
        if i<len(zones)-1:
            ax=x+w+gap/2
            S.append(f'<path d="M{x+w+2},{ztop+ZH/2} L{x+w+gap-2},{ztop+ZH/2}" stroke="#9AA0A6" stroke-width="2.4" marker-end="url(#ar)"/>')
        x+=w+gap
    # leyenda
    S.insert(2,'<defs><marker id="ar" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.6"/></marker></defs>')
    ly=ztop+ZH+30; lx=PAD
    S.append(f'<text x="{lx}" y="{ly}" font-size="11" font-weight="700" fill="#555">Tipo de magnitud:</text>'); lx+=140
    for k in ["T","Q","P","C","H","R","S","A"]:
        col,lab=TY[k]
        S.append(f'<circle cx="{lx}" cy="{ly-4}" r="5" fill="{col}"/>')
        S.append(f'<text x="{lx+10}" y="{ly}" font-size="11" fill="#444">{lab}</text>')
        lx+=int(len(lab)*6.5)+34
    S.append('</svg>')
    svg="\n".join(S)
    open(fname+".svg","w",encoding="utf-8").write(svg)
    cairosvg.svg2png(bytestring=svg.encode(),write_to=fname+".png",output_width=min(2200,int(W*1.7)))
    print("OK",fname,f"({W}x{H})")

build("param_fcu","FCU — Fancoil: parámetros medidos por zona del proceso",
 "Flujo de aire: entradas → mezcla → batería de frío → batería de calor → ventilador → sala",
 [("Entradas de aire (OA/RA)",[("FCU_OAT","T"),("FCU_OA_HUMD","H"),("FCU_OA_CFM","Q"),("FCU_DMPR","C"),("FCU_DMPR_DM","C"),("FCU_RAT","T"),("FCU_RA_HUMD","H")]),
  ("Mezcla (MA)",[("FCU_MAT","T"),("FCU_MA_HUMD","H")]),
  ("Batería de frío",[("FCU_CVLV","C"),("FCU_CVLV_DM","C"),("FCU_CLG_GPM","Q"),("FCU_CLG_EWT","T"),("FCU_CLG_RWT","T")]),
  ("Batería de calor",[("FCU_HVLV","C"),("FCU_HVLV_DM","C"),("FCU_HTG_GPM","Q"),("FCU_HTG_EWT","T"),("FCU_HTG_RWT","T")]),
  ("Ventilador / impulsión (DA)",[("FAN_CTRL","C"),("FCU_SPD","C"),("FCU_DAT","T"),("FCU_DA_CFM","Q"),("FCU_DA_HUMD","H")]),
  ("Sala / control",[("RM_TEMP","T"),("RMCLGSPT","S"),("RMHTGSPT","S"),("FCU_CTRL","C"),("FCU_WAT","T")])])

build("param_chiller","Chiller — Enfriadora: parámetros del ciclo de refrigeración",
 "Compresor → condensador → expansión → evaporador (lados refrigerante y agua)",
 [("Compresor",[("Amps","C"),("RLA%","R"),("kW","R"),("COP","R"),("T_suc","T"),("Tsh_suc","T"),("TR_dis","T"),("Tsh_dis","T")]),
  ("Lubricación (aceite)",[("TO_sump","T"),("TO_feed","T"),("PO_feed","P"),("PO_net","P")]),
  ("Condensador",[("TWCI","T"),("TWCO","T"),("FWC","Q"),("PRC","P"),("TRC","T"),("TRC_sub","T"),("TCA","T")]),
  ("Evaporador",[("TWEI","T"),("TWEO","T"),("FWE","Q"),("PRE","P"),("TRE","T"),("TEA","T")]),
  ("Rendimiento / estado",[("Cooling Tons","R"),("kW/Ton","R"),("P_lift","P"),("Unit Status","A"),("Active Fault","A")])])

build("param_ahu","AHU — Climatizadora: parámetros medidos por zona del proceso",
 "Mezcla (OA/RA) → batería de calor → batería de frío → ventilador → impulsión",
 [("Entradas (OA/RA)",[("Outdoor Air Temp","T"),("OA Damper sig.","C"),("Return Air Temp","T"),("RA Damper sig.","C"),("Exhaust Damper sig.","C")]),
  ("Mezcla (MA)",[("Mixed Air Temp","T")]),
  ("Batería de calor",[("Heating Coil Valve","C")]),
  ("Batería de frío",[("Cooling Coil Valve","C")]),
  ("Ventilador / impulsión",[("Supply Fan Status","C"),("Fan Speed sig.","C"),("Supply Air Temp","T"),("SA Temp Set Point","S"),("Duct Static Press.","P")]),
  ("Auxiliares",[("Occupancy Mode","A"),("Fault GT (etiqueta)","A")])])

build("param_boiler","Caldera (sintética): parámetros del proceso de combustión e hidráulico",
 "Quemador → cámara/intercambiador → vía de humos (lado agua y lado humos)",
 [("Quemador / combustión",[("BOILER_GAS_PRESSURE","P"),("BOILER_FLAME_SIGNAL","C"),("BOILER_BURNER_CYCLES","C")]),
  ("Cámara / intercambiador",[("BOILER_SUPPLY_TEMP","T"),("BOILER_RETURN_TEMP","T"),("BOILER_WATER_PRESSURE","P"),("BOILER_FLOW_RATE","Q")]),
  ("Vía de humos",[("BOILER_FLUE_TEMP","T"),("BOILER_FLUE_CO2","R"),("BOILER_FLUE_CO","R")]),
  ("Rendimiento / entorno",[("BOILER_EFFICIENCY","R"),("BOILER_AMBIENT_TEMP","T")])])

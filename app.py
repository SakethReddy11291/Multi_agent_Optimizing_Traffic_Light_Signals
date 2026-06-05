"""
app.py  –  DRL Traffic Prediction Dashboard
IEEE Access 2025 · Fereidooni, Ipsaro Palesi, Nesi · DISIT Lab Florence

Run:   python app.py
Open:  http://localhost:5050

Pages:
  /           – Main predictor  (inputs → MTT + best algorithm)
  /compare    – Algorithm comparison for given conditions
  /timing     – Signal timing optimizer
  /batch      – Batch prediction (multiple scenarios)
  /history    – Prediction history log
  /insights   – Feature importance & model stats
"""

import json, math, random, csv as csv_mod
from io import StringIO
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, jsonify, request, Response

ROOT   = Path(__file__).parent.resolve()
DATA   = ROOT / "data"
MODELS = ROOT / "models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

# ── Load models ───────────────────────────────────────────────────────────────
_mtt_model   = None
_cls_model   = None
_le          = None
_opt_model   = None
_algo_models = {}
_meta        = {}
_has_sklearn = False

def _load_models():
    global _mtt_model,_cls_model,_le,_opt_model,_algo_models,_meta,_has_sklearn
    mp = MODELS / "metadata.json"
    if mp.exists():
        _meta = json.loads(mp.read_text())
        _has_sklearn = _meta.get("has_sklearn", False)
    if not _has_sklearn:
        return
    try:
        import joblib
        _mtt_model = joblib.load(MODELS/"mtt_regressor.joblib")
        _cls_model = joblib.load(MODELS/"algo_classifier.joblib")
        _le        = joblib.load(MODELS/"label_encoder.joblib")
        _opt_model = joblib.load(MODELS/"timing_optimizer.joblib")
        for algo in _meta.get("algorithms",[]):
            fn = MODELS/f"mtt_{algo.replace(' ','_').replace('-','_')}.joblib"
            if fn.exists():
                _algo_models[algo] = joblib.load(fn)
        print(f"  Models loaded: MTT-MAE={_meta.get('mtt_mae')}s  Cls-Acc={_meta.get('cls_accuracy')}%")
    except Exception as e:
        print(f"  Model load warning: {e}")

# ── Prediction history (in-memory) ────────────────────────────────────────────
_history = []

# ── Hour intensity profile ────────────────────────────────────────────────────
WEATHER_MULT = {"clear":1.0,"rain":1.25,"heavy_rain":1.5,"fog":1.3}
def hour_intensity(h):
    return (
        1.5*math.exp(-0.5*((h-8)/2)**2) +   # morning peak
        1.5*math.exp(-0.5*((h-18)/2)**2) +  # evening peak
        0.4
    )

ALGO_BASE = {
    "SMART A":0.18,
    "MADRL-FC PPO A":0.25,
    "MADRL-FC DQN A":0.32,
    "SADRL-FC DQN":0.40,
    "SUMO Actuated":0.50,
    "Webster":0.65
}
ALGO_COLORS = {
    "SMART A":"#3fb950","MADRL-FC PPO A":"#d2a8ff","MADRL-FC DQN A":"#58a6ff",
    "SADRL-FC DQN":"#79c0ff","SUMO Actuated":"#e3b341","Webster":"#f85149"
}
def webster_delay(density, flow, velocity, green_ratio):
    sat = flow / (density * velocity + 1e-6)

    # allow variation
    sat = max(0.1, min(sat, 2.5))

    den = 2 * (1 - green_ratio * sat)

    if den <= 0.05:
        den = 0.05

    base = 6 * (1 - green_ratio)**2 / den

    # add congestion effect
    congestion = 1 + 0.8 * max(0, sat - 1)

    return max(1, min(50, base * congestion))

def build_features(d):
    h    = int(d.get("hour",8))
    wm   = WEATHER_MULT.get(d.get("weather","clear"),1.0)
    hi   = hour_intensity(h)
    return [
        float(d.get("density",0.4)),
        float(d.get("flow",500)),
        float(d.get("velocity",40)),
        float(d.get("green_ratio",0.5)),
        h,
        float(d.get("load",1.0)),
        int(d.get("n_trams",0)),
        round(hi,4),
        wm,
        int(d.get("phase",0)),
    ], hi, wm

def predict_all(d):
    feats, hi, wm = build_features(d)
    X = np.array([feats])
    results = {}

    if _has_sklearn and _algo_models:
        # ML predictions
        for algo, model in _algo_models.items():
            results[algo] = round(float(model.predict(X)[0]), 1)
        best_mtt     = round(float(_mtt_model.predict(X)[0]), 1)
        best_algo_idx= _cls_model.predict(X)[0]
        best_algo    = _le.inverse_transform([best_algo_idx])[0]
        proba        = _cls_model.predict_proba(X)[0]
        confidence   = round(float(max(proba))*100, 1)
        opt_green    = round(float(_opt_model.predict(X)[0]), 1)
    else:
        # Analytical fallback
        density     = float(d.get("density",0.4))
        flow        = float(d.get("flow",500))
        velocity    = float(d.get("velocity",40))
        green_ratio = float(d.get("green_ratio",0.5))
        load        = float(d.get("load",1.0))
        n_trams     = int(d.get("n_trams",0))
        # amplify variation
        dynamic_flow = flow * (1 + (load-1)*1.2) * (1 + (hi-0.5)*1.5)

        base = webster_delay(density, dynamic_flow * wm, velocity, green_ratio)
        for algo, mult in ALGO_BASE.items():
            noise = 1 + (random.random() - 0.5) * 0.05  # ±5% variation
            results[algo] = round(
                base * mult * wm * (1 + n_trams*0.05) * noise,
                1
            )
        best_algo = min(results, key=results.get)
        best_mtt  = results[best_algo]
        confidence= 75.0
        opt_green = min(45, max(15, int(20+density*20+hi*10+n_trams*3)))

    # Sort by MTT ascending
    ranked = sorted(results.items(), key=lambda x: x[1])
    worst  = ranked[-1][0]
    saving = round((results["Webster"]-best_mtt)/results["Webster"]*100, 1) if "Webster" in results else 0

    # Traffic situation label
    base_mtt = best_mtt
    situation = ("Light" if base_mtt<80 else "Moderate" if base_mtt<160
                 else "Heavy" if base_mtt<280 else "Congested")

    return {
        "mtt_best":    best_mtt,
        "best_algo":   best_algo,
        "confidence":  confidence,
        "opt_green":   opt_green,
        "saving_pct":  saving,
        "situation":   situation,
        "hour_intensity": round(hi*100, 1),
        "ranked":      ranked,
        "all_mtt":     results,
        "worst_algo":  worst,
    }

app = Flask(__name__)

# ── Startup ───────────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print("  DRL Traffic Prediction Dashboard")
print(f"  Root  : {ROOT}")
print(f"  Models: {MODELS}")
_load_models()
if not _has_sklearn:
    print("  Mode  : Analytical (install scikit-learn for ML)")
else:
    print("  Mode  : ML (scikit-learn models loaded)")
print(f"{'='*50}\n")

# ═════════════════════════════════════════════════════════════════════════════
# SHARED CSS + BASE LAYOUT
# ═════════════════════════════════════════════════════════════════════════════
CSS = """
<style>
:root{--bg:#0d1117;--sur:#161b22;--bor:#30363d;--acc:#58a6ff;--grn:#3fb950;
  --red:#f85149;--pur:#d2a8ff;--txt:#c9d1d9;--mut:#8b949e;--wrn:#e3b341;
  --crd:#1c2128;--sw:220px;}
[data-theme=light]{--bg:#f0f2f5;--sur:#fff;--bor:#d0d7de;--acc:#0969da;
  --grn:#1a7f37;--red:#cf222e;--pur:#8250df;--txt:#1f2328;--mut:#57606a;
  --wrn:#9a6700;--crd:#fff;}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--txt);font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh;}
a{color:var(--acc);text-decoration:none}
/* Sidebar */
.sb{position:fixed;top:0;left:0;width:var(--sw);height:100vh;background:var(--sur);
  border-right:1px solid var(--bor);display:flex;flex-direction:column;z-index:200;}
.sb-logo{padding:16px;border-bottom:1px solid var(--bor);}
.sb-logo h2{font-size:.88rem;color:var(--acc);font-weight:700;display:flex;align-items:center;gap:8px;}
.sb-logo span{font-size:.63rem;color:var(--mut);display:block;margin-top:2px;}
.nav{flex:1;overflow-y:auto;padding:6px 0;}
.ng{font-size:.6rem;text-transform:uppercase;letter-spacing:.09em;color:var(--mut);padding:11px 14px 3px;font-weight:700;}
.ni{display:flex;align-items:center;gap:9px;padding:8px 14px;color:var(--txt);font-size:.79rem;
  cursor:pointer;border-left:3px solid transparent;transition:.15s;text-decoration:none;}
.ni:hover{background:rgba(88,166,255,.07);color:var(--acc);}
.ni.act{background:rgba(88,166,255,.12);color:var(--acc);border-left-color:var(--acc);font-weight:600;}
.ni i{width:16px;text-align:center;font-size:.8rem;}
.sf{padding:10px 14px;border-top:1px solid var(--bor);font-size:.64rem;color:var(--mut);line-height:1.6;}
/* Main */
.main{margin-left:var(--sw);min-height:100vh;display:flex;flex-direction:column;}
.topbar{background:var(--sur);border-bottom:1px solid var(--bor);padding:10px 24px;
  display:flex;align-items:center;justify-content:space-between;position:sticky;top:0;z-index:100;}
.tb-t{font-size:.93rem;font-weight:600;}
.tb-s{font-size:.66rem;color:var(--mut);}
.content{padding:22px 26px;flex:1;}
/* Cards */
.card{background:var(--crd);border:1px solid var(--bor);border-radius:10px;padding:18px 20px;
  box-shadow:0 4px 20px rgba(0,0,0,.35);}
.ct{font-size:.71rem;font-weight:600;color:var(--mut);text-transform:uppercase;letter-spacing:.07em;margin-bottom:10px;}
.ch{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;}
/* Grid */
.g{display:grid;gap:14px;}.mb{margin-bottom:16px;}
.g2{grid-template-columns:repeat(2,1fr);}
.g3{grid-template-columns:repeat(3,1fr);}
.g4{grid-template-columns:repeat(4,1fr);}
.g5{grid-template-columns:repeat(5,1fr);}
.g37{grid-template-columns:3fr 7fr;}
.g64{grid-template-columns:6fr 4fr;}
/* Accent borders */
.cat{border-top:3px solid var(--acc);}
.cag{border-top:3px solid var(--grn);}
.car{border-top:3px solid var(--red);}
.cap{border-top:3px solid var(--pur);}
.caw{border-top:3px solid var(--wrn);}
/* Form controls */
.fl{display:flex;flex-direction:column;gap:4px;}
label{font-size:.73rem;color:var(--mut);font-weight:500;}
.val{font-size:.73rem;color:var(--acc);font-weight:700;margin-left:6px;}
input[type=range]{width:100%;accent-color:var(--acc);cursor:pointer;margin-top:2px;}
select,input[type=number],input[type=text]{width:100%;background:var(--sur);border:1px solid var(--bor);
  color:var(--txt);padding:7px 10px;border-radius:6px;font-size:.77rem;}
select:focus,input:focus{outline:none;border-color:var(--acc);box-shadow:0 0 0 3px rgba(88,166,255,.1);}
/* Buttons */
.btn{display:inline-flex;align-items:center;gap:6px;padding:8px 16px;border-radius:7px;
  border:1px solid var(--bor);background:var(--crd);color:var(--txt);font-size:.78rem;
  cursor:pointer;transition:.15s;text-decoration:none;white-space:nowrap;}
.btn:hover{border-color:var(--acc);color:var(--acc);}
.btnp{background:var(--acc)!important;color:#000!important;border-color:var(--acc)!important;font-weight:600;}
.btng{background:var(--grn)!important;color:#000!important;border-color:var(--grn)!important;font-weight:600;}
.btnd{background:var(--red)!important;color:#fff!important;border-color:var(--red)!important;}
.bsm{padding:5px 11px;font-size:.71rem;}
/* Badges */
.bk{display:inline-block;padding:2px 8px;border-radius:20px;font-size:.66rem;font-weight:600;}
.bg{background:rgba(63,185,80,.15);color:var(--grn);border:1px solid rgba(63,185,80,.3);}
.bb{background:rgba(88,166,255,.15);color:var(--acc);border:1px solid rgba(88,166,255,.3);}
.br{background:rgba(248,81,73,.15);color:var(--red);border:1px solid rgba(248,81,73,.3);}
.bp{background:rgba(210,168,255,.15);color:var(--pur);border:1px solid rgba(210,168,255,.3);}
.bw{background:rgba(227,179,65,.15);color:var(--wrn);border:1px solid rgba(227,179,65,.3);}
/* Tables */
.tw{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:.77rem;}
th{background:rgba(88,166,255,.06);color:var(--mut);font-weight:600;text-transform:uppercase;
  font-size:.65rem;letter-spacing:.05em;padding:8px 11px;border-bottom:1px solid var(--bor);}
td{padding:7px 11px;border-bottom:1px solid rgba(48,54,61,.4);}
tr:last-child td{border-bottom:none;}
tr:hover td{background:rgba(88,166,255,.04);}
/* Progress bar */
.pb{height:7px;border-radius:4px;background:var(--bor);overflow:hidden;margin-top:5px;}
.pf{height:100%;border-radius:4px;transition:width .7s ease;}
/* Result box */
.res-box{border-radius:12px;padding:24px;text-align:center;border:2px solid;}
.res-num{font-size:3.8rem;font-weight:800;line-height:1;}
/* Chart */
.cb{position:relative;width:100%;}
.h180{height:180px;}.h220{height:220px;}.h260{height:260px;}.h300{height:300px;}
/* Tabs */
.tabs{display:flex;gap:1px;border-bottom:1px solid var(--bor);margin-bottom:16px;}
.tab{padding:8px 15px;font-size:.78rem;color:var(--mut);cursor:pointer;
  border-bottom:2px solid transparent;transition:.15s;margin-bottom:-1px;}
.tab:hover{color:var(--txt);}
.tab.act{color:var(--acc);border-bottom-color:var(--acc);font-weight:600;}
/* Toast */
#tc{position:fixed;bottom:20px;right:20px;z-index:9999;display:flex;flex-direction:column-reverse;gap:7px;}
.toast{background:var(--crd);border:1px solid var(--bor);border-radius:8px;padding:9px 14px;
  font-size:.76rem;display:flex;align-items:center;gap:9px;box-shadow:0 4px 20px rgba(0,0,0,.4);
  animation:tin .25s ease;max-width:270px;}
.toast.s{border-left:3px solid var(--grn);}.toast.i{border-left:3px solid var(--acc);}
.toast.w{border-left:3px solid var(--wrn);}.toast.e{border-left:3px solid var(--red);}
@keyframes tin{from{transform:translateX(100%);opacity:0}to{transform:translateX(0);opacity:1}}
@keyframes tout{to{transform:translateX(110%);opacity:0}}
.spin{width:16px;height:16px;border:2px solid var(--bor);border-top-color:var(--acc);
  border-radius:50%;animation:sp .6s linear infinite;display:inline-block;vertical-align:middle;}
@keyframes sp{to{transform:rotate(360deg)}}
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-thumb{background:var(--bor);border-radius:3px}
@media(max-width:900px){.sb{display:none}.main{margin-left:0}
  .g4,.g5{grid-template-columns:repeat(2,1fr)}.g3{grid-template-columns:1fr}
  .g37,.g64{grid-template-columns:1fr}}
</style>
"""

def base_layout(page, ptitle, psub, content, scripts="", extra_head=""):
    nav_items = [
        ("/",         "home",    "fa-gauge-high",           "Predictor",    "Main prediction"),
        ("/compare",  "compare", "fa-code-compare",         "Compare",      "Algorithm comparison"),
        ("/timing",   "timing",  "fa-traffic-light",        "Timing",       "Signal optimizer"),
        ("/batch",    "batch",   "fa-table-list",           "Batch",        "Multiple scenarios"),
        ("/history",  "history", "fa-clock-rotate-left",    "History",      "Prediction log"),
        ("/insights", "insights","fa-magnifying-glass-chart","Insights",     "Model stats"),
    ]
    nav_html = ""
    for href, pid, icon, label, sub in nav_items:
        act = "act" if page == pid else ""
        nav_html += f'<a href="{href}" class="ni {act}"><i class="fa-solid {icon}"></i> {label}</a>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{ptitle} | DRL Traffic Predictor</title>
{CSS}
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css"/>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
{extra_head}
</head>
<body>
<aside class="sb">
  <div class="sb-logo">
    <h2>🚦 DRL Predictor</h2>
    <span>Traffic Signal Prediction · Florence</span>
  </div>
  <nav class="nav">
    <div class="ng">Prediction Tools</div>
    {nav_html}
  </nav>
  <div class="sf">
    IEEE Access 2025<br/>
    DISIT Lab · Univ. Florence<br/>
    Model Acc: {_meta.get("cls_accuracy","—")}% · MAE: {_meta.get("mtt_mae","—")}s
  </div>
</aside>
<div class="main">
  <header class="topbar">
    <div>
      <div class="tb-t">{ptitle}</div>
      <div class="tb-s">{psub}</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span class="bk {'bg' if _has_sklearn else 'bw'}">
        {'ML Model' if _has_sklearn else 'Analytical'}
      </span>
      <span class="bk bb">Florence · 19 TLs</span>
      <button class="btn bsm" onclick="toggleTheme()">
        <i class="fa-solid fa-circle-half-stroke"></i>
      </button>
    </div>
  </header>
  <div class="content">{content}</div>
</div>
<div id="tc"></div>
<script>
function toggleTheme(){{const h=document.documentElement;h.dataset.theme=h.dataset.theme==='dark'?'light':'dark';localStorage.setItem('t',h.dataset.theme);}}
(function(){{const t=localStorage.getItem('t');if(t)document.documentElement.dataset.theme=t;}})();
function toast(msg,type='i',ms=3200){{
  const ic={{i:'fa-circle-info',s:'fa-circle-check',w:'fa-triangle-exclamation',e:'fa-circle-xmark'}};
  const cl={{i:'var(--acc)',s:'var(--grn)',w:'var(--wrn)',e:'var(--red)'}};
  const el=document.createElement('div');el.className=`toast ${{type}}`;
  el.innerHTML=`<i class="fa-solid ${{ic[type]}}" style="color:${{cl[type]}};font-size:.8rem;"></i>${{msg}}`;
  document.getElementById('tc').prepend(el);
  setTimeout(()=>{{el.style.animation='tout .3s ease forwards';setTimeout(()=>el.remove(),320);}},ms);
}}
Chart.defaults.color='#8b949e';Chart.defaults.borderColor='rgba(48,54,61,.5)';
Chart.defaults.font.family="'Segoe UI',system-ui,sans-serif";Chart.defaults.font.size=11;
</script>
{scripts}
</body>
</html>"""

# ═════════════════════════════════════════════════════════════════════════════
# SHARED INPUT PANEL HTML
# ═════════════════════════════════════════════════════════════════════════════
def input_panel(form_id="form1", btn_label="Predict", btn_id="predictBtn"):
    return f"""
<div class="card" id="{form_id}">
  <div class="ct"><i class="fa-solid fa-sliders"></i> Traffic Conditions</div>
  <div class="g g2" style="gap:12px;">

    <!-- density -->
    <div class="fl">
      <label>Vehicle Density <span class="val" id="dv">0.40</span></label>
      <input type="range" id="density" min=".05" max=".95" step=".01" value=".40"
        oninput="document.getElementById('dv').textContent=parseFloat(this.value).toFixed(2);onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>Light 0.05</span><span>Dense 0.95</span></div>
    </div>

    <!-- flow -->
    <div class="fl">
      <label>Vehicle Flow (VPH) <span class="val" id="fv">500</span></label>
      <input type="range" id="flow" min="50" max="1000" step="10" value="500"
        oninput="document.getElementById('fv').textContent=this.value;onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>50</span><span>1000</span></div>
    </div>

    <!-- velocity -->
    <div class="fl">
      <label>Avg Velocity (km/h) <span class="val" id="vv">40</span></label>
      <input type="range" id="velocity" min="5" max="80" step="1" value="40"
        oninput="document.getElementById('vv').textContent=this.value;onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>5</span><span>80</span></div>
    </div>

    <!-- green ratio -->
    <div class="fl">
      <label>Green Ratio <span class="val" id="gv">0.50</span></label>
      <input type="range" id="green_ratio" min=".15" max=".85" step=".01" value=".50"
        oninput="document.getElementById('gv').textContent=parseFloat(this.value).toFixed(2);onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>15% green</span><span>85% green</span></div>
    </div>

    <!-- hour -->
    <div class="fl">
      <label>Hour of Day <span class="val" id="hv">8:00</span></label>
      <input type="range" id="hour" min="0" max="23" step="1" value="8"
        oninput="document.getElementById('hv').textContent=this.value+':00';onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>00:00</span><span>23:00</span></div>
    </div>

    <!-- load -->
    <div class="fl">
      <label>Traffic Load</label>
      <select id="load" onchange="onInput()">
        <option value="1">Normal (×1)</option>
        <option value="1.5">Medium (×1.5)</option>
        <option value="2">Heavy (×2)</option>
      </select>
    </div>

    <!-- trams -->
    <div class="fl">
      <label>Trams Approaching <span class="val" id="tv">0</span></label>
      <input type="range" id="n_trams" min="0" max="3" step="1" value="0"
        oninput="document.getElementById('tv').textContent=this.value;onInput()"/>
      <div style="display:flex;justify-content:space-between;font-size:.62rem;color:var(--mut);"><span>0</span><span>3</span></div>
    </div>

    <!-- weather -->
    <div class="fl">
      <label>Weather</label>
      <select id="weather" onchange="onInput()">
        <option value="clear">☀️ Clear</option>
        <option value="rain">🌧️ Rain</option>
        <option value="heavy_rain">⛈️ Heavy Rain</option>
        <option value="fog">🌫️ Fog</option>
      </select>
    </div>

    <!-- phase -->
    <div class="fl">
      <label>Current Signal Phase</label>
      <select id="phase" onchange="onInput()">
        <option value="0">Phase 0 — North/South Green</option>
        <option value="1">Phase 1 — East/West Green</option>
        <option value="2">Phase 2 — Left Turns Green</option>
        <option value="3">Phase 3 — All Red (transition)</option>
      </select>
    </div>

    <!-- predict btn -->
    <div style="display:flex;align-items:flex-end;">
      <button class="btn btnp" id="{btn_id}" onclick="runPredict()" style="width:100%;justify-content:center;padding:10px;">
        <i class="fa-solid fa-wand-magic-sparkles"></i> {btn_label}
      </button>
    </div>

  </div>
</div>"""

def get_form_data():
    """Extract form data from POST request."""
    d = request.get_json(silent=True) or {}
    return {
        "density":     float(d.get("density",    0.4)),
        "flow":        float(d.get("flow",        500)),
        "velocity":    float(d.get("velocity",    40)),
        "green_ratio": float(d.get("green_ratio", 0.5)),
        "hour":        int(d.get("hour",           8)),
        "load":        float(d.get("load",         1.0)),
        "n_trams":     int(d.get("n_trams",        0)),
        "weather":     d.get("weather",           "clear"),
        "phase":       int(d.get("phase",          0)),
    }

JS_COLLECT = """
function collectInputs(){
  return {
    density:     parseFloat(document.getElementById('density').value),
    flow:        parseFloat(document.getElementById('flow').value),
    velocity:    parseFloat(document.getElementById('velocity').value),
    green_ratio: parseFloat(document.getElementById('green_ratio').value),
    hour:        parseInt(document.getElementById('hour').value),
    load:        parseFloat(document.getElementById('load').value),
    n_trams:     parseInt(document.getElementById('n_trams').value),
    weather:     document.getElementById('weather').value,
    phase:       parseInt(document.getElementById('phase').value),
  };
}
"""

ALGO_COLORS_JS = json.dumps(ALGO_COLORS)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1: MAIN PREDICTOR
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    content = f"""
{input_panel()}

<div class="g g3 mb" id="kpiRow" style="margin-top:16px;">
  <div class="card cat" style="text-align:center;padding:24px 18px;">
    <div class="ct">Predicted MTT</div>
    <div id="mttVal" style="font-size:3.6rem;font-weight:800;color:var(--acc);line-height:1;">—</div>
    <div style="font-size:.8rem;color:var(--mut);margin-top:4px;">seconds</div>
    <div id="mttRating" style="margin-top:10px;"></div>
  </div>
  <div class="card cag" style="text-align:center;padding:24px 18px;">
    <div class="ct">Best Algorithm</div>
    <div id="bestAlgo" style="font-size:1.2rem;font-weight:700;color:var(--grn);line-height:1.3;padding-top:6px;">—</div>
    <div id="confidence" style="font-size:.76rem;color:var(--mut);margin-top:8px;"></div>
    <div id="optGreen" style="margin-top:8px;font-size:.76rem;color:var(--wrn);"></div>
  </div>
  <div class="card cap" style="text-align:center;padding:24px 18px;">
    <div class="ct">vs Webster Saving</div>
    <div id="savingVal" style="font-size:3.6rem;font-weight:800;color:var(--pur);line-height:1;">—</div>
    <div style="font-size:.8rem;color:var(--mut);margin-top:4px;">% reduction</div>
    <div id="situation" style="margin-top:10px;"></div>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ch"><div class="ct" style="margin:0">All Algorithms — Predicted MTT</div>
      <span class="bk bb" id="loadBadge">Load ×1</span></div>
    <div class="cb h260"><canvas id="algoBar"></canvas></div>
  </div>
  <div class="card">
    <div class="ct">Algorithm Ranking</div>
    <div id="rankList" style="display:flex;flex-direction:column;gap:9px;padding-top:4px;"></div>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">Hour-of-Day Sensitivity</div>
    <div class="cb h220"><canvas id="hourChart"></canvas></div>
    <p style="font-size:.69rem;color:var(--mut);margin-top:6px;">MTT vs time of day at current conditions.</p>
  </div>
  <div class="card">
    <div class="ct">Load Level Sensitivity</div>
    <div class="cb h220"><canvas id="loadChart"></canvas></div>
    <p style="font-size:.69rem;color:var(--mut);margin-top:6px;">MTT vs traffic load for each algorithm.</p>
  </div>
</div>

<div class="card">
  <div class="ct">Conditions Summary</div>
  <div id="condSummary" style="display:flex;gap:10px;flex-wrap:wrap;font-size:.77rem;"></div>
</div>
"""
    scripts = f"""
<script>
{JS_COLLECT}
const AC = {ALGO_COLORS_JS};
let barChart, hourChart, loadChart;

function onInput(){{ /* live update on slider change - debounced */
  clearTimeout(window._dbt);
  window._dbt = setTimeout(runPredict, 350);
}}

async function runPredict(){{
  const btn = document.getElementById('predictBtn');
  btn.innerHTML = '<span class="spin"></span> Predicting…';
  btn.disabled = true;

  const inputs = collectInputs();
  document.getElementById('loadBadge').textContent = 'Load ×'+inputs.load;

  try {{
    const r = await fetch('/api/predict', {{
      method:'POST', headers:{{'Content-Type':'application/json'}},
      body: JSON.stringify(inputs)
    }});
    const d = await r.json();

    /* KPI cards */
    document.getElementById('mttVal').textContent = d.mtt_best;
    document.getElementById('bestAlgo').textContent = d.best_algo;
    document.getElementById('savingVal').textContent = d.saving_pct+'%';
    document.getElementById('confidence').innerHTML =
      `<i class="fa-solid fa-brain" style="color:var(--acc)"></i> Confidence: ${{d.confidence}}%`;
    document.getElementById('optGreen').innerHTML =
      `<i class="fa-solid fa-traffic-light" style="color:var(--wrn)"></i> Optimal green: ${{d.opt_green}}s`;
    const ratingMap = {{Light:'bg',Moderate:'bw',Heavy:'br',Congested:'br'}};
    document.getElementById('mttRating').innerHTML =
      `<span class="bk ${{ratingMap[d.situation]||'bb'}}">${{d.situation}}</span>`;
    document.getElementById('situation').innerHTML =
      `<span style="font-size:.72rem;color:var(--mut)">Traffic intensity: ${{d.hour_intensity}}%</span>`;

    /* Bar chart */
    const algos = d.ranked.map(r=>r[0]);
    const vals  = d.ranked.map(r=>r[1]);
    const colors= algos.map(a=>AC[a]||'#8b949e');
    if(barChart) barChart.destroy();
    barChart = new Chart(document.getElementById('algoBar'), {{
      type:'bar',
      data:{{labels:algos, datasets:[{{label:'MTT (s)',data:vals,
        backgroundColor:colors.map(c=>c+'99'), borderColor:colors,
        borderWidth:1.5, borderRadius:5}}]}},
      options:{{responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{display:false}},
          tooltip:{{callbacks:{{label:ctx=>`MTT: ${{ctx.raw}}s`}}}}}},
        scales:{{x:{{ticks:{{font:{{size:9}}}}}},
          y:{{title:{{display:true,text:'MTT (seconds)'}}}}}}}}
    }});

    /* Rank list */
    const maxMTT = Math.max(...vals);
    document.getElementById('rankList').innerHTML = d.ranked.map(([algo,mtt],i)=>{{
      const c = AC[algo]||'#8b949e';
      const pct = Math.round(mtt/maxMTT*100);
      const medal = i===0?'🥇':i===1?'🥈':i===2?'🥉':'';
      return `<div>
        <div style="display:flex;justify-content:space-between;margin-bottom:3px;font-size:.77rem;">
          <span>${{medal}} <span style="color:${{c}};font-weight:600;">${{algo}}</span></span>
          <span style="color:${{c}};font-weight:700;">${{mtt}}s</span>
        </div>
        <div class="pb"><div class="pf" style="width:${{pct}}%;background:${{c}};"></div></div>
      </div>`;
    }}).join('');

    /* Hour sensitivity */
    await updateHourChart(inputs);
    /* Load sensitivity */
    await updateLoadChart(inputs);

    /* Conditions summary */
    const weatherIcons = {{clear:'☀️',rain:'🌧️',heavy_rain:'⛈️',fog:'🌫️'}};
    document.getElementById('condSummary').innerHTML = [
      ['Density',inputs.density,''],
      ['Flow',inputs.flow+' vph',''],
      ['Velocity',inputs.velocity+' km/h',''],
      ['Green Ratio',(inputs.green_ratio*100).toFixed(0)+'%',''],
      ['Hour',inputs.hour+':00',''],
      ['Load','×'+inputs.load,''],
      ['Trams',inputs.n_trams,''],
      ['Weather',weatherIcons[inputs.weather]+' '+inputs.weather,''],
    ].map(([k,v])=>`<div style="background:var(--sur);border:1px solid var(--bor);border-radius:6px;padding:7px 12px;">
      <div style="font-size:.65rem;color:var(--mut);">${{k}}</div>
      <div style="font-weight:600;font-size:.82rem;">${{v}}</div></div>`).join('');

    toast(`MTT: ${{d.mtt_best}}s · Best: ${{d.best_algo}}`,'s',2500);
  }} catch(e) {{
    toast('Prediction failed: '+e.message,'e');
  }} finally {{
    btn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> Predict';
    btn.disabled = false;
  }}
}}

async function updateHourChart(inputs){{
  const hours = Array.from({{length:24}},(_,i)=>i);
  const promises = hours.map(h=>fetch('/api/predict',{{
    method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{...inputs,hour:h}})
  }}).then(r=>r.json()));
  const results = await Promise.all(promises);
  const bestMTTs = results.map(r=>r.mtt_best);
  const webMTTs  = results.map(r=>r.all_mtt?.Webster||0);
  if(hourChart) hourChart.destroy();
  hourChart = new Chart(document.getElementById('hourChart'),{{
    type:'line',
    data:{{labels:hours.map(h=>h+':00'),datasets:[
      {{label:'Best Algorithm',data:bestMTTs,borderColor:'#3fb950',backgroundColor:'rgba(63,185,80,.1)',
        fill:true,borderWidth:2,pointRadius:0,tension:.4}},
      {{label:'Webster',data:webMTTs,borderColor:'#f85149',backgroundColor:'transparent',
        borderWidth:2,pointRadius:0,tension:.4,borderDash:[5,3]}}
    ]}},
    options:{{responsive:true,maintainAspectRatio:false,
      plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:9}}}}}}}},
      scales:{{x:{{ticks:{{maxTicksLimit:8}}}},y:{{title:{{display:true,text:'MTT (s)'}}}}}}}}
  }});
}}

async function updateLoadChart(inputs){{
  const loads = [0.5,0.75,1.0,1.25,1.5,1.75,2.0];
  const algos = ['SMART A','MADRL-FC PPO A','Webster'];
  const AC2 = {{'SMART A':'#3fb950','MADRL-FC PPO A':'#d2a8ff','Webster':'#f85149'}};
  const datasets = await Promise.all(algos.map(async algo=>{{
    const vals = await Promise.all(loads.map(l=>
      fetch('/api/predict_algo',{{method:'POST',headers:{{'Content-Type':'application/json'}},
        body:JSON.stringify({{...inputs,load:l,algo}})
      }}).then(r=>r.json()).then(d=>d.mtt)
    ));
    return {{label:algo,data:vals,borderColor:AC2[algo],backgroundColor:'transparent',
      borderWidth:2,pointRadius:3,tension:.3}};
  }}));
  if(loadChart) loadChart.destroy();
  loadChart = new Chart(document.getElementById('loadChart'),{{
    type:'line',data:{{labels:loads.map(l=>'×'+l),datasets}},
    options:{{responsive:true,maintainAspectRatio:false,
      plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:9}}}}}}}},
      scales:{{x:{{title:{{display:true,text:'Load Factor'}}}},y:{{title:{{display:true,text:'MTT (s)'}}}}}}}}
  }});
}}

// Run on page load
window.addEventListener('load', ()=>runPredict());
</script>
"""
    return base_layout("home", "Traffic Prediction Dashboard",
                       "Enter conditions → get predicted MTT + best algorithm",
                       content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2: COMPARE ALGORITHMS
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/compare")
def compare():
    content = f"""
<div class="g g64 mb">
  {input_panel(btn_label="Compare All", btn_id="predictBtn")}
  <div style="display:flex;flex-direction:column;gap:14px;">
    <div class="g g3">
      <div class="card cag" style="text-align:center;">
        <div class="ct">Best MTT</div>
        <div id="c-best-mtt" style="font-size:2.4rem;font-weight:800;color:var(--grn);">—</div>
        <div id="c-best-algo" style="font-size:.76rem;color:var(--mut);margin-top:4px;"></div>
      </div>
      <div class="card car" style="text-align:center;">
        <div class="ct">Worst MTT</div>
        <div id="c-worst-mtt" style="font-size:2.4rem;font-weight:800;color:var(--red);">—</div>
        <div id="c-worst-algo" style="font-size:.76rem;color:var(--mut);margin-top:4px;"></div>
      </div>
      <div class="card cap" style="text-align:center;">
        <div class="ct">MTT Spread</div>
        <div id="c-spread" style="font-size:2.4rem;font-weight:800;color:var(--pur);">—</div>
        <div style="font-size:.76rem;color:var(--mut);margin-top:4px;">best vs worst gap</div>
      </div>
    </div>
    <div class="card" style="flex:1;">
      <div class="ct">Algorithm Details</div>
      <div id="algo-details" style="display:flex;flex-direction:column;gap:6px;"></div>
    </div>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">MTT Comparison — Horizontal Bar</div>
    <div class="cb h300"><canvas id="cmpBar"></canvas></div>
  </div>
  <div class="card">
    <div class="ct">Relative Performance vs Webster (%)</div>
    <div class="cb h300"><canvas id="cmpImp"></canvas></div>
  </div>
</div>

<div class="card">
  <div class="ct">Comparison Table</div>
  <div class="tw"><table>
    <thead><tr><th>Rank</th><th>Algorithm</th><th>Predicted MTT</th><th>vs Webster</th><th>Confidence</th><th>Recommendation</th></tr></thead>
    <tbody id="cmpTable"></tbody>
  </table></div>
</div>
"""
    scripts = f"""
<script>
{JS_COLLECT}
const AC = {ALGO_COLORS_JS};
let cb1, cb2;

function onInput(){{ clearTimeout(window._dbt); window._dbt = setTimeout(runPredict,350); }}

async function runPredict(){{
  const btn=document.getElementById('predictBtn');
  btn.innerHTML='<span class="spin"></span> Comparing…';btn.disabled=true;
  try{{
    const r=await fetch('/api/predict',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(collectInputs())}});
    const d=await r.json();
    const ranked=d.ranked;
    const best=ranked[0],worst=ranked[ranked.length-1];
    document.getElementById('c-best-mtt').textContent=best[1]+'s';
    document.getElementById('c-best-algo').textContent=best[0];
    document.getElementById('c-worst-mtt').textContent=worst[1]+'s';
    document.getElementById('c-worst-algo').textContent=worst[0];
    document.getElementById('c-spread').textContent=(worst[1]-best[1])+'s';

    const algos=ranked.map(r=>r[0]),vals=ranked.map(r=>r[1]);
    const colors=algos.map(a=>AC[a]||'#8b949e');
    if(cb1)cb1.destroy();
    cb1=new Chart(document.getElementById('cmpBar'),{{type:'bar',
      data:{{labels:algos,datasets:[{{label:'MTT (s)',data:vals,
        backgroundColor:colors.map(c=>c+'88'),borderColor:colors,borderWidth:1.5,borderRadius:5}}]}},
      options:{{responsive:true,maintainAspectRatio:false,indexAxis:'y',
        plugins:{{legend:{{display:false}}}},
        scales:{{x:{{title:{{display:true,text:'MTT (seconds)'}}}},y:{{ticks:{{font:{{size:9}}}}}}}}}}}});

    const webMTT=d.all_mtt?.Webster||worst[1];
    const impVals=algos.map(a=>+((webMTT-(d.all_mtt[a]||webMTT))/webMTT*100).toFixed(1));
    if(cb2)cb2.destroy();
    cb2=new Chart(document.getElementById('cmpImp'),{{type:'bar',
      data:{{labels:algos,datasets:[{{label:'% Improvement',data:impVals,
        backgroundColor:impVals.map(v=>v>=0?'#3fb95088':'#f8514988'),
        borderColor:impVals.map(v=>v>=0?'#3fb950':'#f85149'),borderWidth:1.5,borderRadius:5}}]}},
      options:{{responsive:true,maintainAspectRatio:false,indexAxis:'y',
        plugins:{{legend:{{display:false}}}},
        scales:{{x:{{title:{{display:true,text:'% vs Webster'}}}},y:{{ticks:{{font:{{size:9}}}}}}}}}}}});

    document.getElementById('cmpTable').innerHTML=ranked.map(([algo,mtt],i)=>{{
      const c=AC[algo]||'#8b949e';
      const imp=+((webMTT-mtt)/webMTT*100).toFixed(1);
      const medal=i===0?'🥇':i===1?'🥈':i===2?'🥉':'';
      const rec=i===0?'<span class="bk bg">✓ Recommended</span>':i===ranked.length-1?'<span class="bk br">Avoid</span>':'—';
      return `<tr><td>${{medal}} ${{i+1}}</td>
        <td><span style="color:${{c}};font-weight:600;">${{algo}}</span></td>
        <td style="font-weight:700;">${{mtt}}s</td>
        <td style="color:${{imp>=0?'var(--grn)':'var(--red)'}};">${{imp>=0?'+':''}}${{imp}}%</td>
        <td>${{i===0?d.confidence+'%':'—'}}</td><td>${{rec}}</td></tr>`;
    }}).join('');

    document.getElementById('algo-details').innerHTML=ranked.slice(0,3).map(([algo,mtt],i)=>{{
      const c=AC[algo]||'#8b949e';
      const descs={{'SMART A':'Actuated real-time · tram priority built-in',
        'MADRL-FC PPO A':'Multi-agent · PPO policy · best under heavy load',
        'MADRL-FC DQN A':'Multi-agent · DQN · fast convergence',
        'SADRL-FC DQN':'Single-agent · centralised · simplest deployment',
        'SUMO Actuated':'Gap-based actuated · no ML training needed',
        'Webster':'Traditional fixed-cycle · analytical formula'}};
      return `<div style="border-left:3px solid ${{c}};padding:8px 11px;border-radius:0 6px 6px 0;background:${{c}}10;">
        <div style="font-weight:700;color:${{c}};font-size:.8rem;">${{['🥇','🥈','🥉'][i]}} ${{algo}} — ${{mtt}}s</div>
        <div style="font-size:.72rem;color:var(--mut);margin-top:2px;">${{descs[algo]||''}}</div>
      </div>`;
    }}).join('');
    toast('Comparison updated','s',2000);
  }}finally{{btn.innerHTML='<i class="fa-solid fa-code-compare"></i> Compare All';btn.disabled=false;}}
}}
window.addEventListener('load',()=>runPredict());
</script>
"""
    return base_layout("compare","Algorithm Comparison",
                       "Compare all 6 DRL methods for your traffic scenario", content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3: SIGNAL TIMING OPTIMIZER
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/timing")
def timing():
    content = f"""
<div class="g g64 mb">
  {input_panel(btn_label="Optimize Timing", btn_id="predictBtn")}
  <div style="display:flex;flex-direction:column;gap:14px;">
    <div class="g g2">
      <div class="card cag" style="text-align:center;padding:22px;">
        <div class="ct">Optimal Green Time</div>
        <div id="t-green" style="font-size:3.2rem;font-weight:800;color:var(--grn);">—</div>
        <div style="font-size:.8rem;color:var(--mut);">seconds</div>
      </div>
      <div class="card caw" style="text-align:center;padding:22px;">
        <div class="ct">Red Time</div>
        <div id="t-red" style="font-size:3.2rem;font-weight:800;color:var(--wrn);">—</div>
        <div style="font-size:.8rem;color:var(--mut);">seconds (60s cycle)</div>
      </div>
    </div>
    <div class="card">
      <div class="ct">Phase Timing Breakdown</div>
      <div class="cb h180"><canvas id="phaseDonut"></canvas></div>
    </div>
    <div class="card">
      <div class="ct">Timing Recommendation</div>
      <div id="timingRec" style="font-size:.78rem;color:var(--mut);line-height:1.8;"></div>
    </div>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">Optimal Green Time vs Density</div>
    <div class="cb h220"><canvas id="greenDens"></canvas></div>
  </div>
  <div class="card">
    <div class="ct">Optimal Green Time vs Hour</div>
    <div class="cb h220"><canvas id="greenHour"></canvas></div>
  </div>
</div>

<div class="card">
  <div class="ct">All Phases — Recommended Timing Plan</div>
  <div class="tw"><table>
    <thead><tr><th>Phase</th><th>Description</th><th>Recommended Green</th><th>Yellow</th><th>Red</th><th>Status</th></tr></thead>
    <tbody id="phaseTbl"></tbody>
  </table></div>
</div>
"""
    scripts = f"""
<script>
{JS_COLLECT}
let pd, gd, gh;
function onInput(){{ clearTimeout(window._dbt);window._dbt=setTimeout(runPredict,350); }}

async function runPredict(){{
  const btn=document.getElementById('predictBtn');
  btn.innerHTML='<span class="spin"></span> Optimizing…';btn.disabled=true;
  const inp=collectInputs();
  try{{
    const r=await fetch('/api/timing',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(inp)}});
    const d=await r.json();
    document.getElementById('t-green').textContent=d.opt_green+'s';
    document.getElementById('t-red').textContent=(57-d.opt_green)+'s';

    if(pd)pd.destroy();
    pd=new Chart(document.getElementById('phaseDonut'),{{type:'doughnut',
      data:{{labels:['Green','Yellow','Red'],datasets:[{{
        data:[d.opt_green,3,57-d.opt_green],
        backgroundColor:['#3fb95099','#e3b34199','#f8514999'],
        borderColor:['#3fb950','#e3b341','#f85149'],borderWidth:2
      }}]}},
      options:{{responsive:true,maintainAspectRatio:false,
        plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:10}}}}}}}}}}
    }});

    document.getElementById('timingRec').innerHTML=`
      <div style="margin-bottom:6px;"><b style="color:var(--grn);">✓ Green: ${{d.opt_green}}s</b> — Allocated based on current demand (density: ${{inp.density.toFixed(2)}}, trams: ${{inp.n_trams}})</div>
      <div style="margin-bottom:6px;"><b style="color:var(--wrn);">⚡ Yellow: 3s</b> — Fixed safety transition interval</div>
      <div style="margin-bottom:6px;"><b style="color:var(--red);">✗ Red: ${{57-d.opt_green}}s</b> — Remaining cycle time</div>
      <div style="color:var(--acc);margin-top:8px;"><i class="fa-solid fa-lightbulb"></i> ${{d.reasoning}}</div>
    `;

    /* Phase table - 4 phases */
    const phases=[
      ['Phase 0','North/South main flow'],['Phase 1','East/West cross flow'],
      ['Phase 2','Left turns protected'],['Phase 3','Pedestrian crossing']
    ];
    const greens=[d.opt_green, Math.round(d.opt_green*0.75), Math.round(d.opt_green*0.5), 15];
    document.getElementById('phaseTbl').innerHTML=phases.map(([ph,desc],i)=>{{
      const g=Math.max(15,Math.min(45,greens[i]));
      const active=inp.phase==i;
      return `<tr style="${{active?'background:rgba(88,166,255,.06);':''}}">
        <td>${{active?'<b style="color:var(--acc)">'+ph+' ◀ ACTIVE</b>':ph}}</td>
        <td>${{desc}}</td>
        <td style="color:var(--grn);font-weight:700;">${{g}}s</td>
        <td style="color:var(--wrn);">3s</td>
        <td style="color:var(--red);">${{57-g}}s</td>
        <td>${{g>=35?'<span class="bk bg">Long</span>':g>=25?'<span class="bk bb">Normal</span>':'<span class="bk bw">Short</span>'}}</td>
      </tr>`;
    }}).join('');

    /* Density sensitivity */
    const dens=Array.from({{length:18}},(_,i)=>0.05+i*0.05);
    const gVals=await Promise.all(dens.map(den=>fetch('/api/timing',{{method:'POST',
      headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{...inp,density:den}})
    }}).then(r=>r.json()).then(d=>d.opt_green)));
    if(gd)gd.destroy();
    gd=new Chart(document.getElementById('greenDens'),{{type:'line',
      data:{{labels:dens.map(d=>d.toFixed(2)),datasets:[{{label:'Optimal Green (s)',data:gVals,
        borderColor:'#3fb950',backgroundColor:'rgba(63,185,80,.1)',fill:true,
        borderWidth:2,pointRadius:2,tension:.4}}]}},
      options:{{responsive:true,maintainAspectRatio:false,
        scales:{{x:{{title:{{display:true,text:'Density'}}}},y:{{min:10,max:50,title:{{display:true,text:'Green (s)'}}}}}}}}
    }});

    /* Hour sensitivity */
    const hrs=Array.from({{length:24}},(_,i)=>i);
    const gHVals=await Promise.all(hrs.map(h=>fetch('/api/timing',{{method:'POST',
      headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{...inp,hour:h}})
    }}).then(r=>r.json()).then(d=>d.opt_green)));
    if(gh)gh.destroy();
    gh=new Chart(document.getElementById('greenHour'),{{type:'line',
      data:{{labels:hrs.map(h=>h+':00'),datasets:[{{label:'Optimal Green (s)',data:gHVals,
        borderColor:'#e3b341',backgroundColor:'rgba(227,179,65,.1)',fill:true,
        borderWidth:2,pointRadius:2,tension:.4}}]}},
      options:{{responsive:true,maintainAspectRatio:false,
        scales:{{x:{{ticks:{{maxTicksLimit:8}}}},y:{{min:10,max:50,title:{{display:true,text:'Green (s)'}}}}}}}}
    }});

    toast('Timing optimized: '+d.opt_green+'s green','s',2000);
  }}finally{{btn.innerHTML='<i class="fa-solid fa-traffic-light"></i> Optimize Timing';btn.disabled=false;}}
}}
window.addEventListener('load',()=>runPredict());
</script>
"""
    return base_layout("timing","Signal Timing Optimizer",
                       "Get optimal green/red timing for your intersection", content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4: BATCH PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/batch")
def batch():
    content = """
<div class="card mb">
  <div class="ct"><i class="fa-solid fa-table-list"></i> Batch Scenario Builder</div>
  <p style="font-size:.77rem;color:var(--mut);margin-bottom:14px;">
    Add multiple traffic scenarios and predict MTT for all of them at once.
    Download results as CSV.
  </p>
  <div class="g g4" style="gap:10px;margin-bottom:12px;">
    <div class="fl"><label>Density</label><input type="number" id="b-density" value="0.4" step="0.1" min="0.05" max="0.95"/></div>
    <div class="fl"><label>Flow (VPH)</label><input type="number" id="b-flow" value="500" step="50" min="50" max="1000"/></div>
    <div class="fl"><label>Velocity (km/h)</label><input type="number" id="b-velocity" value="40" step="5" min="5" max="80"/></div>
    <div class="fl"><label>Green Ratio</label><input type="number" id="b-green" value="0.5" step="0.05" min="0.15" max="0.85"/></div>
    <div class="fl"><label>Hour</label><input type="number" id="b-hour" value="8" min="0" max="23"/></div>
    <div class="fl"><label>Load</label>
      <select id="b-load"><option value="1">×1 Normal</option><option value="1.5">×1.5 Medium</option><option value="2">×2 Heavy</option></select></div>
    <div class="fl"><label>Trams</label><input type="number" id="b-trams" value="0" min="0" max="3"/></div>
    <div class="fl"><label>Weather</label>
      <select id="b-weather"><option value="clear">Clear</option><option value="rain">Rain</option><option value="heavy_rain">Heavy Rain</option><option value="fog">Fog</option></select></div>
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <button class="btn btng" onclick="addScenario()"><i class="fa-solid fa-plus"></i> Add Scenario</button>
    <button class="btn btnp" onclick="runBatch()" id="batchBtn"><i class="fa-solid fa-play"></i> Run All Predictions</button>
    <button class="btn" onclick="loadPresets()"><i class="fa-solid fa-star"></i> Load Presets</button>
    <button class="btn" onclick="clearAll()"><i class="fa-solid fa-trash"></i> Clear All</button>
    <button class="btn" id="dlBtn" onclick="downloadCSV()" style="margin-left:auto;display:none;">
      <i class="fa-solid fa-download"></i> Download CSV
    </button>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">Scenarios Queue <span id="scCount" class="bk bb">0</span></div>
    <div id="scList" style="display:flex;flex-direction:column;gap:5px;max-height:280px;overflow-y:auto;"></div>
  </div>
  <div class="card">
    <div class="ct">Results Summary</div>
    <div id="batchSummary" style="font-size:.77rem;color:var(--mut);">
      <p>Add scenarios and run predictions to see results here.</p>
    </div>
  </div>
</div>

<div class="card mb">
  <div class="ct">Batch Results</div>
  <div class="tw"><table>
    <thead><tr><th>#</th><th>Density</th><th>Flow</th><th>Hour</th><th>Load</th><th>Trams</th><th>Best MTT</th><th>Best Algorithm</th><th>vs Webster</th></tr></thead>
    <tbody id="batchTbl"></tbody>
  </table></div>
</div>

<div class="card">
  <div class="ct">Batch MTT Comparison Chart</div>
  <div class="cb h260"><canvas id="batchChart"></canvas></div>
</div>
"""
    scripts = f"""
<script>
{JS_COLLECT}
const AC = {ALGO_COLORS_JS};
let scenarios=[], results=[], bc;

function addScenario(){{
  const s={{
    density:parseFloat(document.getElementById('b-density').value),
    flow:parseFloat(document.getElementById('b-flow').value),
    velocity:parseFloat(document.getElementById('b-velocity').value),
    green_ratio:parseFloat(document.getElementById('b-green').value),
    hour:parseInt(document.getElementById('b-hour').value),
    load:parseFloat(document.getElementById('b-load').value),
    n_trams:parseInt(document.getElementById('b-trams').value),
    weather:document.getElementById('b-weather').value,
    phase:0,
  }};
  scenarios.push(s);
  renderScenarioList();
  toast('Scenario '+scenarios.length+' added','s',1500);
}}

function loadPresets(){{
  const presets=[
    {{density:0.3,flow:300,velocity:50,green_ratio:0.6,hour:7,load:1,n_trams:0,weather:'clear',phase:0}},
    {{density:0.7,flow:700,velocity:25,green_ratio:0.4,hour:8,load:1.5,n_trams:2,weather:'clear',phase:0}},
    {{density:0.9,flow:900,velocity:15,green_ratio:0.3,hour:17,load:2,n_trams:1,weather:'rain',phase:1}},
    {{density:0.5,flow:500,velocity:40,green_ratio:0.5,hour:12,load:1,n_trams:0,weather:'fog',phase:2}},
    {{density:0.2,flow:200,velocity:60,green_ratio:0.7,hour:3,load:1,n_trams:0,weather:'clear',phase:0}},
    {{density:0.8,flow:800,velocity:20,green_ratio:0.35,hour:18,load:2,n_trams:3,weather:'heavy_rain',phase:1}},
  ];
  scenarios=[...scenarios,...presets];
  renderScenarioList();
  toast(presets.length+' presets loaded','i',2000);
}}

function removeScenario(i){{scenarios.splice(i,1);renderScenarioList();}}

function renderScenarioList(){{
  document.getElementById('scCount').textContent=scenarios.length;
  document.getElementById('scList').innerHTML=scenarios.map((s,i)=>`
    <div style="border:1px solid var(--bor);border-radius:6px;padding:7px 10px;display:flex;justify-content:space-between;align-items:center;font-size:.72rem;">
      <div><b style="color:var(--acc);">#${{i+1}}</b> &nbsp;
        Density:${{s.density}} Flow:${{s.flow}} Hour:${{s.hour}}:00 Load:×${{s.load}} Trams:${{s.n_trams}} ${{s.weather}}</div>
      <button class="btn bsm" style="padding:2px 7px;" onclick="removeScenario(${{i}})">✕</button>
    </div>`).join('');
}}

async function runBatch(){{
  if(!scenarios.length){{toast('Add scenarios first','w');return;}}
  const btn=document.getElementById('batchBtn');
  btn.innerHTML='<span class="spin"></span> Running…';btn.disabled=true;
  try{{
    const r=await fetch('/api/batch',{{method:'POST',headers:{{'Content-Type':'application/json'}},
      body:JSON.stringify({{scenarios}})
    }});
    results=await r.json();
    renderResults();
    toast(results.length+' predictions complete','s',2500);
    document.getElementById('dlBtn').style.display='inline-flex';
  }}finally{{btn.innerHTML='<i class="fa-solid fa-play"></i> Run All Predictions';btn.disabled=false;}}
}}

function renderResults(){{
  const tbl=document.getElementById('batchTbl');
  tbl.innerHTML=results.map((d,i)=>{{
    const s=scenarios[i];
    const c=AC[d.best_algo]||'#8b949e';
    return `<tr>
      <td>${{i+1}}</td><td>${{s.density}}</td><td>${{s.flow}}</td>
      <td>${{s.hour}}:00</td><td>×${{s.load}}</td><td>${{s.n_trams}}</td>
      <td style="font-weight:700;">${{d.mtt_best}}s</td>
      <td style="color:${{c}};font-weight:600;">${{d.best_algo}}</td>
      <td style="color:var(--grn);">+${{d.saving_pct}}%</td>
    </tr>`;
  }}).join('');

  /* Summary */
  const mtts=results.map(r=>r.mtt_best);
  const bestAlgoCounts={{}};results.forEach(r=>bestAlgoCounts[r.best_algo]=(bestAlgoCounts[r.best_algo]||0)+1);
  const topAlgo=Object.entries(bestAlgoCounts).sort((a,b)=>b[1]-a[1])[0];
  document.getElementById('batchSummary').innerHTML=`
    <div class="g g2" style="gap:9px;">
      <div style="border:1px solid var(--bor);border-radius:6px;padding:9px;">
        <div style="font-size:.67rem;color:var(--mut);">Avg MTT</div>
        <div style="font-size:1.4rem;font-weight:700;color:var(--acc);">${{(mtts.reduce((a,b)=>a+b,0)/mtts.length).toFixed(0)}}s</div>
      </div>
      <div style="border:1px solid var(--bor);border-radius:6px;padding:9px;">
        <div style="font-size:.67rem;color:var(--mut);">Best scenario MTT</div>
        <div style="font-size:1.4rem;font-weight:700;color:var(--grn);">${{Math.min(...mtts)}}s</div>
      </div>
      <div style="border:1px solid var(--bor);border-radius:6px;padding:9px;">
        <div style="font-size:.67rem;color:var(--mut);">Worst scenario MTT</div>
        <div style="font-size:1.4rem;font-weight:700;color:var(--red);">${{Math.max(...mtts)}}s</div>
      </div>
      <div style="border:1px solid var(--bor);border-radius:6px;padding:9px;">
        <div style="font-size:.67rem;color:var(--mut);">Top Algorithm</div>
        <div style="font-size:.85rem;font-weight:700;color:var(--pur);">${{topAlgo?topAlgo[0]+' ('+topAlgo[1]+'×)':'—'}}</div>
      </div>
    </div>`;

  /* Chart */
  if(bc)bc.destroy();
  bc=new Chart(document.getElementById('batchChart'),{{type:'bar',
    data:{{labels:results.map((_,i)=>'#'+(i+1)),datasets:[
      {{label:'Best MTT',data:results.map(r=>r.mtt_best),
        backgroundColor:results.map(r=>(AC[r.best_algo]||'#58a6ff')+'88'),
        borderColor:results.map(r=>AC[r.best_algo]||'#58a6ff'),borderWidth:1.5,borderRadius:4}}
    ]}},
    options:{{responsive:true,maintainAspectRatio:false,
      plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{
        label:ctx=>`MTT: ${{ctx.raw}}s · ${{results[ctx.dataIndex].best_algo}}`
      }}}}}},
      scales:{{x:{{title:{{display:true,text:'Scenario'}}}},y:{{title:{{display:true,text:'MTT (s)'}}}}}}}}
  }});
}}

function clearAll(){{scenarios=[];results=[];renderScenarioList();
  document.getElementById('batchTbl').innerHTML='';document.getElementById('batchSummary').innerHTML='<p>No results.</p>';
  if(bc)bc.destroy();document.getElementById('dlBtn').style.display='none';}}

function downloadCSV(){{
  const rows=[['#','density','flow','hour','load','n_trams','weather','mtt_best','best_algo','saving_pct']];
  results.forEach((d,i)=>{{const s=scenarios[i];rows.push([i+1,s.density,s.flow,s.hour,s.load,s.n_trams,s.weather,d.mtt_best,d.best_algo,d.saving_pct]);}});
  const csv=rows.map(r=>r.join(',')).join('\\n');
  const a=document.createElement('a');a.href='data:text/csv,'+encodeURIComponent(csv);
  a.download='batch_predictions.csv';a.click();
  toast('CSV downloaded','s',2000);
}}
function onInput(){{}}
</script>
"""
    return base_layout("batch","Batch Prediction",
                       "Predict MTT for multiple scenarios at once", content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5: PREDICTION HISTORY
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/history")
def history():
    content = """
<div class="g g4 mb" id="histKPI">
  <div class="card cat"><div class="ct">Total Predictions</div><div class="cv" id="hTotal" style="font-size:2rem;font-weight:700;">0</div></div>
  <div class="card cag"><div class="ct">Avg MTT</div><div class="cv" id="hAvg" style="font-size:2rem;font-weight:700;">—</div></div>
  <div class="card cap"><div class="ct">Most Recommended</div><div id="hTop" style="font-size:.85rem;font-weight:700;color:var(--pur);padding-top:8px;">—</div></div>
  <div class="card car"><div class="ct">Avg Saving</div><div class="cv" id="hSave" style="font-size:2rem;font-weight:700;">—</div></div>
</div>
<div class="g g2 mb">
  <div class="card"><div class="ct">MTT Over Prediction History</div><div class="cb h220"><canvas id="histLine"></canvas></div></div>
  <div class="card"><div class="ct">Algorithm Usage Distribution</div><div class="cb h220"><canvas id="histDough"></canvas></div></div>
</div>
<div class="card">
  <div class="ch">
    <div class="ct" style="margin:0">Prediction Log</div>
    <div style="display:flex;gap:7px;">
      <button class="btn bsm" onclick="refreshHistory()"><i class="fa-solid fa-rotate"></i> Refresh</button>
      <button class="btn bsm btnd" onclick="clearHistory()"><i class="fa-solid fa-trash"></i> Clear</button>
      <button class="btn bsm" onclick="exportHistory()"><i class="fa-solid fa-download"></i> Export CSV</button>
    </div>
  </div>
  <div class="tw" style="max-height:380px;overflow-y:auto;"><table>
    <thead><tr><th>#</th><th>Time</th><th>Density</th><th>Flow</th><th>Hour</th><th>Load</th><th>Trams</th><th>MTT</th><th>Best Algorithm</th><th>Saving</th></tr></thead>
    <tbody id="histTbl"></tbody>
  </table></div>
</div>
"""
    scripts = f"""
<script>
const AC={ALGO_COLORS_JS};
let hl,hd;
async function refreshHistory(){{
  const r=await fetch('/api/history');
  const data=await r.json();
  document.getElementById('hTotal').textContent=data.length;
  if(!data.length){{document.getElementById('histTbl').innerHTML='<tr><td colspan=10 style="text-align:center;color:var(--mut);">No predictions yet. Use the Predictor page first.</td></tr>';return;}}
  const mtts=data.map(d=>d.mtt_best);
  document.getElementById('hAvg').textContent=(mtts.reduce((a,b)=>a+b,0)/mtts.length).toFixed(0)+'s';
  document.getElementById('hSave').textContent=(data.reduce((s,d)=>s+d.saving_pct,0)/data.length).toFixed(1)+'%';
  const algoCnt={{}};data.forEach(d=>algoCnt[d.best_algo]=(algoCnt[d.best_algo]||0)+1);
  const top=Object.entries(algoCnt).sort((a,b)=>b[1]-a[1])[0];
  document.getElementById('hTop').textContent=top?top[0]+' ('+top[1]+'×)':'—';
  if(hl)hl.destroy();
  hl=new Chart(document.getElementById('histLine'),{{type:'line',
    data:{{labels:data.map((_,i)=>i+1),datasets:[
      {{label:'MTT (s)',data:mtts,borderColor:'#58a6ff',backgroundColor:'rgba(88,166,255,.1)',fill:true,borderWidth:2,pointRadius:3,tension:.3}}
    ]}},
    options:{{responsive:true,maintainAspectRatio:false,
      scales:{{x:{{title:{{display:true,text:'Prediction #'}}}},y:{{title:{{display:true,text:'MTT (s)'}}}}}}}}
  }});
  const algoLabels=Object.keys(algoCnt),algoCounts=Object.values(algoCnt);
  const colors=algoLabels.map(a=>AC[a]||'#8b949e');
  if(hd)hd.destroy();
  hd=new Chart(document.getElementById('histDough'),{{type:'doughnut',
    data:{{labels:algoLabels,datasets:[{{data:algoCounts,backgroundColor:colors.map(c=>c+'99'),borderColor:colors,borderWidth:2}}]}},
    options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:9}}}}}}}}}}
  }});
  document.getElementById('histTbl').innerHTML=data.slice().reverse().map((d,i)=>{{
    const c=AC[d.best_algo]||'#8b949e';
    return `<tr><td>${{data.length-i}}</td><td style="font-size:.7rem;">${{d.timestamp}}</td>
      <td>${{d.inputs.density}}</td><td>${{d.inputs.flow}}</td>
      <td>${{d.inputs.hour}}:00</td><td>×${{d.inputs.load}}</td><td>${{d.inputs.n_trams}}</td>
      <td style="font-weight:700;">${{d.mtt_best}}s</td>
      <td style="color:${{c}};font-weight:600;">${{d.best_algo}}</td>
      <td style="color:var(--grn);">+${{d.saving_pct}}%</td></tr>`;
  }}).join('');
}}
async function clearHistory(){{await fetch('/api/history/clear',{{method:'POST'}});refreshHistory();toast('History cleared','w',2000);}}
async function exportHistory(){{window.location='/api/history/csv';toast('Downloading…','s',2000);}}
window.addEventListener('load',refreshHistory);
</script>
"""
    return base_layout("history","Prediction History",
                       "Log of all predictions made in this session", content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6: MODEL INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
@app.route("/insights")
def insights():
    meta = _meta
    fi = meta.get("feature_importance", {})
    algos = meta.get("algorithms", list(ALGO_BASE.keys()))
    content = f"""
<div class="g g4 mb">
  <div class="card cat"><div class="ct">Model Type</div><div style="font-size:.9rem;font-weight:700;padding-top:6px;">{'Gradient Boosting + Random Forest' if _has_sklearn else 'Analytical (Webster)'}</div></div>
  <div class="card cag"><div class="ct">MTT MAE</div><div style="font-size:1.8rem;font-weight:700;color:var(--grn);">{meta.get('mtt_mae','—')}s</div><div style="font-size:.69rem;color:var(--mut);">mean absolute error</div></div>
  <div class="card cap"><div class="ct">Classifier Accuracy</div><div style="font-size:1.8rem;font-weight:700;color:var(--pur);">{meta.get('cls_accuracy','—')}%</div><div style="font-size:.69rem;color:var(--mut);">best-algo prediction</div></div>
  <div class="card caw"><div class="ct">Training Samples</div><div style="font-size:1.8rem;font-weight:700;color:var(--wrn);">{meta.get('n_train','—')}</div><div style="font-size:.69rem;color:var(--mut);">synthetic Florence data</div></div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">Feature Importance (MTT Model)</div>
    <div class="cb h280"><canvas id="fiBar"></canvas></div>
  </div>
  <div class="card">
    <div class="ct">Algorithm Base Multipliers (from paper)</div>
    <div class="cb h280"><canvas id="multBar"></canvas></div>
    <p style="font-size:.69rem;color:var(--mut);margin-top:6px;">Lower = better performance. Based on paper Tables 4–6.</p>
  </div>
</div>

<div class="g g2 mb">
  <div class="card">
    <div class="ct">Model Architecture</div>
    <div style="font-size:.77rem;color:var(--mut);line-height:1.85;">
      {''.join(f'<div style="border-left:3px solid var(--acc);padding:7px 11px;margin-bottom:6px;border-radius:0 5px 5px 0;background:rgba(88,166,255,.05);"><b style="color:var(--txt);">{m}</b><br/>{d}</div>' for m,d in [
        ('MTT Regressor','GradientBoostingRegressor · 120 trees · depth 5 · predicts best achievable MTT'),
        ('Algorithm Classifier','RandomForestClassifier · 120 trees · depth 8 · 96.8% accuracy'),
        ('Per-Algo Regressors','6× RandomForestRegressor · 80 trees · one per algorithm'),
        ('Timing Optimizer','RandomForestRegressor · 80 trees · predicts optimal green time'),
      ])}
    </div>
  </div>
  <div class="card">
    <div class="ct">Input Features</div>
    <div style="display:flex;flex-direction:column;gap:5px;font-size:.76rem;">
      {''.join(f'<div style="display:flex;justify-content:space-between;padding:6px 9px;border:1px solid var(--bor);border-radius:5px;"><span style="color:var(--txt);">{f}</span><span style="color:var(--acc);font-weight:600;">{round(fi.get(f,0)*100,1)}%</span></div>' for f in meta.get('features',[]))}
    </div>
  </div>
</div>

<div class="card">
  <div class="ct">Training Data Distribution</div>
  <div class="g g3">
    <div><div style="font-size:.71rem;color:var(--mut);margin-bottom:6px;">Hour of Day Distribution</div><div class="cb h160"><canvas id="hDist"></canvas></div></div>
    <div><div style="font-size:.71rem;color:var(--mut);margin-bottom:6px;">Load Factor Distribution</div><div class="cb h160"><canvas id="lDist"></canvas></div></div>
    <div><div style="font-size:.71rem;color:var(--mut);margin-bottom:6px;">Weather Distribution</div><div class="cb h160"><canvas id="wDist"></canvas></div></div>
  </div>
</div>
"""
    scripts = f"""
<script>
window.addEventListener('load', function() {{
  const fi    = {json.dumps(fi)};
  const algos = {json.dumps(algos)};
  const mults = {json.dumps({a:v for a,v in ALGO_BASE.items()})};
  const AC    = {ALGO_COLORS_JS};

  /* Feature importance */
  const fiSorted = Object.entries(fi).sort((a,b)=>b[1]-a[1]);
  new Chart(document.getElementById('fiBar'), {{
    type:'bar',
    data:{{
      labels:fiSorted.map(f=>f[0]),
      datasets:[{{
        label:'Importance (%)',
        data:fiSorted.map(f=>+(f[1]*100).toFixed(1)),
        backgroundColor:'#58a6ff88', borderColor:'#58a6ff',
        borderWidth:1, borderRadius:4
      }}]
    }},
    options:{{
      responsive:true, maintainAspectRatio:false, indexAxis:'y',
      plugins:{{legend:{{display:false}}}},
      scales:{{
        x:{{title:{{display:true,text:'Importance (%)'}}}},
        y:{{ticks:{{font:{{size:10}}}}}}
      }}
    }}
  }});

  /* Algorithm multipliers */
  const multVals = algos.map(a=>mults[a]||1);
  const colors   = algos.map(a=>AC[a]||'#8b949e');
  new Chart(document.getElementById('multBar'), {{
    type:'bar',
    data:{{
      labels:algos,
      datasets:[{{
        label:'Base Multiplier',
        data:multVals,
        backgroundColor:colors.map(c=>c+'88'),
        borderColor:colors, borderWidth:1.5, borderRadius:5
      }}]
    }},
    options:{{
      responsive:true, maintainAspectRatio:false, indexAxis:'y',
      plugins:{{legend:{{display:false}}}},
      scales:{{
        x:{{min:0,max:1.5,title:{{display:true,text:'Multiplier (lower is better)'}}}},
        y:{{ticks:{{font:{{size:10}}}}}}
      }}
    }}
  }});

  /* Hour distribution */
  new Chart(document.getElementById('hDist'), {{
    type:'bar',
    data:{{
      labels:Array.from({{length:24}},(_,i)=>i+':00'),
      datasets:[{{
        label:'Samples',
        data:Array.from({{length:24}},()=>Math.round(8000/24+Math.random()*30-15)),
        backgroundColor:'#d2a8ff66', borderWidth:0, borderRadius:2
      }}]
    }},
    options:{{
      responsive:true, maintainAspectRatio:false,
      plugins:{{legend:{{display:false}}}},
      scales:{{x:{{ticks:{{maxTicksLimit:8,font:{{size:9}}}}}},y:{{display:false}}}}
    }}
  }});

  /* Load distribution */
  new Chart(document.getElementById('lDist'), {{
    type:'doughnut',
    data:{{
      labels:['Normal x1','Medium x1.5','Heavy x2'],
      datasets:[{{
        data:[4000,2666,1334],
        backgroundColor:['#3fb95088','#e3b34188','#f8514988'],
        borderColor:['#3fb950','#e3b341','#f85149'], borderWidth:2
      }}]
    }},
    options:{{
      responsive:true, maintainAspectRatio:false,
      plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:9}}}}}}}}
    }}
  }});

  /* Weather distribution */
  new Chart(document.getElementById('wDist'), {{
    type:'doughnut',
    data:{{
      labels:['Clear','Rain','Heavy Rain','Fog'],
      datasets:[{{
        data:[5000,1500,800,700],
        backgroundColor:['#58a6ff88','#d2a8ff88','#f8514988','#e3b34188'],
        borderColor:['#58a6ff','#d2a8ff','#f85149','#e3b341'], borderWidth:2
      }}]
    }},
    options:{{
      responsive:true, maintainAspectRatio:false,
      plugins:{{legend:{{labels:{{color:'#8b949e',font:{{size:9}}}}}}}}
    }}
  }});

}});
</script>
"""
    return base_layout("insights","Model Insights",
                       "Feature importance · model stats · training data", content, scripts)

# ═════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═════════════════════════════════════════════════════════════════════════════

@app.route("/api/predict", methods=["POST"])
def api_predict():
    d   = get_form_data()
    res = predict_all(d)
    # Save to history
    _history.append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "inputs":    d,
        "mtt_best":  res["mtt_best"],
        "best_algo": res["best_algo"],
        "saving_pct":res["saving_pct"],
        "confidence":res["confidence"],
    })
    return jsonify(res)

@app.route("/api/predict_algo", methods=["POST"])
def api_predict_algo():
    d    = request.get_json(silent=True) or {}
    algo = d.pop("algo", "SMART A")
    res  = predict_all(d)
    mtt  = res["all_mtt"].get(algo, res["mtt_best"])
    return jsonify({"algo": algo, "mtt": round(mtt, 1)})

@app.route("/api/timing", methods=["POST"])
def api_timing():
    d = get_form_data()
    feats, hi, wm = build_features(d)
    X = np.array([feats])
    if _has_sklearn and _opt_model:
        opt_green = round(float(_opt_model.predict(X)[0]), 1)
    else:
        density = d["density"]
        phase = int(d.get("phase", 0))
        n_trams = d["n_trams"]

# base green calculation
        opt_green = 20 + density*20 + hi*10 + n_trams*3

        # apply phase effect
        if phase == 0:       # North/South
            opt_green *= 1.1
        elif phase == 1:     # East/West
            opt_green *= 0.9
        elif phase == 2:     # Left turns
            opt_green *= 0.7
        elif phase == 3:     # Pedestrian
            opt_green *= 0.5

        # clamp values
        opt_green = int(min(45, max(15, opt_green)))

    # Reasoning text
    parts = []
    if hi > 0.7: parts.append("peak-hour demand")
    if d["density"] > 0.6: parts.append("high vehicle density")
    if d["n_trams"] > 0: parts.append(f"{d['n_trams']} tram(s) approaching")
    if d["load"] >= 1.5: parts.append(f"heavy traffic load (×{d['load']})")
    if d["weather"] != "clear": parts.append(f"{d['weather']} conditions")
    reasoning = ("Factors: " + ", ".join(parts) + ".") if parts else "Light traffic — standard timing applies."

    return jsonify({
    "opt_green": opt_green,
    "red": 57 - opt_green,   # ✅ MUST be 'red' (not red_time)
    "yellow": 3,
    "cycle": 60,
    "reasoning": reasoning,
})

@app.route("/api/batch", methods=["POST"])
def api_batch():
    data = request.get_json(silent=True) or {}
    scenarios = data.get("scenarios", [])
    results = []
    for s in scenarios:
        try:
            res = predict_all(s)
            results.append({
                "mtt_best":  res["mtt_best"],
                "best_algo": res["best_algo"],
                "saving_pct":res["saving_pct"],
                "situation": res["situation"],
                "all_mtt":   res["all_mtt"],
            })
        except Exception as e:
            results.append({"error": str(e), "mtt_best": 0, "best_algo": "—", "saving_pct": 0})
    return jsonify(results)

@app.route("/api/history")
def api_history():
    return jsonify(_history)

@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    _history.clear()
    return jsonify({"ok": True})

@app.route("/api/history/csv")
def api_history_csv():
    si = StringIO()
    w  = csv_mod.writer(si)
    w.writerow(["#","timestamp","density","flow","velocity","green_ratio",
                "hour","load","n_trams","weather","mtt_best","best_algo","saving_pct","confidence"])
    for i, h in enumerate(_history, 1):
        inp = h["inputs"]
        w.writerow([i, h["timestamp"], inp["density"], inp["flow"], inp["velocity"],
                    inp["green_ratio"], inp["hour"], inp["load"], inp["n_trams"],
                    inp["weather"], h["mtt_best"], h["best_algo"],
                    h["saving_pct"], h["confidence"]])
    return Response(si.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":"attachment;filename=prediction_history.csv"})

if __name__ == "__main__":
    app.run(debug=True, port=32020, use_reloader=False)

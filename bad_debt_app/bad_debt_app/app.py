"""Bad-debt risk checker (FastAPI).  Start locally:  uvicorn app:app --reload"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

import bd_features  # noqa: F401  (the saved model refers to this module)

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "models")
CFG = json.load(open(os.path.join(M, "config.json")))
PIPE = joblib.load(os.path.join(M, "model_main.joblib"))
BOOT = joblib.load(os.path.join(M, "bootstrap_models.joblib"))
ID = CFG["id_col"]
CUST = pd.read_csv(os.path.join(M, "customers_demo.csv"), dtype={ID: str}).set_index(ID)
CUTOFF, LEVEL = CFG["cutoff"], CFG["ci_level"]

app = FastAPI(title="Bad-debt risk checker")


def clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v.item() if hasattr(v, "item") else v


def get_row(cid):
    cid = cid.strip()
    if cid not in CUST.index:
        raise HTTPException(404, f"Customer ID '{cid}' was not found.")
    return cid, CUST.loc[[cid]]


@app.get("/health")
def health():
    return {"status": "ok", "model": CFG["model_name"], "customers": len(CUST)}


@app.get("/api/customer/{cid}")
def customer(cid: str):
    cid, row = get_row(cid)
    r = row.iloc[0]
    return {"id": cid,
            "details": {c: clean(r[c]) for c in CFG["display_cols"]},
            "all_fields": {c: clean(r[c]) for c in CUST.columns}}


@app.get("/api/predict/{cid}")
def predict(cid: str):
    cid, row = get_row(cid)
    X = row[CFG["feature_cols"]]
    score = float(PIPE.predict_proba(X)[0, 1])                      # raw risk score = predicted chance of bad debt
    Xt = PIPE[:-1].transform(X)
    boot = np.array([float(m.predict_proba(Xt)[0, 1]) for m in BOOT] + [score])   # resampled copies plus the main model
    lo, hi = np.percentile(boot, [(1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100])
    lo, hi = min(lo, score), max(hi, score)                        # the interval always covers the score shown
    return {"id": cid, "score": score, "ci_low": float(lo), "ci_high": float(hi), "ci_level": LEVEL,
            "cutoff": CUTOFF, "verdict": "Bad debt" if score >= CUTOFF else "Good debt",
            "close_to_cutoff": bool(lo < CUTOFF < hi), "model": CFG["model_name"]}


@app.get("/api/samples")
def samples():
    return CFG["sample_ids"]


@app.get("/", response_class=HTMLResponse)
def home():
    return (PAGE.replace("__MODEL__", CFG["model_name"]).replace("__LEVEL__", str(int(LEVEL * 100)))
            .replace("__CUTOFF__", f"{CUTOFF * 100:.1f}%"))


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bad-Debt Risk Console</title>
<style>
:root{--navy:#0F2A43;--navy2:#16405F;--teal:#0E7C86;--bg:#F3F6F9;--card:#fff;--line:#E1E8EF;--ink:#13293D;--mut:#5C7186;--good:#15803D;--goodbg:#E8F5EC;--bad:#B91C1C;--badbg:#FCECEC;--warn:#B45309;--warnbg:#FEF3E2;--r:14px}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif;line-height:1.45}
header.top{background:linear-gradient(120deg,var(--navy),var(--navy2));color:#fff}
.bar{max-width:1040px;margin:0 auto;padding:16px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px}.logo{width:40px;height:40px;border-radius:10px;background:rgba(255,255,255,.12);display:flex;align-items:center;justify-content:center}
.brand b{font-size:19px;letter-spacing:.2px;display:block}.brand small{opacity:.75;font-size:13px}
.pills{display:flex;gap:8px;flex-wrap:wrap}.pill{font-size:12.5px;padding:5px 12px;border-radius:999px;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.2)}
main{max-width:1040px;margin:0 auto;padding:22px 20px 56px}
ol.stepper{list-style:none;display:flex;margin:0 0 20px;padding:0;gap:6px}
.stepper li{flex:1;display:flex;flex-direction:column;align-items:center;text-align:center;position:relative;font-size:12.5px;color:var(--mut);font-weight:600}
.stepper li::before{content:"";position:absolute;top:15px;left:-50%;width:100%;height:3px;background:var(--line);z-index:0}
.stepper li:first-child::before{display:none}
.stepper .dot{position:relative;z-index:1;width:32px;height:32px;border-radius:50%;background:#fff;border:2px solid var(--line);display:flex;align-items:center;justify-content:center;font-size:14px;margin-bottom:6px;transition:.3s}
.stepper li.active .dot{border-color:var(--teal);color:var(--teal);box-shadow:0 0 0 4px rgba(14,124,134,.15)}.stepper li.active{color:var(--ink)}
.stepper li.done .dot{background:var(--teal);border-color:var(--teal);color:#fff}.stepper li.done::before,.stepper li.active::before{background:var(--teal)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:22px;margin-bottom:16px;box-shadow:0 1px 2px rgba(15,42,67,.04),0 6px 18px rgba(15,42,67,.05)}
.panel h2{margin:0 0 4px;font-size:17px}.panel .hint{margin:0 0 14px;color:var(--mut);font-size:14px}
.row{display:flex;gap:10px;flex-wrap:wrap}
input{flex:1;min-width:200px;font-size:17px;padding:12px 14px;border:1.5px solid #C9D6E2;border-radius:10px;color:var(--ink);background:#fff;outline:none;transition:.2s}
input:focus{border-color:var(--teal);box-shadow:0 0 0 4px rgba(14,124,134,.14)}
button{font:inherit;font-weight:600;font-size:15.5px;padding:12px 22px;border:0;border-radius:10px;background:var(--teal);color:#fff;cursor:pointer;transition:.2s;display:inline-flex;align-items:center;gap:8px}
button:hover{background:#0B6870}button:disabled{opacity:.55;cursor:default}button.alt{background:var(--navy)}button.alt:hover{background:var(--navy2)}
.spin{width:15px;height:15px;border-radius:50%;border:2px solid rgba(255,255,255,.45);border-top-color:#fff;animation:sp .7s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
.chips{margin-top:14px;font-size:13.5px;color:var(--mut);display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.chip{padding:5px 12px;border-radius:999px;border:1px solid var(--line);background:#F7FAFC;cursor:pointer;color:var(--ink);font-variant-numeric:tabular-nums}.chip:hover{border-color:var(--teal);color:var(--teal)}
.chip i{font-style:normal;font-size:11px;margin-left:6px;padding:1px 6px;border-radius:6px}.chip i.h{background:var(--badbg);color:var(--bad)}.chip i.l{background:var(--goodbg);color:var(--good)}
.err{display:none;margin-top:14px;padding:10px 14px;border-radius:10px;background:var(--badbg);color:var(--bad);font-weight:600;font-size:14.5px}
.who{display:flex;align-items:center;gap:14px;margin-bottom:16px}.av{width:48px;height:48px;border-radius:50%;background:var(--navy);color:#fff;display:flex;align-items:center;justify-content:center;font-weight:700}
.who b{font-size:18px;display:block}.who span{color:var(--mut);font-size:13.5px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}
.tile{background:#F6F9FB;border:1px solid var(--line);border-radius:12px;padding:12px 14px}.tile small{color:var(--mut);font-size:12px;display:block;margin-bottom:2px}.tile b{font-size:20px;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:0 28px}.kv{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid #EDF2F6;font-size:14.5px}.kv span{color:var(--mut)}.kv b{text-align:right;font-weight:600}
details{margin-top:12px}summary{cursor:pointer;color:var(--teal);font-weight:600;font-size:14px}
.big{font-size:46px;font-weight:800;line-height:1.05;letter-spacing:-1px;font-variant-numeric:tabular-nums}.sub{color:var(--mut);font-size:14px;margin-top:4px}
.head2{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap}
.meter{position:relative;height:16px;border-radius:8px;overflow:visible;margin:34px 0 8px;display:flex}
.zone{height:100%}.zg{background:#BFE3CB;border-radius:8px 0 0 8px}.zb{background:#F3B9B9;border-radius:0 8px 8px 0;flex:1}
.mk{position:absolute;top:50%;width:24px;height:24px;margin:-12px 0 0 -12px;border-radius:50%;background:var(--navy);border:4px solid #fff;box-shadow:0 2px 8px rgba(0,0,0,.35);transition:left .9s cubic-bezier(.2,.8,.2,1)}
.mk em{position:absolute;bottom:30px;left:50%;transform:translateX(-50%);font-style:normal;font-size:12px;font-weight:700;color:var(--navy);white-space:nowrap}
.cut{position:absolute;top:-8px;bottom:-8px;width:2px;background:var(--ink)}.cut span{position:absolute;top:calc(100% + 4px);left:50%;transform:translateX(-50%);font-size:11.5px;color:var(--mut);white-space:nowrap}
.scale{display:flex;justify-content:space-between;color:var(--mut);font-size:11.5px;margin-top:34px}
.ci{position:absolute;top:-3px;bottom:-3px;background:rgba(15,42,67,.25);border:2px solid var(--navy);border-radius:6px;transition:.9s cubic-bezier(.2,.8,.2,1)}
.ciTrack{position:relative;height:16px;border-radius:8px;margin:20px 0 8px;display:flex;overflow:visible}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--mut);font-size:12.5px;margin-top:6px}.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.verdict{display:flex;align-items:center;gap:18px;border-radius:12px;padding:20px 22px}.verdict .ic{width:56px;height:56px;border-radius:50%;background:#fff;display:flex;align-items:center;justify-content:center;flex:none}
.verdict h3{margin:0;font-size:34px;font-weight:800;letter-spacing:.3px}.verdict p{margin:4px 0 0;font-size:14.5px}
.v-good{background:var(--goodbg);color:var(--good)}.v-bad{background:var(--badbg);color:var(--bad)}
.flag{display:inline-block;margin-top:10px;padding:5px 12px;border-radius:999px;background:var(--warnbg);color:var(--warn);font-size:13px;font-weight:700}
.hide{display:none}.fade{animation:f .55s ease both}@keyframes f{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
footer{max-width:1040px;margin:0 auto;padding:0 20px 36px;color:var(--mut);font-size:12.5px}
@media(max-width:760px){.tiles{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.big{font-size:38px}.stepper li{font-size:11px}.verdict h3{font-size:26px}}
</style></head><body>
<header class="top"><div class="bar">
 <div class="brand"><span class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/></svg></span>
 <div><b>Bad-Debt Risk Console</b><small>Customer credit-risk screening</small></div></div>
 <div class="pills"><span class="pill">Model: __MODEL__</span><span class="pill">Cut-off: __CUTOFF__</span></div>
</div></header>
<main>
<ol class="stepper" id="stepper">
 <li data-s="1"><span class="dot">1</span>Customer ID</li><li data-s="2"><span class="dot">2</span>Details</li><li data-s="3"><span class="dot">3</span>Risk score</li><li data-s="4"><span class="dot">4</span>Confidence</li><li data-s="5"><span class="dot">5</span>Verdict</li>
</ol>

<section class="panel"><h2>Look up a customer</h2><p class="hint">Enter a Customer ID to retrieve the record and run the risk model.</p>
 <div class="row"><input id="cid" placeholder="Customer ID" autocomplete="off" inputmode="numeric"><button id="fetchBtn">Fetch customer</button></div>
 <div class="chips" id="chips"></div><div class="err" id="err"></div></section>

<section class="panel hide" id="detailsCard"><div class="who"><div class="av" id="av">ID</div><div><b id="whoId"></b><span>Customer record</span></div></div>
 <div class="tiles" id="tiles"></div><div class="grid" id="details"></div>
 <details><summary>Show all fields</summary><div class="grid" id="allFields" style="margin-top:8px"></div></details>
 <div style="margin-top:18px"><button class="alt" id="predBtn">Run risk model</button></div></section>

<section class="panel hide" id="scoreCard"><div class="head2"><div><h2>Raw risk score</h2><div class="big" id="score"></div><div class="sub">Predicted chance of bad debt</div></div></div>
 <div class="meter" id="meter"><div class="zone zg" id="zg"></div><div class="zone zb"></div><div class="cut" id="cut"><span>cut-off __CUTOFF__</span></div><div class="mk" id="mk" style="left:0"><em id="mkLabel"></em></div></div>
 <div class="scale"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
 <div class="legend"><span><i style="background:#BFE3CB"></i>Below cut-off: good debt</span><span><i style="background:#F3B9B9"></i>At or above cut-off: bad debt</span></div></section>

<section class="panel hide" id="ciCard"><div class="head2"><div><h2>Confidence interval (__LEVEL__%)</h2><div class="big" id="ci" style="font-size:32px"></div>
 <div class="sub">Middle __LEVEL__% of scores from the main model and models retrained on resampled data</div></div></div>
 <div class="ciTrack" id="ciTrack"><div class="zone zg" id="zg2"></div><div class="zone zb"></div><div class="cut" id="cut2"></div><div class="ci" id="ciBand" style="left:0;width:0"></div></div>
 <div class="scale" style="margin-top:6px"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></section>

<section class="panel hide" id="verdictCard"><h2 style="margin-bottom:12px">Final verdict</h2><div class="verdict" id="vBox"><div class="ic" id="vIc"></div><div><h3 id="verdict"></h3><p id="vNote"></p></div></div><div id="vFlag"></div></section>
</main>
<footer>Decision-support tool. Scores come from a model trained on historical data and should be reviewed together with other credit information.</footer>

<script>
const $=id=>document.getElementById(id),sleep=ms=>new Promise(r=>setTimeout(r,ms));
const human=k=>{const t=k.split("_").map(w=>(w.length<=2||/\d/.test(w))?w.toUpperCase():w.toLowerCase());const j=t.join(" ");return j.charAt(0).toUpperCase()+j.slice(1)};
const fmt=v=>v===null?"Missing":(typeof v==="number"?(Number.isInteger(v)?v.toLocaleString():v.toLocaleString(undefined,{maximumFractionDigits:2})):v);
const pct=x=>(x*100).toFixed(x<0.01?2:1)+"%";
const rows=o=>Object.entries(o).map(([k,v])=>`<div class="kv"><span>${human(k)}</span><b>${fmt(v)}</b></div>`).join("");
function setStep(n){document.querySelectorAll("#stepper li").forEach(li=>{const s=+li.dataset.s;li.className=s<n?"done":(s===n?"active":"");li.querySelector(".dot").textContent=s<n?"✓":s})}
function reset(){["scoreCard","ciCard","verdictCard"].forEach(i=>$(i).classList.add("hide"))}
function show(id){const e=$(id);e.classList.remove("hide","fade");void e.offsetWidth;e.classList.add("fade")}
function busy(b,on,t){b.disabled=on;if(on){b.dataset.t=b.textContent;b.innerHTML='<span class="spin"></span>'+t}else b.textContent=b.dataset.t||b.textContent}
function err(m){const e=$("err");e.textContent=m||"";e.style.display=m?"block":"none"}
setStep(1);
async function fetchCustomer(){
  reset();err("");$("detailsCard").classList.add("hide");const id=$("cid").value.trim();
  if(!id){err("Please type a customer ID.");return}
  busy($("fetchBtn"),true,"Fetching");
  try{const r=await fetch("/api/customer/"+encodeURIComponent(id));const j=await r.json();
    if(!r.ok){err(j.detail||"Customer not found");setStep(1);return}
    const ents=Object.entries(j.details),nums=ents.filter(([k,v])=>typeof v==="number").slice(0,4),rest=ents.filter(e=>!nums.includes(e));
    $("tiles").innerHTML=nums.map(([k,v])=>`<div class="tile"><small>${human(k)}</small><b>${fmt(v)}</b></div>`).join("");
    $("details").innerHTML=rows(Object.fromEntries(rest));$("allFields").innerHTML=rows(j.all_fields);
    $("av").textContent=String(j.id).slice(0,2);$("whoId").textContent="Customer "+j.id;
    show("detailsCard");setStep(3);
  }catch(e){err("Could not reach the server.")}finally{busy($("fetchBtn"),false)}
}
async function predict(){
  reset();setStep(3);busy($("predBtn"),true,"Running model");const id=$("cid").value.trim();
  try{const r=await fetch("/api/predict/"+encodeURIComponent(id));const j=await r.json();
    if(!r.ok){err(j.detail);return}
    const c=j.cutoff*100;["zg","zg2"].forEach(i=>$(i).style.width=c+"%");["cut","cut2"].forEach(i=>$(i).style.left=c+"%");
    $("score").textContent=pct(j.score);$("mkLabel").textContent=pct(j.score);$("mk").style.left="0%";
    show("scoreCard");await sleep(80);$("mk").style.left=Math.min(Math.max(j.score*100,1),99)+"%";
    await sleep(1300);setStep(4);
    $("ci").textContent=pct(j.ci_low)+"  –  "+pct(j.ci_high);
    const w=Math.max((j.ci_high-j.ci_low)*100,1),l=Math.min(j.ci_low*100,100-w);
    show("ciCard");await sleep(80);$("ciBand").style.left=l+"%";$("ciBand").style.width=w+"%";
    await sleep(1300);setStep(5);
    const bad=j.verdict==="Bad debt";
    $("vBox").className="verdict "+(bad?"v-bad":"v-good");$("verdict").textContent=j.verdict.toUpperCase();
    $("vIc").innerHTML=bad?'<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#B91C1C" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v5M12 18v.5"/></svg>':'<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#15803D" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12.5l5 5L20 6.5"/></svg>';
    $("vNote").textContent="Risk score "+pct(j.score)+(bad?" is at or above":" is below")+" the cut-off of "+pct(j.cutoff)+".";
    $("vFlag").innerHTML=j.close_to_cutoff?'<span class="flag">Uncertain: the confidence interval crosses the cut-off</span>':"";
    show("verdictCard");await sleep(300);setStep(6);
    $("verdictCard").scrollIntoView({behavior:"smooth",block:"nearest"});
  }catch(e){err("Could not reach the server.")}finally{busy($("predBtn"),false)}
}
$("fetchBtn").onclick=fetchCustomer;$("predBtn").onclick=predict;$("cid").addEventListener("keydown",e=>{if(e.key==="Enter")fetchCustomer()});
fetch("/api/samples").then(r=>r.json()).then(s=>{
  const mk=(ids,cls,t)=>ids.map(i=>`<span class="chip" data-id="${i}">${i}<i class="${cls}">${t}</i></span>`).join("");
  $("chips").innerHTML="<span>Examples:</span>"+mk(s.high_risk,"h","high")+mk(s.low_risk,"l","low");
  document.querySelectorAll(".chip").forEach(c=>c.onclick=()=>{$("cid").value=c.dataset.id;fetchCustomer()});
});
</script></body></html>"""

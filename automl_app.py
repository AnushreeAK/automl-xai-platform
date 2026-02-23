"""
Explainable AI AutoML Web Application
Self-contained Flask app with inline HTML/CSS/JS
"""

import os
import io
import json
import uuid
import base64
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from flask import Flask, request, jsonify, session
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (accuracy_score, f1_score, r2_score, mean_absolute_error,
                              mean_squared_error, classification_report)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
import threading

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = os.urandom(24)

# In-memory store for trained models/results (keyed by session id)
STORE = {}
STORE_LOCK = threading.Lock()

# ─────────────────────────────────────────────
# INLINE HTML PAGE
# ─────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AutoML · Explainable AI Platform</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');
:root{
  --bg:#0a0b0f;
  --panel:#111318;
  --border:#1e2130;
  --accent:#00e5ff;
  --accent2:#ff6b35;
  --accent3:#7c3aed;
  --text:#e2e8f0;
  --muted:#64748b;
  --success:#10b981;
  --warn:#f59e0b;
  --danger:#ef4444;
  --glow:0 0 20px rgba(0,229,255,0.15);
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'Syne',sans-serif;min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,var(--accent),transparent);z-index:1000}

/* ── Animated grid bg ── */
.grid-bg{position:fixed;inset:0;background-image:
  linear-gradient(rgba(0,229,255,0.03) 1px,transparent 1px),
  linear-gradient(90deg,rgba(0,229,255,0.03) 1px,transparent 1px);
background-size:60px 60px;pointer-events:none;z-index:0}

.wrap{position:relative;z-index:1;max-width:1400px;margin:0 auto;padding:0 24px}

/* ── Header ── */
header{padding:32px 0 24px;border-bottom:1px solid var(--border)}
.header-inner{display:flex;align-items:center;gap:16px}
.logo-mark{width:44px;height:44px;background:linear-gradient(135deg,var(--accent),var(--accent3));border-radius:10px;display:flex;align-items:center;justify-content:center;font-family:'Space Mono',monospace;font-weight:700;font-size:18px;color:#000;box-shadow:var(--glow)}
.logo-text{font-size:22px;font-weight:800;letter-spacing:-0.5px}
.logo-text span{color:var(--accent)}
.tagline{margin-left:auto;font-size:11px;font-family:'Space Mono',monospace;color:var(--muted);text-transform:uppercase;letter-spacing:2px}

/* ── Steps ── */
.steps{display:flex;gap:0;margin:32px 0;border:1px solid var(--border);border-radius:12px;overflow:hidden}
.step{flex:1;padding:14px 20px;display:flex;align-items:center;gap:10px;font-size:13px;color:var(--muted);transition:all .3s;border-right:1px solid var(--border)}
.step:last-child{border-right:none}
.step.active{background:rgba(0,229,255,0.06);color:var(--accent)}
.step.done{color:var(--success)}
.step-num{width:24px;height:24px;border-radius:50%;border:1px solid currentColor;display:flex;align-items:center;justify-content:center;font-family:'Space Mono',monospace;font-size:11px;flex-shrink:0}
.step.active .step-num{background:var(--accent);color:#000;border-color:var(--accent)}
.step.done .step-num{background:var(--success);color:#000;border-color:var(--success)}

/* ── Upload zone ── */
#upload-section{display:block}
#results-section{display:none}
.upload-zone{border:2px dashed var(--border);border-radius:16px;padding:64px 32px;text-align:center;transition:all .3s;cursor:pointer;position:relative;overflow:hidden}
.upload-zone:hover,.upload-zone.drag{border-color:var(--accent);background:rgba(0,229,255,0.04);box-shadow:var(--glow)}
.upload-zone input{position:absolute;inset:0;opacity:0;cursor:pointer}
.upload-icon{font-size:48px;margin-bottom:16px;display:block}
.upload-title{font-size:20px;font-weight:800;margin-bottom:8px}
.upload-sub{color:var(--muted);font-size:14px;font-family:'Space Mono',monospace}

/* ── Config row ── */
.config-row{display:flex;gap:16px;margin-top:24px;align-items:flex-end}
.field{flex:1}
.field label{display:block;font-size:11px;font-family:'Space Mono',monospace;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-bottom:8px}
.field select,.field input{width:100%;background:var(--panel);border:1px solid var(--border);color:var(--text);padding:10px 14px;border-radius:8px;font-family:'Syne',sans-serif;font-size:14px;outline:none;transition:border-color .2s}
.field select:focus,.field input:focus{border-color:var(--accent)}

/* ── Buttons ── */
.btn{padding:11px 28px;border-radius:8px;border:none;font-family:'Syne',sans-serif;font-weight:600;font-size:14px;cursor:pointer;transition:all .2s;display:inline-flex;align-items:center;gap:8px}
.btn-primary{background:var(--accent);color:#000}
.btn-primary:hover{background:#33eaff;box-shadow:0 0 24px rgba(0,229,255,0.4)}
.btn-secondary{background:transparent;color:var(--accent);border:1px solid var(--accent)}
.btn-secondary:hover{background:rgba(0,229,255,0.08)}
.btn:disabled{opacity:.4;cursor:not-allowed}

/* ── Progress ── */
.progress-wrap{display:none;margin-top:32px}
.progress-label{font-size:12px;font-family:'Space Mono',monospace;color:var(--muted);margin-bottom:8px;display:flex;justify-content:space-between}
.progress-bar{height:4px;background:var(--border);border-radius:4px;overflow:hidden}
.progress-fill{height:100%;background:linear-gradient(90deg,var(--accent3),var(--accent));border-radius:4px;width:0%;transition:width .4s ease}
.log-box{margin-top:16px;background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:14px;font-family:'Space Mono',monospace;font-size:12px;color:var(--muted);height:140px;overflow-y:auto;line-height:1.8}
.log-line{animation:fadein .3s}
@keyframes fadein{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.log-ok{color:var(--success)}
.log-info{color:var(--accent)}
.log-warn{color:var(--warn)}

/* ── Dashboard ── */
.dash-header{display:flex;align-items:center;justify-content:space-between;padding:24px 0 20px}
.dash-title{font-size:26px;font-weight:800}
.model-badge{background:rgba(124,58,237,0.15);border:1px solid var(--accent3);color:#a78bfa;padding:6px 14px;border-radius:20px;font-size:12px;font-family:'Space Mono',monospace}

/* ── Metrics grid ── */
.metrics-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;margin-bottom:28px}
.metric-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:20px;position:relative;overflow:hidden}
.metric-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent3),var(--accent))}
.metric-label{font-size:10px;font-family:'Space Mono',monospace;text-transform:uppercase;letter-spacing:1.5px;color:var(--muted);margin-bottom:8px}
.metric-val{font-size:32px;font-weight:800;line-height:1;letter-spacing:-1px}
.metric-sub{font-size:11px;color:var(--muted);margin-top:6px;font-family:'Space Mono',monospace}

/* ── Charts grid ── */
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:28px}
@media(max-width:900px){.charts-grid{grid-template-columns:1fr}}
.chart-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:22px}
.chart-card.full{grid-column:1/-1}
.chart-title{font-size:13px;font-weight:600;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-bottom:16px;display:flex;align-items:center;gap:8px}
.chart-title::before{content:'';width:3px;height:14px;background:var(--accent);border-radius:2px;display:inline-block}
.chart-img{width:100%;border-radius:8px}

/* ── Table ── */
.table-wrap{overflow-x:auto;border-radius:8px;border:1px solid var(--border)}
table{width:100%;border-collapse:collapse;font-size:13px}
thead{background:rgba(0,229,255,0.05);border-bottom:1px solid var(--border)}
th{padding:10px 14px;text-align:left;font-family:'Space Mono',monospace;font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--muted);font-weight:400}
td{padding:10px 14px;border-bottom:1px solid rgba(30,33,48,0.6)}
tr:last-child td{border-bottom:none}
tr:hover td{background:rgba(255,255,255,0.02)}
.tag{display:inline-block;padding:2px 8px;border-radius:4px;font-size:10px;font-family:'Space Mono',monospace}
.tag-num{background:rgba(0,229,255,0.1);color:var(--accent)}
.tag-cat{background:rgba(255,107,53,0.1);color:var(--accent2)}
.tag-target{background:rgba(124,58,237,0.1);color:#a78bfa}

/* ── Local explain ── */
.local-section{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:22px;margin-bottom:28px}
.local-row{display:flex;gap:16px;align-items:flex-end;margin-bottom:20px;flex-wrap:wrap}
.row-idx-input{width:120px}
.explain-output{display:none}
.pred-box{background:rgba(0,0,0,0.3);border:1px solid var(--border);border-radius:8px;padding:14px 20px;display:inline-flex;flex-direction:column;gap:4px;min-width:180px}
.pred-label{font-size:10px;font-family:'Space Mono',monospace;text-transform:uppercase;letter-spacing:1px;color:var(--muted)}
.pred-val{font-size:28px;font-weight:800;letter-spacing:-1px;color:var(--accent)}

/* ── Models comparison ── */
.models-table-wrap{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:22px;margin-bottom:28px}
.bar-mini{display:inline-block;height:8px;background:linear-gradient(90deg,var(--accent3),var(--accent));border-radius:4px;vertical-align:middle;margin-left:8px}
.best-row td{background:rgba(0,229,255,0.04)!important}
.best-row td:first-child{color:var(--accent);font-weight:600}

/* ── Dataset info ── */
.info-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:28px}
.info-chip{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:14px;text-align:center}
.info-chip-val{font-size:22px;font-weight:800;color:var(--accent)}
.info-chip-label{font-size:10px;font-family:'Space Mono',monospace;text-transform:uppercase;letter-spacing:1px;color:var(--muted);margin-top:4px}

/* ── Notification ── */
.notif{position:fixed;top:24px;right:24px;background:var(--danger);color:#fff;padding:12px 20px;border-radius:8px;font-size:13px;z-index:9999;transform:translateX(120%);transition:transform .3s;max-width:320px}
.notif.show{transform:none}
.notif.success{background:var(--success);color:#000}

/* ── Tooltip ── */
.tooltip-icon{display:inline-flex;width:16px;height:16px;border-radius:50%;border:1px solid var(--muted);align-items:center;justify-content:center;font-size:9px;color:var(--muted);cursor:help;position:relative;margin-left:4px}
.tooltip-icon:hover::after{content:attr(data-tip);position:absolute;bottom:120%;left:50%;transform:translateX(-50%);background:#1e2130;border:1px solid var(--border);padding:6px 10px;border-radius:6px;font-size:11px;white-space:nowrap;color:var(--text);pointer-events:none;z-index:100}

/* ── Footer ── */
footer{border-top:1px solid var(--border);padding:24px 0;margin-top:48px;text-align:center;font-family:'Space Mono',monospace;font-size:11px;color:var(--muted)}

/* ── Scrollbar ── */
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
</style>
</head>
<body>
<div class="grid-bg"></div>
<div class="notif" id="notif"></div>

<div class="wrap">
  <header>
    <div class="header-inner">
      <div class="logo-mark">AI</div>
      <div>
        <div class="logo-text">Auto<span>ML</span> · XAI</div>
      </div>
      <div class="tagline">Explainable AI · No-Code · Offline</div>
    </div>
  </header>

  <!-- Steps -->
  <div class="steps">
    <div class="step active" id="step1"><div class="step-num">1</div>Upload Dataset</div>
    <div class="step" id="step2"><div class="step-num">2</div>Configure</div>
    <div class="step" id="step3"><div class="step-num">3</div>Train Models</div>
    <div class="step" id="step4"><div class="step-num">4</div>Explain & Explore</div>
  </div>

  <!-- Upload Section -->
  <div id="upload-section">
    <div class="upload-zone" id="drop-zone">
      <input type="file" id="csv-file" accept=".csv">
      <span class="upload-icon">📊</span>
      <div class="upload-title">Drop your CSV dataset here</div>
      <div class="upload-sub">or click to browse · supports any tabular dataset</div>
    </div>

    <div id="config-area" style="display:none">
      <div class="config-row" style="margin-top:28px">
        <div class="field" style="flex:2">
          <label>Target Column <span class="tooltip-icon" data-tip="Column to predict">?</span></label>
          <select id="target-col"><option>— select after upload —</option></select>
        </div>
        <div class="field">
          <label>CV Folds</label>
          <select id="cv-folds">
            <option value="3">3 folds</option>
            <option value="5" selected>5 folds</option>
            <option value="10">10 folds</option>
          </select>
        </div>
        <div class="field">
          <label>Test Size</label>
          <select id="test-size">
            <option value="0.15">15%</option>
            <option value="0.2" selected>20%</option>
            <option value="0.3">30%</option>
          </select>
        </div>
        <div>
          <button class="btn btn-primary" id="train-btn" onclick="startTraining()">
            ⚡ Train AutoML
          </button>
        </div>
      </div>

      <!-- Dataset preview -->
      <div id="dataset-preview" style="margin-top:24px"></div>
    </div>

    <!-- Progress -->
    <div class="progress-wrap" id="progress-wrap">
      <div class="progress-label">
        <span id="progress-label-text">Initializing...</span>
        <span id="progress-pct">0%</span>
      </div>
      <div class="progress-bar"><div class="progress-fill" id="progress-fill"></div></div>
      <div class="log-box" id="log-box"></div>
    </div>
  </div>

  <!-- Results Section -->
  <div id="results-section">
    <div class="dash-header">
      <div>
        <div class="dash-title">Training Complete</div>
        <div style="color:var(--muted);font-size:13px;margin-top:4px;font-family:'Space Mono',monospace" id="dash-subtitle"></div>
      </div>
      <div style="display:flex;gap:12px;align-items:center">
        <div class="model-badge" id="model-badge">Best Model</div>
        <button class="btn btn-secondary" onclick="resetApp()">← New Dataset</button>
      </div>
    </div>

    <!-- Dataset chips -->
    <div class="info-grid" id="info-chips"></div>

    <!-- Metric cards -->
    <div class="metrics-grid" id="metrics-grid"></div>

    <!-- Model comparison table -->
    <div class="models-table-wrap">
      <div class="chart-title">Model Comparison (Cross-Validation)</div>
      <div class="table-wrap" id="models-table-wrap"></div>
    </div>

    <!-- Charts -->
    <div class="charts-grid" id="charts-grid"></div>

    <!-- Feature columns info -->
    <div class="chart-card" style="margin-bottom:28px">
      <div class="chart-title">Feature Analysis</div>
      <div class="table-wrap" id="features-table"></div>
    </div>

    <!-- Local Explanations -->
    <div class="local-section">
      <div class="chart-title">Local Explanation (LIME-Style)</div>
      <p style="font-size:13px;color:var(--muted);margin-bottom:16px;font-family:'Space Mono',monospace">Explain any individual prediction by perturbing features around the sample.</p>
      <div class="local-row">
        <div class="field row-idx-input">
          <label>Row Index</label>
          <input type="number" id="row-index" value="0" min="0">
        </div>
        <button class="btn btn-primary" onclick="explainLocal()">🔍 Explain This Prediction</button>
      </div>
      <div class="explain-output" id="explain-output">
        <div style="display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start">
          <div>
            <div class="pred-label">Prediction</div>
            <div class="pred-box"><div class="pred-label">Result</div><div class="pred-val" id="local-pred">—</div><div class="pred-label" id="local-prob" style="color:var(--accent2)"></div></div>
          </div>
          <div style="flex:1;min-width:300px">
            <img id="local-chart" class="chart-img" style="border-radius:8px">
          </div>
        </div>
      </div>
    </div>

    <!-- Predictions table -->
    <div class="chart-card full" style="margin-bottom:40px">
      <div class="chart-title">Prediction Results (Test Set Sample)</div>
      <div class="table-wrap" id="pred-table-wrap"></div>
    </div>
  </div>

  <footer>AutoML · XAI Platform · 100% Offline · No External APIs</footer>
</div>

<script>
let uploadedFile=null, columns=[], sessionId=null;

// ── Drag & drop ──
const dz=document.getElementById('drop-zone');
dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('drag')});
dz.addEventListener('dragleave',()=>dz.classList.remove('drag'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('drag');const f=e.dataTransfer.files[0];if(f&&f.name.endsWith('.csv')){document.getElementById('csv-file').files;handleFile(f)}else notify('Please upload a CSV file','error')});
document.getElementById('csv-file').addEventListener('change',e=>{if(e.target.files[0])handleFile(e.target.files[0])});

function handleFile(file){
  uploadedFile=file;
  const fd=new FormData();fd.append('file',file);
  markStep(2);
  fetch('/upload',{method:'POST',body:fd})
    .then(r=>r.json()).then(d=>{
      if(d.error){notify(d.error,'error');return}
      columns=d.columns;sessionId=d.session_id;
      // Populate target dropdown
      const sel=document.getElementById('target-col');
      sel.innerHTML=columns.map(c=>`<option value="${c}">${c}</option>`).join('');
      sel.value=d.suggested_target||columns[columns.length-1];
      // Show preview
      renderPreview(d);
      document.getElementById('config-area').style.display='block';
      notify(`Loaded: ${d.rows} rows × ${d.cols} columns`,'success');
    }).catch(e=>notify('Upload failed: '+e,'error'));
}

function renderPreview(d){
  const p=document.getElementById('dataset-preview');
  const nullInfo=Object.entries(d.nulls||{}).filter(([k,v])=>v>0).map(([k,v])=>`<span class="tag tag-cat">${k}: ${v} nulls</span>`).join(' ');
  p.innerHTML=`
    <div style="background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:18px">
      <div style="display:flex;gap:24px;flex-wrap:wrap;margin-bottom:14px;font-family:'Space Mono',monospace;font-size:12px">
        <span>📁 <b style="color:var(--text)">${uploadedFile.name}</b></span>
        <span style="color:var(--muted)">${d.rows} rows</span>
        <span style="color:var(--muted)">${d.cols} columns</span>
        <span style="color:var(--accent)">${d.num_features} numerical</span>
        <span style="color:var(--accent2)">${d.cat_features} categorical</span>
        ${nullInfo?`<span style="color:var(--warn)">⚠ Nulls detected</span>`:'<span style="color:var(--success)">✓ No nulls</span>'}
      </div>
      ${nullInfo?`<div style="margin-bottom:12px;display:flex;gap:6px;flex-wrap:wrap">${nullInfo}</div>`:''}
      <div style="overflow-x:auto">${d.preview_html}</div>
    </div>`;
}

function setProgress(pct,label){
  document.getElementById('progress-fill').style.width=pct+'%';
  document.getElementById('progress-label-text').textContent=label;
  document.getElementById('progress-pct').textContent=pct+'%';
}
function addLog(msg,cls=''){
  const box=document.getElementById('log-box');
  const line=document.createElement('div');
  line.className='log-line'+(cls?' '+cls:'');
  line.textContent='› '+msg;
  box.appendChild(line);box.scrollTop=box.scrollHeight;
}

function startTraining(){
  if(!uploadedFile){notify('Upload a file first','error');return}
  const target=document.getElementById('target-col').value;
  const folds=document.getElementById('cv-folds').value;
  const test_size=document.getElementById('test-size').value;
  markStep(3);
  document.getElementById('progress-wrap').style.display='block';
  document.getElementById('train-btn').disabled=true;
  setProgress(5,'Preprocessing data...');
  addLog('Starting AutoML pipeline...','log-info');
  fetch('/train',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:sessionId,target,folds:parseInt(folds),test_size:parseFloat(test_size)})})
  .then(r=>r.json()).then(d=>{
    if(d.error){notify(d.error,'error');document.getElementById('train-btn').disabled=false;return}
    animateTraining(d);
  }).catch(e=>{notify('Training failed: '+e,'error');document.getElementById('train-btn').disabled=false});
}

function animateTraining(d){
  const steps=[
    [15,'Encoding categorical features...','log-ok'],
    [30,'Scaling numerical features...','log-ok'],
    [45,'Training Random Forest...','log-info'],
    [55,'Training Gradient Boosting...','log-info'],
    [65,'Training Linear model...','log-info'],
    [75,'Running cross-validation...','log-info'],
    [85,'Computing feature importance...','log-ok'],
    [92,'Generating explanations...','log-ok'],
    [100,'Training complete!','log-ok'],
  ];
  let i=0;
  const run=()=>{
    if(i<steps.length){
      const [pct,label,cls]=steps[i++];
      setProgress(pct,label);addLog(label,cls);
      setTimeout(run,300+Math.random()*200);
    } else {
      setTimeout(()=>renderResults(d),400);
    }
  };run();
}

function renderResults(d){
  markStep(4);
  document.getElementById('upload-section').style.display='none';
  document.getElementById('results-section').style.display='block';
  window.resultData=d;

  document.getElementById('model-badge').textContent=d.best_model;
  document.getElementById('dash-subtitle').textContent=
    `${d.problem_type.toUpperCase()} · Target: "${d.target}" · ${d.n_train} train / ${d.n_test} test samples`;

  // Info chips
  const chips=[
    {v:d.n_train+d.n_test,l:'Total Rows'},
    {v:d.n_features,l:'Features Used'},
    {v:d.n_train,l:'Train Samples'},
    {v:d.n_test,l:'Test Samples'},
    {v:d.cv_folds,l:'CV Folds'},
    {v:d.problem_type==='classification'?d.n_classes:'—',l:'Classes'},
  ];
  document.getElementById('info-chips').innerHTML=chips.map(c=>
    `<div class="info-chip"><div class="info-chip-val">${c.v}</div><div class="info-chip-label">${c.l}</div></div>`).join('');

  // Metric cards
  const mc=document.getElementById('metrics-grid');
  mc.innerHTML='';
  for(const [k,v] of Object.entries(d.metrics)){
    const card=document.createElement('div');card.className='metric-card';
    card.innerHTML=`<div class="metric-label">${k}</div><div class="metric-val">${typeof v==='number'?v.toFixed(4):v}</div>`;
    mc.appendChild(card);
  }

  // Model comparison table
  let tbl=`<table><thead><tr><th>Model</th><th>CV Score</th><th>CV Std</th><th>Score Bar</th></tr></thead><tbody>`;
  const maxScore=Math.max(...d.model_comparison.map(m=>m.cv_score));
  for(const m of d.model_comparison){
    const isBest=m.name===d.best_model;
    const barW=Math.round((m.cv_score/maxScore)*120);
    tbl+=`<tr class="${isBest?'best-row':''}">
      <td>${m.name}${isBest?' ⭐':''}</td>
      <td>${m.cv_score.toFixed(4)}</td>
      <td>±${m.cv_std.toFixed(4)}</td>
      <td><span class="bar-mini" style="width:${barW}px"></span></td>
    </tr>`;
  }
  tbl+=`</tbody></table>`;
  document.getElementById('models-table-wrap').innerHTML=tbl;

  // Charts
  const cg=document.getElementById('charts-grid');cg.innerHTML='';
  const charts=[
    {key:'feat_importance_chart',title:'Global Feature Importance (SHAP-Style)'},
    {key:'cv_comparison_chart',title:'Model CV Performance'},
    {key:'confusion_or_residual_chart',title:d.problem_type==='classification'?'Confusion Matrix':'Residual Analysis'},
    {key:'feature_dist_chart',title:'Top Feature Distributions'},
  ];
  for(const c of charts){
    if(!d[c.key])continue;
    const card=document.createElement('div');card.className='chart-card';
    card.innerHTML=`<div class="chart-title">${c.title}</div><img class="chart-img" src="data:image/png;base64,${d[c.key]}">`;
    cg.appendChild(card);
  }

  // Features table
  let ftbl=`<table><thead><tr><th>Feature</th><th>Type</th><th>Nulls</th><th>Unique</th><th>Importance</th></tr></thead><tbody>`;
  for(const f of d.feature_info){
    const bar=Math.round((f.importance||0)*200);
    ftbl+=`<tr>
      <td>${f.name}</td>
      <td><span class="tag ${f.dtype==='numerical'?'tag-num':'tag-cat'}">${f.dtype}</span></td>
      <td>${f.nulls}</td>
      <td>${f.unique}</td>
      <td><span class="bar-mini" style="width:${Math.max(4,bar)}px"></span> ${(f.importance||0).toFixed(4)}</td>
    </tr>`;
  }
  ftbl+=`</tbody></table>`;
  document.getElementById('features-table').innerHTML=ftbl;

  // Predictions table
  const pt=document.getElementById('pred-table-wrap');
  const cols=['Index','Actual','Predicted','Correct/Error'];
  let ptbl=`<table><thead><tr>${cols.map(c=>`<th>${c}</th>`).join('')}</tr></thead><tbody>`;
  for(const row of d.predictions.slice(0,50)){
    const ok=d.problem_type==='classification'?String(row.actual)===String(row.predicted):'';
    const badge=d.problem_type==='classification'
      ?`<span style="color:${ok?'var(--success)':'var(--danger)'}">${ok?'✓':'✗'}</span>`
      :`<span style="color:var(--muted)">${Math.abs(row.actual-row.predicted).toFixed(3)}</span>`;
    ptbl+=`<tr><td>${row.index}</td><td>${row.actual}</td><td>${row.predicted}</td><td>${badge}</td></tr>`;
  }
  ptbl+=`</tbody></table>`;
  pt.innerHTML=ptbl;

  window.scrollTo({top:0,behavior:'smooth'});
}

function explainLocal(){
  const idx=parseInt(document.getElementById('row-index').value)||0;
  fetch('/explain_local',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({session_id:sessionId,row_index:idx})})
  .then(r=>r.json()).then(d=>{
    if(d.error){notify(d.error,'error');return}
    document.getElementById('local-pred').textContent=d.prediction;
    document.getElementById('local-prob').textContent=d.probability?`Confidence: ${(d.probability*100).toFixed(1)}%`:'';
    document.getElementById('local-chart').src='data:image/png;base64,'+d.chart;
    document.getElementById('explain-output').style.display='block';
  });
}

function resetApp(){
  location.reload();
}

function markStep(n){
  for(let i=1;i<=4;i++){
    const el=document.getElementById('step'+i);
    el.className='step'+(i<n?' done':i===n?' active':'');
  }
}

function notify(msg,type='success'){
  const el=document.getElementById('notif');
  el.textContent=msg;el.className='notif show'+(type==='error'?' ':'  success');
  setTimeout(()=>el.classList.remove('show'),3000);
}
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────
# HELPER: figure → base64
# ─────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight',
                facecolor='#111318', edgecolor='none')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


# ─────────────────────────────────────────────
# PLOTTING HELPERS (dark theme)
# ─────────────────────────────────────────────
DARK = {
    'bg': '#111318',
    'panel': '#161920',
    'text': '#e2e8f0',
    'muted': '#64748b',
    'accent': '#00e5ff',
    'accent2': '#ff6b35',
    'accent3': '#7c3aed',
    'success': '#10b981',
    'warn': '#f59e0b',
    'danger': '#ef4444',
}

def dark_fig(w=8, h=5):
    fig, ax = plt.subplots(figsize=(w, h), facecolor=DARK['bg'])
    ax.set_facecolor(DARK['panel'])
    ax.tick_params(colors=DARK['muted'])
    ax.spines[:].set_color(DARK['muted'])
    ax.spines[:].set_alpha(0.3)
    return fig, ax

def dark_figs(r, c, w=12, h=5):
    fig, axes = plt.subplots(r, c, figsize=(w, h), facecolor=DARK['bg'])
    axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    for ax in axes_flat:
        ax.set_facecolor(DARK['panel'])
        ax.tick_params(colors=DARK['muted'])
        ax.spines[:].set_color(DARK['muted'])
        ax.spines[:].set_alpha(0.3)
    return fig, axes


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df, target_col):
    df = df.copy()
    # Drop rows where target is null
    df = df.dropna(subset=[target_col])

    feature_cols = [c for c in df.columns if c != target_col]

    # Identify feature types
    num_cols, cat_cols = [], []
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    # Fill missing values
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode()[0] if len(df[c].mode()) > 0 else 'MISSING')

    # Encode categoricals
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le

    # Determine problem type and encode target
    target_vals = df[target_col]
    if pd.api.types.is_numeric_dtype(target_vals):
        unique_count = target_vals.nunique()
        if unique_count <= 20 and unique_count / len(df) < 0.05:
            problem_type = 'classification'
        else:
            problem_type = 'regression'
    else:
        problem_type = 'classification'

    target_encoder = None
    if problem_type == 'classification' and not pd.api.types.is_numeric_dtype(target_vals):
        target_encoder = LabelEncoder()
        df[target_col] = target_encoder.fit_transform(df[target_col].astype(str))
    elif problem_type == 'classification':
        df[target_col] = df[target_col].astype(int)

    # Scale features
    scaler = StandardScaler()
    X = df[feature_cols].values.astype(float)
    X_scaled = scaler.fit_transform(X)
    y = df[target_col].values

    return (X_scaled, y, feature_cols, num_cols, cat_cols,
            problem_type, scaler, encoders, target_encoder)


# ─────────────────────────────────────────────
# TRAIN MODELS
# ─────────────────────────────────────────────
def train_models(X, y, problem_type, folds, test_size):
    from sklearn.model_selection import train_test_split

    n = len(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42,
        stratify=y if problem_type == 'classification' else None
    )

    if problem_type == 'classification':
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
        }
        scoring = 'f1_weighted'
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    else:
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Ridge Regression': Ridge(alpha=1.0),
        }
        scoring = 'r2'
        cv = KFold(n_splits=folds, shuffle=True, random_state=42)

    results = []
    trained = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        model.fit(X_train, y_train)
        trained[name] = model
        results.append({'name': name, 'cv_score': float(scores.mean()), 'cv_std': float(scores.std())})

    best = max(results, key=lambda r: r['cv_score'])
    best_model = trained[best['name']]

    return best_model, best['name'], trained, results, X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def compute_metrics(model, X_test, y_test, problem_type):
    y_pred = model.predict(X_test)
    if problem_type == 'classification':
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        n_cls = len(np.unique(y_test))
        return {'Accuracy': round(acc, 4), 'F1 Score': round(f1, 4), 'Test Samples': len(y_test), 'Classes': n_cls}
    else:
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        return {'R² Score': round(r2, 4), 'MAE': round(mae, 4), 'RMSE': round(rmse, 4), 'Test Samples': len(y_test)}


# ─────────────────────────────────────────────
# CHART: global feature importance (SHAP-style)
# ─────────────────────────────────────────────
def chart_feature_importance(model, feature_names, X_train, y_train, problem_type):
    # Try built-in importances first, then permutation importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        if coef.ndim > 1:
            importances = np.abs(coef).mean(axis=0)
        else:
            importances = np.abs(coef)
        importances = importances / (importances.sum() + 1e-9)
    else:
        perm = permutation_importance(model, X_train, y_train, n_repeats=5, random_state=42)
        importances = perm.importances_mean
        importances = np.clip(importances, 0, None)
        importances = importances / (importances.sum() + 1e-9)

    top_n = min(15, len(feature_names))
    idx = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals = importances[idx]

    # Normalize to [0, 1] for display
    vals_norm = vals / (vals.max() + 1e-9)

    colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(names)))
    fig, ax = dark_fig(8, max(4, top_n * 0.4 + 1))
    bars = ax.barh(names, vals_norm, color=colors, height=0.65)
    ax.set_xlabel('Relative Importance', color=DARK['muted'])
    ax.set_title('Global Feature Importance', color=DARK['text'], pad=12, fontsize=11)
    ax.tick_params(axis='y', labelcolor=DARK['text'], labelsize=9)
    ax.tick_params(axis='x', labelcolor=DARK['muted'], labelsize=8)
    for bar, v in zip(bars, vals_norm):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{v:.3f}', va='center', ha='left', fontsize=7, color=DARK['muted'])
    fig.tight_layout()
    return fig_to_b64(fig), list(zip(names, vals.tolist()))


# ─────────────────────────────────────────────
# CHART: CV comparison
# ─────────────────────────────────────────────
def chart_cv_comparison(model_results):
    names = [r['name'].replace(' ', '\n') for r in model_results]
    scores = [r['cv_score'] for r in model_results]
    stds = [r['cv_std'] for r in model_results]
    colors_list = [DARK['accent'], DARK['accent2'], DARK['accent3']]

    fig, ax = dark_fig(7, 4)
    bars = ax.bar(names, scores, color=colors_list[:len(names)], width=0.5,
                  yerr=stds, capsize=6, error_kw={'color': DARK['muted'], 'linewidth': 1.5})
    ax.set_ylabel('CV Score', color=DARK['muted'])
    ax.set_title('Cross-Validation Scores', color=DARK['text'], pad=12, fontsize=11)
    ax.tick_params(colors=DARK['text'])
    ax.set_ylim(0, min(1.15, max(scores) * 1.15))
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stds)*1.5,
                f'{score:.4f}', ha='center', va='bottom', fontsize=9, color=DARK['text'])
    fig.tight_layout()
    return fig_to_b64(fig)


# ─────────────────────────────────────────────
# CHART: confusion matrix or residual
# ─────────────────────────────────────────────
def chart_confusion_or_residual(model, X_test, y_test, problem_type):
    y_pred = model.predict(X_test)
    if problem_type == 'classification':
        from sklearn.metrics import confusion_matrix
        labels = np.unique(np.concatenate([y_test, y_pred]))
        if len(labels) > 20:
            labels = labels[:20]
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        fig, ax = dark_fig(6, 5)
        im = ax.imshow(cm, cmap='plasma', aspect='auto')
        ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8, color=DARK['text'])
        ax.set_yticklabels(labels, fontsize=8, color=DARK['text'])
        ax.set_xlabel('Predicted', color=DARK['muted'])
        ax.set_ylabel('Actual', color=DARK['muted'])
        ax.set_title('Confusion Matrix', color=DARK['text'], pad=12, fontsize=11)
        if cm.shape[0] <= 10:
            thresh = cm.max() / 2
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                            fontsize=9, color='white' if cm[i, j] < thresh else 'black')
        plt.colorbar(im, ax=ax)
    else:
        residuals = y_test - y_pred
        fig, ax = dark_fig(7, 4)
        ax.scatter(y_pred, residuals, alpha=0.5, s=20, color=DARK['accent'], edgecolors='none')
        ax.axhline(0, color=DARK['accent2'], linewidth=1.5, linestyle='--')
        ax.set_xlabel('Predicted Values', color=DARK['muted'])
        ax.set_ylabel('Residuals', color=DARK['muted'])
        ax.set_title('Residual Plot', color=DARK['text'], pad=12, fontsize=11)
    fig.tight_layout()
    return fig_to_b64(fig)


# ─────────────────────────────────────────────
# CHART: feature distributions
# ─────────────────────────────────────────────
def chart_feature_dist(df, feature_names, importance_pairs, target_col, problem_type):
    top_features = [name for name, _ in sorted(importance_pairs, key=lambda x: -x[1])[:4]]
    top_features = [f for f in top_features if f in df.columns][:4]
    if not top_features:
        return None

    fig, axes = plt.subplots(1, len(top_features), figsize=(4*len(top_features), 4), facecolor=DARK['bg'])
    if len(top_features) == 1:
        axes = [axes]
    else:
        axes = list(axes)

    colors = [DARK['accent'], DARK['accent2'], DARK['accent3'], DARK['success']]
    for ax, feat, col in zip(axes, top_features, colors):
        ax.set_facecolor(DARK['panel'])
        ax.tick_params(colors=DARK['muted'])
        ax.spines[:].set_color(DARK['muted']); ax.spines[:].set_alpha(0.3)
        vals = df[feat].dropna()
        if vals.nunique() <= 15:
            vc = vals.value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color=col, alpha=0.85)
        else:
            ax.hist(vals, bins=25, color=col, alpha=0.85, edgecolor='none')
        ax.set_title(feat[:18], color=DARK['text'], fontsize=9)
        ax.tick_params(labelsize=7)
    fig.suptitle('Top Feature Distributions', color=DARK['text'], fontsize=10, y=1.02)
    fig.tight_layout()
    return fig_to_b64(fig)


# ─────────────────────────────────────────────
# LOCAL EXPLANATION (LIME-style perturbation)
# ─────────────────────────────────────────────
def lime_local_explain(model, X_sample, feature_names, problem_type, n_samples=500):
    """Simple LIME-style local explanation via random perturbation + linear surrogate."""
    x = X_sample.reshape(1, -1)
    n_feat = len(feature_names)

    np.random.seed(42)
    # Generate perturbed samples (Gaussian noise around the sample)
    noise = np.random.randn(n_samples, n_feat) * 0.5
    X_perturbed = x + noise

    # Get predictions from black-box model
    if problem_type == 'classification' and hasattr(model, 'predict_proba'):
        preds = model.predict_proba(X_perturbed)
        # Use the class of the original prediction
        orig_class = model.predict(x)[0]
        classes = model.classes_ if hasattr(model, 'classes_') else np.unique(preds.argmax(axis=1))
        class_idx = np.where(classes == orig_class)[0]
        class_idx = int(class_idx[0]) if len(class_idx) > 0 else 0
        y_pert = preds[:, class_idx]
    else:
        y_pert = model.predict(X_perturbed).astype(float)

    # Fit a Ridge (linear surrogate) model
    surr = Ridge(alpha=1.0)
    surr.fit(noise, y_pert)
    coefs = surr.coef_

    # Top features by absolute coefficient
    top_n = min(12, n_feat)
    idx = np.argsort(np.abs(coefs))[-top_n:]
    names_top = [feature_names[i] for i in idx]
    coef_top = coefs[idx]

    # Plot
    colors = [DARK['success'] if c > 0 else DARK['danger'] for c in coef_top]
    fig, ax = dark_fig(8, max(4, top_n * 0.45 + 1))
    y_pos = range(len(names_top))
    ax.barh(y_pos, coef_top, color=colors, height=0.6)
    ax.set_yticks(y_pos); ax.set_yticklabels(names_top, fontsize=9, color=DARK['text'])
    ax.axvline(0, color=DARK['muted'], linewidth=0.8)
    ax.set_xlabel('Contribution (Surrogate Weight)', color=DARK['muted'])
    ax.set_title('LIME-Style Local Explanation', color=DARK['text'], pad=12, fontsize=11)
    pos_patch = mpatches.Patch(color=DARK['success'], label='Positive contribution')
    neg_patch = mpatches.Patch(color=DARK['danger'], label='Negative contribution')
    ax.legend(handles=[pos_patch, neg_patch], fontsize=8, facecolor=DARK['panel'],
              edgecolor=DARK['muted'], labelcolor=DARK['text'])
    fig.tight_layout()
    return fig_to_b64(fig)


# ─────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────
@app.route('/')
def index():
    return HTML


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    f = request.files['file']
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({'error': f'Could not parse CSV: {e}'})

    if df.empty or len(df.columns) < 2:
        return jsonify({'error': 'Dataset must have at least 2 columns'})

    sid = str(uuid.uuid4())[:12]
    with STORE_LOCK:
        STORE[sid] = {'df': df}

    # Count feature types (excluding potential target)
    num_feat = sum(1 for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
    cat_feat = len(df.columns) - num_feat

    # Null info
    nulls = {c: int(df[c].isnull().sum()) for c in df.columns if df[c].isnull().sum() > 0}

    # Suggest last column as target
    suggested = df.columns[-1]

    # HTML preview (first 5 rows, styled)
    preview_df = df.head(5)
    html = preview_df.to_html(classes='', index=False, border=0, max_cols=12)
    html = html.replace('<table ', '<table style="font-size:12px;font-family:Space Mono,monospace;white-space:nowrap;color:#e2e8f0" ')
    html = html.replace('<thead>', '<thead style="color:#64748b">')

    return jsonify({
        'session_id': sid,
        'columns': list(df.columns),
        'rows': len(df),
        'cols': len(df.columns),
        'num_features': num_feat,
        'cat_features': cat_feat,
        'nulls': nulls,
        'suggested_target': suggested,
        'preview_html': html,
    })


@app.route('/train', methods=['POST'])
def train():
    data = request.json
    sid = data.get('session_id')
    target_col = data.get('target')
    folds = int(data.get('folds', 5))
    test_size = float(data.get('test_size', 0.2))

    with STORE_LOCK:
        store = STORE.get(sid)
    if not store or 'df' not in store:
        return jsonify({'error': 'Session expired. Please re-upload.'})

    df = store['df'].copy()

    if target_col not in df.columns:
        return jsonify({'error': f'Target column "{target_col}" not found'})

    if len(df) < 20:
        return jsonify({'error': 'Dataset too small (need ≥20 rows)'})

    try:
        (X, y, feature_cols, num_cols, cat_cols,
         problem_type, scaler, encoders, target_encoder) = preprocess(df, target_col)

        best_model, best_name, trained, model_results, X_train, X_test, y_train, y_test = \
            train_models(X, y, problem_type, folds, test_size)

        metrics = compute_metrics(best_model, X_test, y_test, problem_type)

        # Global feature importance chart
        fi_chart, importance_pairs = chart_feature_importance(
            best_model, feature_cols, X_train, y_train, problem_type)

        # Feature info
        feature_info = []
        imp_dict = dict(importance_pairs)
        for fc in feature_cols:
            feature_info.append({
                'name': fc,
                'dtype': 'numerical' if fc in num_cols else 'categorical',
                'nulls': int(df[fc].isnull().sum()),
                'unique': int(df[fc].nunique()),
                'importance': round(imp_dict.get(fc, 0), 6),
            })
        feature_info.sort(key=lambda x: -x['importance'])

        # CV comparison chart
        cv_chart = chart_cv_comparison(model_results)

        # Confusion / residual chart
        cr_chart = chart_confusion_or_residual(best_model, X_test, y_test, problem_type)

        # Distribution chart
        feat_df = df[feature_cols].copy()
        dist_chart = chart_feature_dist(feat_df, feature_cols, importance_pairs, target_col, problem_type)

        # Predictions sample
        y_pred = best_model.predict(X_test)
        predictions = [
            {'index': i, 'actual': float(a) if problem_type == 'regression' else int(a),
             'predicted': float(p) if problem_type == 'regression' else int(p)}
            for i, (a, p) in enumerate(zip(y_test[:100], y_pred[:100]))
        ]

        n_classes = int(len(np.unique(y))) if problem_type == 'classification' else 0

        # Save to store for local explain
        with STORE_LOCK:
            STORE[sid].update({
                'best_model': best_model,
                'feature_cols': feature_cols,
                'X': X,
                'y': y,
                'problem_type': problem_type,
                'target_encoder': target_encoder,
            })

        return jsonify({
            'best_model': best_name,
            'problem_type': problem_type,
            'target': target_col,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(feature_cols),
            'cv_folds': folds,
            'n_classes': n_classes,
            'metrics': metrics,
            'model_comparison': model_results,
            'feature_info': feature_info,
            'predictions': predictions,
            'feat_importance_chart': fi_chart,
            'cv_comparison_chart': cv_chart,
            'confusion_or_residual_chart': cr_chart,
            'feature_dist_chart': dist_chart,
        })

    except Exception as e:
        import traceback
        return jsonify({'error': f'Training error: {str(e)}', 'trace': traceback.format_exc()})


@app.route('/explain_local', methods=['POST'])
def explain_local():
    data = request.json
    sid = data.get('session_id')
    row_idx = int(data.get('row_index', 0))

    with STORE_LOCK:
        store = STORE.get(sid)
    if not store or 'best_model' not in store:
        return jsonify({'error': 'No trained model found. Please train first.'})

    X = store['X']
    y = store['y']
    model = store['best_model']
    feature_cols = store['feature_cols']
    problem_type = store['problem_type']

    if row_idx >= len(X):
        row_idx = len(X) - 1

    x_sample = X[row_idx]
    actual = y[row_idx]

    try:
        pred = model.predict(x_sample.reshape(1, -1))[0]
        prob = None
        if problem_type == 'classification' and hasattr(model, 'predict_proba'):
            proba = model.predict_proba(x_sample.reshape(1, -1))[0]
            prob = float(np.max(proba))

        chart = lime_local_explain(model, x_sample, feature_cols, problem_type)

        return jsonify({
            'prediction': float(pred) if problem_type == 'regression' else int(pred),
            'actual': float(actual) if problem_type == 'regression' else int(actual),
            'probability': prob,
            'chart': chart,
        })
    except Exception as e:
        return jsonify({'error': f'Explanation error: {str(e)}'})


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 55)
    print("  AutoML · XAI Platform")
    print("  Open: http://localhost:5000")
    print("=" * 55)
    app.run(debug=False, host='0.0.0.0', port=5000)

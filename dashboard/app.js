"use strict";
let state = null, family = "all", busy = false, lastSuccess = 0;
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const clamp = n => Math.max(0, Math.min(100, Number(n) || 0));
const names = {xgboost:"XGBoost",lightgbm:"LightGBM",random_forest:"Random Forest",shallow_tree:"Shallow Tree",logistic_regression:"Logistic Regression",mlp_tuned:"Tuned MLP",cnn_lstm_blocks_halbouni2022:"CNN-LSTM · Halbouni",tree_cnn_arya2025:"Tree-CNN · Arya",dlnid_fu2022:"DLNID · Fu",cnn_lstm_du2023:"CNN-LSTM · Du",cnn_bilstm_bensaid2023:"CNN-BiLSTM · Ben Said",inception_akgun2022:"Inception · Akgün"};
const modelName = name => names[name] || name || "Experiment worker";
const familyName = name => ({unsw_random:"UNSW · random split",unsw_temporal:"UNSW · time-based split",cic_random:"CIC · random split"}[name] || name || "Evaluation queue");
const number = value => Number(value).toLocaleString("en-IN");
const timeIST = seconds => new Date(seconds * 1000).toLocaleString("en-IN",{timeZone:"Asia/Kolkata",day:"2-digit",month:"short",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:true});
function bar(percent) { return `<div class="progress-line"><div class="progress-fill" style="width:${clamp(percent)}%"></div></div>`; }
function squares(candidates, active) { return `<div class="squares">${Array.from({length:12},(_,i)=>`<span title="Setting ${i+1}: ${candidates.includes(i)?"saved":"not saved"}" class="square ${candidates.includes(i)?"filled":(active&&i===candidates.length?"current":"")}"></span>`).join("")}</div>`; }
function view() {
  const target = ["overview","searches","logs"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
  document.querySelectorAll(".view").forEach(el=>el.hidden=el.id!==target);
  document.querySelectorAll(".nav-item").forEach(el=>el.classList.toggle("selected",el.dataset.view===target));
  $("breadcrumb").textContent={overview:"Overview",searches:"Tuning searches",logs:"Live logs"}[target];
}
function renderPipeline() {
  $("pipeline-list").innerHTML=state.stages.map(s=>{
    const p=s.progress;
    let detail=p?`${number(p.done)} / ${number(p.total)} ${s.unit} saved`:"Progress available when this stage starts";
    let remainder=p?`${number(p.remaining)} remaining`:"";
    if(p?.candidates_total) detail=`${p.done} / ${p.total} searches · ${p.candidates_done}/${p.candidates_total} settings saved`;
    const label={running:"RUNNING",complete:"FINISHED",queued:"QUEUED",failed:"FAILED",stopped:"STOPPED"}[s.status];
    return `<div class="stage ${s.status}"><div class="stage-icon">${s.status==="complete"?"✓":esc(s.id)}</div><div><div class="stage-top"><span class="stage-name">${esc(s.name)}</span><span class="stage-state">${label}</span></div><p class="stage-description">${esc(s.description)}</p>${p?bar(p.percent):""}<div class="stage-numbers"><span>${detail}</span><span>${remainder}</span></div></div></div>`;
  }).join("");
  $("stage-counter").textContent=`${state.stages.filter(s=>s.status==="complete").length} / ${state.stages.length} finished`;
}
function renderWorkers() {
  const workers=state.active;
  $("worker-count").textContent=`${workers.length} worker${workers.length===1?"":"s"}`;
  $("workers-list").innerHTML=workers.length?workers.map(w=>{
    const s=state.searches.concat(state.searches_a2).find(s=>s.model===w.model&&s.family===w.family&&s.status==="running");
    return `<div class="worker"><div class="worker-head"><span class="worker-name">${esc(modelName(w.model)||w.task)}</span><span class="pill mint-pill">${esc(w.priority||"Active")}</span></div><p class="worker-family">${esc(familyName(w.family))}</p>${s?squares(s.candidates,true):""}<div class="worker-meta"><span>PID ${w.pid}</span><span>${w.done!==null?`${w.done}/12 saved · setting ${Math.min(12,w.done+1)} next/in progress`:esc(w.task)}</span></div></div>`;
  }).join(""):`<div class="empty">${state.telemetry.errors.some(e=>e.includes("Worker"))?"Worker details are unavailable. Check GPU use and the live logs.":state.runner_alive?"Between jobs or preparing the next worker. Check the live logs for detail.":"Runner is not active. Saved progress is preserved."}</div>`;
}
function resource(kind,title,value,detail) {
  return `<div class="resource ${kind}"><div class="resource-top"><span>${esc(title)}</span><strong>${value===null||value===undefined?"Unavailable":`${Number(value).toFixed(0)}%`}</strong></div>${bar(value)}<p class="resource-sub">${esc(detail)}</p></div>`;
}
function renderResources() {
  const t=state.telemetry,g=t.gpu,m=t.memory;
  $("gpu-main").innerHTML=g?.percent!==null&&g?.percent!==undefined?`${Math.round(g.percent)}<small>%</small>`:"Unavailable";
  $("gpu-detail").textContent=g?`${g.temperature??"—"}°C · ${(g.used_mb/1024).toFixed(1)} / ${(g.total_mb/1024).toFixed(1)} GB VRAM`:"GPU telemetry is unavailable";
  $("gpu-name").textContent=g?.name||"Live hardware readings";
  $("resource-bars").innerHTML=resource("gpu","GPU compute",g?.percent,g?`${g.watts??"—"} W · ${g.temperature??"—"}°C` : "NVIDIA telemetry unavailable")+
    resource("cpu","CPU",t.cpu_percent,`${t.logical_cpus||"—"} logical CPU threads · machine-wide use`)+
    resource("ram","Memory",m?.percent,m?`${m.used_gb} / ${m.total_gb} GB in use`:"Memory telemetry unavailable");
  $("telemetry-note").textContent=t.errors.length?t.errors.join(" · "):"GPU use varies between training, preprocessing and saving. Unused VRAM does not mean unused compute capacity.";
}
function renderSearches() {
  const stage=$("search-stage").value;
  const rows=(stage==="A"?state.searches:state.searches_a2).filter(s=>(family==="all"||s.family===family)&&(!$("unfinished-only").checked||!s.complete));
  $("search-grid").innerHTML=rows.length?rows.map(s=>`<article class="search-card ${s.status==="running"?"active-search":""}"><div class="search-card-top"><span>${esc(familyName(s.family))}</span><span class="${s.status==="running"?"active-text":""}">${s.complete?"FINISHED":s.status==="running"?"RUNNING":s.done?"PARTIAL":"QUEUED"}</span></div><h2>${esc(modelName(s.model))}</h2><p class="search-family">${stage==="A2"?`${esc(s.protocol)} · seed ${s.seed}`:"12 candidate configurations"}</p>${squares(s.candidates,s.status==="running")}<div class="worker-meta"><span>${s.done} / 12 saved</span><span>${s.complete?`Selected setting ${s.selected+1}`:`${12-s.done} remaining`}</span></div></article>`).join(""):'<div class="empty">No searches match these filters.</div>';
}
function renderLogs() {
  const source=$("log-source"), current=source.value;
  source.innerHTML=state.logs.map(l=>`<option value="${esc(l.id)}">${esc(l.name)}</option>`).join("");
  if(state.logs.some(l=>l.id===current)) source.value=current;
  let text=state.logs.find(l=>l.id===source.value)?.text||"No output has been written yet.";
  if($("hide-warnings").checked) text=text.split("\n").filter(line=>!line.includes("LGBMDeprecationWarning")&&!line.includes("eval_set = _validate_eval_set_Xy")).join("\n");
  const pre=$("log-output"), nearEnd=pre.scrollHeight-pre.scrollTop-pre.clientHeight<80;
  pre.textContent=text.trim();
  if(nearEnd) pre.scrollTop=pre.scrollHeight;
  $("failure-list").innerHTML=state.errors.map(e=>`<div class="failure">Latest recorded job error: ${esc(e.protocol)} / ${esc(e.model)} / seed ${e.seed}<br>${esc(e.status)}</div>`).join("");
}
function render() {
  const a=state.stages.find(s=>s.id==="A"), eta=state.eta_a;
  $("search-count").textContent=`${a?.progress.done??0}/29`;
  $("current-stage").textContent=state.current?`Stage ${state.current}`:state.stages.every(s=>s.status==="complete")?"Finished":"Idle";
  $("current-detail").textContent=state.runner_alive?(state.stages.find(s=>s.id===state.current)?.name||"Waiting for queued work"):"Runner not active · progress saved";
  $("finished-searches").innerHTML=`${a?.progress.done??0}<small> / ${a?.progress.total??29}</small>`;
  $("search-detail").textContent=`${a?.progress.candidates_done??0} settings saved · ${a?.progress.remaining??29} searches remaining`;
  $("eta").innerHTML=eta?(eta.confidence==="complete"?"Finished":`${Math.ceil(eta.low_hours)}–${Math.ceil(eta.high_hours)}<small> h</small>`):"Not enough data";
  $("eta-detail").textContent=eta?.confidence==="complete"?"All primary tuning searches completed":state.runner_alive?"Provisional · active computing time":"After resuming · active computing time";
  $("estimate-explanation").textContent=(eta?.note||"More completed candidates are needed for a Stage A estimate.")+" Stages B and C do not have a reliable measured ETA yet. Search counts are not a time-weighted overall completion percentage.";
  $("deadline").textContent=state.deadline||"Not configured";
  const notes=[];
  if(state.stop_requested) notes.push("A stop has been requested: the runner will exit after its current stage.");
  if(!state.runner_alive) notes.push("The experiment runner is not active. This page continues to show saved results.");
  if(state.errors.length) notes.push(`${state.errors.length} latest job attempt(s) have errors; see Live logs.`);
  $("warnings").hidden=!notes.length;$("warnings").textContent=notes.join(" ");
  renderPipeline();renderWorkers();renderResources();renderSearches();renderLogs();
  $("updated").textContent=`Snapshot: ${timeIST(state.generated_at)} IST`;
  $("connection").textContent="Live · every 5s";$("connection").classList.remove("off");$("offline").hidden=true;
}
async function refresh() {
  if(busy)return;busy=true;$("refresh").disabled=true;
  try {
    const response=await fetch("/api/status",{cache:"no-store",signal:AbortSignal.timeout(20000)});
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const data=await response.json();if(data.app!=="nids-progress")throw new Error("Unexpected server");
    state=data;lastSuccess=Date.now();render();
  } catch(error) {
    $("connection").textContent="Disconnected";$("connection").classList.add("off");$("offline").hidden=false;
    $("updated").textContent=lastSuccess?`Last successful update: ${new Date(lastSuccess).toLocaleTimeString("en-IN")} · data may be stale`:"No live snapshot available";
  } finally {busy=false;$("refresh").disabled=false;}
}
$("refresh").addEventListener("click",refresh);
$("search-stage").addEventListener("change",()=>state&&renderSearches());
$("unfinished-only").addEventListener("change",()=>state&&renderSearches());
$("log-source").addEventListener("change",()=>state&&renderLogs());
$("hide-warnings").addEventListener("change",()=>state&&renderLogs());
document.querySelectorAll("[data-family]").forEach(button=>button.addEventListener("click",()=>{family=button.dataset.family;document.querySelectorAll("[data-family]").forEach(b=>b.classList.toggle("active",b===button));if(state)renderSearches();}));
$("copy-log").addEventListener("click",async()=>{try{await navigator.clipboard.writeText($("log-output").textContent);$("copy-log").textContent="Copied";}catch{$("copy-log").textContent="Select and copy the log";}setTimeout(()=>$("copy-log").textContent="Copy visible log",2500);});
addEventListener("hashchange",view);view();refresh();setInterval(refresh,5000);
function clock(){ $("clock").textContent=new Date().toLocaleTimeString("en-IN",{timeZone:"Asia/Kolkata",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:true}); }clock();setInterval(clock,1000);

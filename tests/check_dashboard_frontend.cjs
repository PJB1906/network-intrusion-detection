// Exercise the actual browser script's rendering and controls without a browser or dependencies.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
class Element {
  constructor(id) { this.id=id; this.listeners={}; this.checked=false; this.hidden=false; this.value=""; this.textContent=""; this.dataset={}; this.scrollHeight=100; this.clientHeight=100; this.scrollTop=0; this.classes=new Set(); this.classList={add:x=>this.classes.add(x),remove:x=>this.classes.delete(x),toggle:(x,on)=>on?this.classes.add(x):this.classes.delete(x)}; }
  set innerHTML(value) { this.html=value; if(this.id==="log-source") this.value=value.match(/value="([^"]+)"/)?.[1]||""; }
  get innerHTML() { return this.html||""; }
  addEventListener(name,fn) { this.listeners[name]=fn; }
  fire(name) { return this.listeners[name]?.(); }
}
async function main(){
  const response=await fetch("http://127.0.0.1:8765/api/status");
  assert.equal(response.status,200);
  const snapshot=await response.json();
  const elements=new Map();
  const get=id=>{if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);};
  get("search-stage").value="A";get("hide-warnings").checked=true;
  const nav=["overview","searches","logs"].map(id=>{const e=new Element(id);e.dataset.view=id;return e;});
  const views=nav.map(n=>new Element(n.id));
  const filters=["all","unsw_random","unsw_temporal","cic_random"].map(id=>{const e=new Element(id);e.dataset.family=id;return e;});
  const events={}, intervals=[];
  let networkUp=true;
  const context={document:{getElementById:get,querySelectorAll:selector=>selector===".view"?views:selector===".nav-item"?nav:filters},
    location:{hash:""},navigator:{clipboard:{writeText:async()=>{}}},AbortSignal,
    fetch:async()=>{if(!networkUp)throw new Error("offline");return {ok:true,json:async()=>structuredClone(snapshot)};},
    addEventListener:(name,fn)=>events[name]=fn,setInterval:(fn,delay)=>{intervals.push({fn,delay});return intervals.length;},setTimeout:()=>0,console};
  vm.createContext(context);
  vm.runInContext(fs.readFileSync("dashboard/app.js","utf8"),context);
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(get("pipeline-list").innerHTML,/1,465/);
  assert.match(get("pipeline-list").innerHTML,/280/);
  assert.ok(get("finished-searches").innerHTML.startsWith(`${snapshot.searches.filter(s=>s.complete).length}<small>`));
  assert.match(get("workers-list").innerHTML,/PID/);
  assert.equal(get("offline").hidden,true);
  assert.equal((get("search-grid").innerHTML.match(/<article class="search-card/g)||[]).length,29);
  filters[3].fire("click");
  assert.equal((get("search-grid").innerHTML.match(/<article class="search-card/g)||[]).length,5);
  get("unfinished-only").checked=true;get("unfinished-only").fire("change");
  assert.match(get("search-grid").innerHTML,/No searches/);
  get("unfinished-only").checked=false;get("search-stage").value="A2";get("search-stage").fire("change");filters[0].fire("click");
  assert.equal((get("search-grid").innerHTML.match(/<article class="search-card/g)||[]).length,22);
  context.location.hash="#logs";events.hashchange();
  assert.equal(views.find(e=>e.id==="logs").hidden,false);
  get("log-source").value="gpu2";get("log-source").fire("change");
  assert.ok(get("log-output").textContent.length>0);
  networkUp=false;await get("refresh").fire("click");
  assert.equal(get("offline").hidden,false);
  networkUp=true;await get("refresh").fire("click");
  assert.equal(get("offline").hidden,true);
  assert.ok(intervals.some(i=>i.delay===5000));
  console.log("Frontend checks passed: live rendering, dataset filters, unfinished filter, A2, log selection, disconnection/recovery, auto-refresh.");
}
main().catch(error=>{console.error(error);process.exitCode=1;});

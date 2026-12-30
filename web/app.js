const CASES = [
  {id:"battery-nearest",description:"Nearest robot is low on charge; choose a feasible bidder.",robots:[{id:"R1",distance:1,battery:12},{id:"R2",distance:3,battery:78},{id:"R3",distance:5,battery:90}],energy:24,blocked:[]},
  {id:"blocked-shortcut",description:"The shortest route is blocked; prefer a capable robot with an open route.",robots:[{id:"R1",distance:2,battery:84},{id:"R2",distance:4,battery:70},{id:"R3",distance:3,battery:55}],energy:18,blocked:["R1"]},
  {id:"balanced-load",description:"Two robots are feasible; avoid overloading the robot with more assigned work.",robots:[{id:"R1",distance:2,battery:82,load:3},{id:"R2",distance:3,battery:76,load:0},{id:"R3",distance:1,battery:65,load:2}],energy:20,blocked:[]},
  {id:"urgent-order",description:"An urgent order is near; the nearest robot cannot finish safely.",robots:[{id:"R1",distance:1,battery:25},{id:"R2",distance:2,battery:88},{id:"R3",distance:4,battery:68}],energy:30,blocked:[]},
  {id:"detour-choice",description:"One robot faces a blocked aisle; compare detour and battery feasibility.",robots:[{id:"R1",distance:2,battery:67,blocked:true},{id:"R2",distance:4,battery:72},{id:"R3",distance:5,battery:90}],energy:28,blocked:[]},
  {id:"maintenance",description:"A robot is marked unavailable; choose among the remaining safe candidates.",robots:[{id:"R1",distance:1,battery:92,broken:true},{id:"R2",distance:3,battery:61},{id:"R3",distance:4,battery:81}],energy:22,blocked:[]}
];
const METHOD_NAMES = {"zero-shot":"Zero-Shot","input-output":"Input-Output","cot":"Chain of Thought","few-shot":"Few-Shot CoT","self-consistency":"Self-Consistency","tree-of-thought":"Tree of Thought","react":"ReAct","react-reflection":"ReAct + Reflection"};
const METHOD_REASONS = {"zero-shot":"An instruction-only baseline with no example or requested intermediate trace.","input-output":"Constrain this decision to an answer-only JSON response.","cot":"Request concise numbered decision factors before the final choice.","few-shot":"Apply a worked battery-feasibility example to this allocation.","self-consistency":"Sample five independent answers and use their majority vote.","tree-of-thought":"Score four candidate branches, expand the best two, then select and justify.","react":"Use executed inspection/comparison tools and carry their observations forward, up to eight steps.","react-reflection":"Combine executed tools with environment feedback, then revise and store a lesson."};
const DEFAULT_MODEL_ID = "openai/gpt-oss-20b";
const state = {
  robots:[{id:"R1",battery:24,load:0,status:"Idle",pos:[1,1],knownBlocked:[]},{id:"R2",battery:86,load:0,status:"Idle",pos:[6,2],knownBlocked:[]},{id:"R3",battery:73,load:0,status:"Idle",pos:[10,6],knownBlocked:[]}],
  orders:4,completed:0,tick:0,shortMemory:[],lessons:[],messages:[],running:false,latestCase:CASES[0],lastResults:[],keyConfigured:false
};
const $ = id => document.getElementById(id);
let toastTimer;

function toast(text, error=false) {
  const el=$("toast"); el.textContent=text; el.classList.toggle("error",error); el.classList.add("show");
  clearTimeout(toastTimer); toastTimer=setTimeout(()=>el.classList.remove("show"),4200);
}
async function api(path, body) {
  const response=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  let data;
  try { data=await response.json(); } catch { throw new Error("The local server returned an invalid response."); }
  if(!response.ok) throw new Error(data.error||`Request failed (${response.status}).`);
  return data;
}
function setConnection(connected,text,configured=false) {
  $("connectionDot").parentElement.classList.toggle("connected",connected);
  $("connectionDot").parentElement.classList.toggle("configured",configured);
  $("connectionText").textContent=text;
}
async function refreshStatus() {
  try {
    const status=await fetch("/api/status").then(r=>r.json());
    state.keyConfigured=Boolean(status.keyConfigured);
    if(window.syncDispatchControls)syncDispatchControls();
    state.lessons=status.lessons||[]; renderMemory();
    const model=status.configuredModel||DEFAULT_MODEL_ID;
    if(!$("labModel").value)$("labModel").value=model;
    if(!$("benchmarkModel").value)$("benchmarkModel").value=model;
    if(status.keyConfigured) {
      $("askModel").disabled=false;$("runReasoning").disabled=false;$("runBenchmark").disabled=false;
      setConnection(false,status.configuredModel?"Key + model loaded · not tested":"Key loaded · enter model ID",true);
      return true;
    } else {
      setConnection(false,"Groq key required");$("askModel").disabled=true;$("runReasoning").disabled=true;$("runBenchmark").disabled=true;
      return false;
    }
  } catch {
    state.keyConfigured=false;
    $("askModel").disabled=true;$("runReasoning").disabled=true;$("runBenchmark").disabled=true;
    setConnection(false,"Local server unavailable");
    return false;
  }
}
function makeWarehouse() {
  const root=$("warehouse");root.innerHTML="";
  for(let r=0;r<8;r++)for(let c=0;c<12;c++) {
    const cell=document.createElement("div");cell.className="cell";
    const shelfCol=[3,7,10].includes(c), shelfRow=[1,2,5,6].includes(r);
    if(shelfCol&&shelfRow)cell.classList.add("shelf");else cell.classList.add("aisle");
    cell.dataset.pos=`${c},${r}`;root.append(cell);
  }
  drawWarehouse();
}
function cellAt(x,y){return document.querySelector(`.cell[data-pos="${x},${y}"]`);}
function drawWarehouse(blockedPositions=[],hiddenPositions=[],targets=null) {
  document.querySelectorAll(".cell").forEach(cell=>cell.classList.remove("robot","r2","r3","order","blocked","path","hidden-hazard"));
  blockedPositions.forEach(([x,y])=>cellAt(x,y)?.classList.add("blocked"));
  hiddenPositions.forEach(([x,y])=>cellAt(x,y)?.classList.add("hidden-hazard"));
  (targets||[[5,3],[8,6],[1,6],[10,3]]).forEach(pos=>cellAt(...pos)?.classList.add("order"));
  state.robots.forEach(robot=>{const cell=cellAt(...robot.pos);if(cell){cell.classList.add("robot");if(robot.id!=="R1")cell.classList.add(robot.id.toLowerCase());cell.dataset.robot=robot.id;}});
}
function renderRobots() {
  $("robotCards").innerHTML=state.robots.map(robot=>{
    const low=robot.battery<30,broken=["Broken","Out of service"].includes(robot.status),tone=broken?"broken":low?"low":"";
    const fill=robot.battery<15?"critical":robot.battery<35?"low":"";
    return `<article class="robot-card"><div class="robot-top"><div class="robot-id"><span class="robot-avatar ${robot.id.toLowerCase()}">◈</span>${robot.id}</div><span class="robot-state ${tone}">${robot.status.toUpperCase()}</span></div><div class="battery-label"><span>BATTERY</span><b>${robot.battery}%</b></div><div class="battery-track"><div class="battery-fill ${fill}" style="width:${robot.battery}%"></div></div><div class="robot-meta"><span>Load ${robot.load} · sensor radius 2</span><span>${robot.knownBlocked.length} hazards known</span></div></article>`;
  }).join("");
}
function updateStats() {
  $("openOrders").textContent=String(state.orders).padStart(2,"0");
  $("completedOrders").textContent=String(state.completed).padStart(2,"0");
  $("tickCount").textContent=String(state.tick).padStart(2,"0");
  $("orderCaption").textContent=state.orders?`${state.orders} awaiting fulfilment`:"All orders completed";
}
function renderMemory() {
  const short=state.shortMemory.slice(-5).reverse(), episodes=state.lessons.slice(-5).reverse();
  $("shortMemory").innerHTML=short.length?short.map(item=>`<div class="memory-item">${escapeHtml(item)}</div>`).join():'<span class="muted">Recent observations appear here.</span>';
  $("episodeMemory").innerHTML=episodes.length?episodes.map(item=>`<div class="memory-item">${escapeHtml(typeof item==="string"?item:item.lesson)}</div>`).join():'<span class="muted">Reflections saved as lessons appear here.</span>';
}
function escapeHtml(text){return String(text).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function addMemory(text) {state.shortMemory.push(text);state.shortMemory=state.shortMemory.slice(-20);renderMemory();}
function logEvent(type,message) {api("/api/log-event",{type,message}).catch(()=>{});}
function addMessage(sender,type,message,kind="",writeLog=true) {
  const timestamp=new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit",second:"2-digit"});
  state.messages.push({sender,type,message,timestamp,kind});state.messages=state.messages.slice(-60);
  state.shortMemory.push(`${sender} ${type}: ${message}`);state.shortMemory=state.shortMemory.slice(-20);renderMemory();
  $("messageFeed").innerHTML=state.messages.map(item=>`<div class="message ${item.kind}"><span class="message-type">${escapeHtml(item.type)}</span><div class="message-body"><b>${escapeHtml(item.sender)}</b> ${escapeHtml(item.message)}<span class="message-meta">${item.timestamp} · ${escapeHtml(item.type)}</span></div></div>`).join("");
  $("messageFeed").scrollTop=$("messageFeed").scrollHeight;if(writeLog)logEvent("agent-message",`${sender}: ${message}`);
}
function delay(ms){return new Promise(resolve=>setTimeout(resolve,ms));}
function resetDemo() {
  state.robots=[{id:"R1",battery:24,load:0,status:"Idle",pos:[1,1],knownBlocked:[]},{id:"R2",battery:86,load:0,status:"Idle",pos:[6,2],knownBlocked:[]},{id:"R3",battery:73,load:0,status:"Idle",pos:[10,6],knownBlocked:[]}];
  state.orders=4;state.completed=0;state.tick=0;state.shortMemory=[];state.messages=[];state.running=false;state.latestCase=CASES[0];
  $("messageFeed").innerHTML='<div class="empty-state">Start the guided demo to watch agents coordinate.</div>';
  $("decisionMethod").textContent="AUTO";$("decisionWhy").textContent="Auto selects a reasoning strategy from the decision context. Run the demo or ask Groq to create a live model-backed decision trace.";
  $("modelResult").classList.add("hidden");$("floorStatus").textContent="Awaiting scenario";
  drawWarehouse();renderRobots();updateStats();renderMemory();$("runDemo").disabled=false;
}
async function runDemo() {
  if(state.running)return;state.running=true;$("runDemo").disabled=true;
  resetDemo();state.running=true;$("runDemo").disabled=true;
  try {
    const result=await fetch("/api/demo?session="+encodeURIComponent($("demoSession").value)).then(async response=>{
      const data=await response.json();if(!response.ok)throw new Error(data.error||"Guided simulation failed.");return data;
    });
    for(const event of result.events) {
      state.tick=event.tick;
      state.robots=event.robots.map(robot=>({id:robot.id,battery:robot.battery,load:robot.load,status:robot.status,pos:robot.position,knownBlocked:robot.knownBlocked.map(cell=>cell.join(","))}));
      if(event.type==="REFLECT") {
        $("decisionMethod").textContent="REFLECTION";
        $("decisionWhy").textContent="The Monitor feedback criticised nearest-only allocation. The Manager updated its strategy and persisted the battery-reserve lesson.";
      }
      addMessage(event.sender,event.type,event.message,event.kind,false);
      drawWarehouse(event.blocked);
      renderRobots();updateStats();
      $("floorStatus").textContent=event.blocked.length?"Hazard shared · robots replanning":"Agent loop running · observe · communicate · decide";
      await delay(260);
    }
    state.robots=result.robots.map(robot=>({id:robot.id,battery:robot.battery,load:robot.load,status:robot.status,pos:robot.position,knownBlocked:robot.knownBlocked.map(cell=>cell.join(","))}));
    state.completed=result.completed;state.orders=result.openOrders;state.tick=result.ticks;state.latestCase=CASES[1];
    await refreshStatus();
    $("floorStatus").textContent="Demo complete · " + result.stopReason;
    $("decisionMethod").textContent="REFLECTION";
    $("decisionWhy").textContent=result.session==="continue"?"The Manager loaded the stored lesson at session start, so it chose the battery-aware policy from the first order. R2's observation then changed R3's route via the blackboard.":"The Manager failed once, reflected, stored the lesson in lessons.json and reloaded its policy from it. R2's radius-limited observation then entered shared memory and changed R3's route and assignment.";
    drawWarehouse(result.blackboard.map(item=>item.cell));renderRobots();updateStats();renderMemory();
  } catch(error) {toast(error.message,true);}
  finally {state.running=false;$("runDemo").disabled=false;}
}
function populateCases() {
  const options=CASES.map(test=>`<option value="${test.id}">${test.id} — ${test.description}</option>`).join("");
  $("labCase").innerHTML=options;
  $("caseList").innerHTML=CASES.map(test=>`<article class="case-card"><b>${escapeHtml(test.id)}</b><p>${escapeHtml(test.description)}<br>Energy ${test.energy} · ${test.robots.length} candidates${test.blocked.length?` · Blocked: ${escapeHtml(test.blocked.join(", "))}`:""}</p></article>`).join("");
}
function autoMethod(test) {
  const remembered=state.shortMemory.some(item=>item.toLowerCase().includes("blocked"))||state.lessons.length>0;
  if(remembered)return {method:"react-reflection",why:"Auto selected ReAct + Reflection because recent hazard memory or a saved lesson is relevant."};
  if(test.robots.some(robot=>robot.broken)||test.blocked.length)return {method:"tree-of-thought",why:"Auto selected Tree of Thought because the case includes a hard constraint or blocked route."};
  return {method:"few-shot",why:"Auto selected Few-Shot CoT for a routine allocation with a battery-feasibility example."};
}
function selectedMethod() {
  const raw=$("reasoningSelect").value;
  if(raw!=="auto")return {method:raw,why:`Manual choice: ${METHOD_REASONS[raw]}`};
  return autoMethod(state.latestCase||CASES[0]);
}
function syncReasoning() {
  const chosen=selectedMethod();$("decisionMethod").textContent=METHOD_NAMES[chosen.method].toUpperCase();
  $("decisionWhy").textContent=chosen.why;
}
function fillResult(target,result,methodWhy) {
  const correct=result.correct;
  const raw=result.raw&&result.raw.length?`<details class="raw-output"><summary>Raw model responses (${result.raw.length} live call(s))</summary>${result.raw.map((text,index)=>`<pre><b>Call ${index+1}</b>\n${escapeHtml(text)}</pre>`).join("")}</details>`:"";
  target.innerHTML=`<div class="decision-why"><b>Reasoning type: ${escapeHtml(result.methodName)}.</b> Why: ${escapeHtml(methodWhy)}</div><div class="result-summary"><div class="result-metric"><span>MODEL CHOICE</span><b>${escapeHtml(result.choice)}</b></div><div class="result-metric"><span>HELD-OUT SCORE</span><b class="${correct?"correct":"incorrect"}">${correct?"CORRECT":"INCORRECT"}</b></div><div class="result-metric"><span>API CALLS</span><b>${result.calls}</b></div><div class="result-metric"><span>TOKENS REPORTED</span><b>${result.tokens}</b></div></div><div class="output-json">${escapeHtml(JSON.stringify(result.details,null,2))}</div>${raw}${result.error?`<div class="benchmark-warning">Unusable output counted as incorrect: ${escapeHtml(result.error)}</div>`:""}${result.reflectionRounds?`<p class="form-hint">Reflection: first decision ${escapeHtml(result.initialChoice)} (${result.initialCorrect?"correct":"incorrect"}) → revised to ${escapeHtml(result.choice)} after ${result.reflectionRounds} environment feedback round(s).</p>`:""}<p class="form-hint" style="margin-top:9px">Solver choice: ${escapeHtml(result.expected)} (computed after inference, never included in the prompt). ${result.timeSeconds}s · ${result.steps} steps.</p>`;
}
async function runLiveDecision(fromOps=false) {
  const test=fromOps?state.latestCase:CASES.find(item=>item.id===$("labCase").value)||CASES[0];
  const chosen=fromOps?selectedMethod():{method:$("labMethod").value,why:`Manual choice: ${METHOD_REASONS[$("labMethod").value]}`};
  const model=$("labModel").value.trim();
  if(!state.keyConfigured){toast("Add a Groq API key in Settings or the project .env file.",true);$("settingsDialog").showModal();return;}
  if(!model){toast("Enter a Groq model ID above. Check Groq Console for model IDs enabled for your account.",true);$("labModel").focus();return;}
  if(fromOps){$("decisionMethod").textContent=METHOD_NAMES[chosen.method].toUpperCase();$("decisionWhy").textContent=chosen.why;$("modelResult").classList.remove("hidden");$("modelResult").textContent="Waiting for live Groq response…";$("askModel").disabled=true;}
  else {$("labRunStatus").textContent="RUNNING";$("runReasoning").disabled=true;$("labOutput").innerHTML='<div class="empty-state">Waiting for the live model response…</div>';}
  try {
    const feedback=state.shortMemory.find(item=>item.toLowerCase().includes("failed"))||"";
    const result=await api("/api/reason",{method:chosen.method,model,case:test,memory:{shortTerm:state.shortMemory.slice(-5),episodic:state.lessons.slice(-3)},feedback});
    if(fromOps) {
      $("modelResult").textContent=`Live ${METHOD_NAMES[chosen.method]} result: ${result.choice} · ${result.calls} API call(s) · ${result.tokens} tokens.`;
      addMessage("Manager","LLM DECISION",`${METHOD_NAMES[chosen.method]} selected ${result.choice}: ${result.reason||"No explanation returned."}`);
      addMemory(`Model-backed ${METHOD_NAMES[chosen.method]} decision for ${test.id}: ${result.choice}.`);
    } else fillResult($("labOutput"),result,chosen.why);
    if(result.lesson){state.lessons.push({lesson:result.lesson,source:"live model reflection"});renderMemory();}
    $("labRunStatus").textContent="COMPLETE";
    state.lastResults.push(result);state.lastResults=state.lastResults.slice(-40);
  } catch(error) {
    if(fromOps){$("modelResult").textContent=`Live inference failed: ${error.message}`;toast(error.message,true);}
    else { $("labRunStatus").textContent="ERROR";$("labOutput").innerHTML=`<div class="benchmark-warning">${escapeHtml(error.message)}</div>`;}
  } finally {if(fromOps)$("askModel").disabled=!state.keyConfigured;else $("runReasoning").disabled=!state.keyConfigured;}
}
function aggregate(results) {
  const grouped={};results.forEach(row=>(grouped[row.method] ||= []).push(row));
  return Object.entries(grouped).map(([method,rows])=>{
    const byCase={};rows.forEach(row=>(byCase[row.caseId] ||= []).push(row));
    const consistency=Object.values(byCase).filter(group=>group.every(row=>row.consistent)&&new Set(group.map(row=>row.choice)).size===1).length/Math.max(1,Object.keys(byCase).length)*100;
    const avg=key=>rows.reduce((sum,row)=>sum+Number(row[key]||0),0)/rows.length;
    return {method,name:METHOD_NAMES[method],correct:rows.filter(row=>row.correct).length/rows.length*100,consistency,time:avg("timeSeconds"),steps:avg("steps"),calls:avg("calls"),tokens:avg("tokens"),n:rows.length};
  });
}
function renderBenchmark(results) {
  const rows=aggregate(results);
  $("chartArea").innerHTML=rows.map(row=>`<div class="chart-row"><span class="chart-name">${escapeHtml(row.name)}</span><div class="bar-track" aria-label="${row.correct.toFixed(1)} percent correct"><div class="bar-fill" style="width:${Math.max(0,Math.min(100,row.correct))}%"></div></div><span class="bar-value">${row.correct.toFixed(1)}%</span></div>`).join("");
  $("resultsTable").innerHTML=rows.map(row=>`<tr><td>${escapeHtml(row.name)}</td><td>${row.correct.toFixed(1)}%</td><td>${row.consistency.toFixed(1)}%</td><td>${row.time.toFixed(2)} s</td><td>${row.steps.toFixed(2)}</td><td>${row.calls.toFixed(2)}</td><td>${row.tokens.toFixed(1)}</td><td>${row.n}</td></tr>`).join("");
  $("caseResultsTable").innerHTML=results.map(row=>`<tr><td>${escapeHtml(row.caseId)}</td><td>${escapeHtml(row.methodName)}</td><td>${escapeHtml(row.methodRationale)}</td><td>${row.repeat||1}</td><td>${escapeHtml(row.choice)}</td><td>${escapeHtml(row.expected)}</td><td>${row.correct?"Yes":"No"}</td><td>${row.timeSeconds.toFixed(3)} s</td><td>${row.steps}</td><td>${row.calls}</td><td>${row.tokens}</td></tr>`).join("");
  $("benchmarkStatus").textContent=`${results.length} LIVE RESULTS`;
}
let benchTimer=null;
function showBenchmark(snapshot) {
  const rows=snapshot.results||[];state.lastResults=rows;
  if(rows.length){renderBenchmark(rows);$("downloadReport").disabled=!snapshot.reportAvailable;}
  const pct=snapshot.total?Math.round(snapshot.done/snapshot.total*100):0;
  const resumed=snapshot.resumed?` (${snapshot.resumed} resumed from earlier sessions)`:"";
  $("benchmarkProgress").textContent=snapshot.running?`Running ${snapshot.done} of ${snapshot.total} (${pct}%)${resumed}. Now: ${snapshot.current}. Per-minute limits pause the run automatically.`:(snapshot.finished?`Stopped at ${snapshot.done} of ${snapshot.total} runs${resumed}. Click Run comparison again with the same model and repeats to resume; finished runs are never repeated.`:(snapshot.savedRuns?`${snapshot.savedRuns} saved run(s) on disk will be reused when you run the same model again.`:""));
  $("benchmarkStatus").textContent=snapshot.running?`RUNNING ${pct}%`:`${rows.length} LIVE RESULTS`;
}
async function pollBenchmark() {
  try {
    const snapshot=await fetch("/api/compare/status").then(r=>r.json());
    showBenchmark(snapshot);
    if(snapshot.running){benchTimer=setTimeout(pollBenchmark,2500);return;}
    benchTimer=null;$("runBenchmark").disabled=!state.keyConfigured;$("stopBenchmark").disabled=true;
    if(snapshot.error)toast(`${snapshot.error} Completed ${snapshot.results.length} of ${snapshot.total} requested results.`,true);
    else if(snapshot.finished&&snapshot.done>=snapshot.total)toast(`Completed ${snapshot.results.length} measured results from 6 cases × 8 methods × ${snapshot.repeats} repeat(s).`);
  } catch(error) {benchTimer=setTimeout(pollBenchmark,5000);}
}
async function runBenchmark() {
  const model=$("benchmarkModel").value.trim(),repeats=Number($("repeatCount").value);
  if(!state.keyConfigured){toast("Add a Groq API key in Settings or the project .env file.",true);$("settingsDialog").showModal();return;}
  if(!model){toast("Enter a Groq model ID. Check Groq Console for model IDs enabled for your account.",true);$("benchmarkModel").focus();return;}
  $("runBenchmark").disabled=true;$("stopBenchmark").disabled=false;$("downloadReport").disabled=true;$("benchmarkStatus").textContent="STARTING";
  $("chartArea").innerHTML='<div class="empty-state">Calling Groq sequentially in the background. Free-tier rate limits (about 10 requests per minute) make this slow; progress appears above and results fill in as they complete.</div>';
  $("resultsTable").innerHTML='<tr><td class="muted" colspan="8">Benchmark in progress…</td></tr>';
  try {await api("/api/compare",{model,repeats});pollBenchmark();}
  catch(error) {
    $("benchmarkStatus").textContent="ERROR";$("chartArea").innerHTML=`<div class="benchmark-warning">${escapeHtml(error.message)}</div>`;toast(error.message,true);
    $("runBenchmark").disabled=!state.keyConfigured;$("stopBenchmark").disabled=true;
  }
}
async function clearBenchmark() {
  if(!confirm("Delete all saved benchmark measurements? The next run starts from zero."))return;
  try {await api("/api/benchmark/clear",{});state.lastResults=[];$("downloadReport").disabled=true;$("benchmarkStatus").textContent="NO RUN YET";$("chartArea").innerHTML='<div class="empty-state">Saved measurements deleted.</div>';$("resultsTable").innerHTML='<tr><td class="muted" colspan="8">No results yet.</td></tr>';$("benchmarkProgress").textContent="";toast("Saved benchmark measurements deleted.");}
  catch(error){toast(error.message,true);}
}
async function stopBenchmark() {
  $("stopBenchmark").disabled=true;
  try {await api("/api/compare/stop",{});toast("Stopping after the current model call. Completed results are kept.");} catch(error){toast(error.message,true);}
}
async function downloadReport() {
  try {
    const data=await fetch("/api/report").then(r=>r.json());
    if(!data.html)throw new Error(data.error||"No report is available.");
    const blob=new Blob([data.html],{type:"text/html"}),url=URL.createObjectURL(blob),link=document.createElement("a");
    link.href=url;link.download="warehouse_mas_technical_report.html";link.click();URL.revokeObjectURL(url);
    toast("Report downloaded. Open it and choose Print / Save as PDF.");
  } catch(error){toast(error.message,true);}
}
function setupNavigation() {
  document.querySelectorAll(".nav-item").forEach(button=>button.addEventListener("click",()=>{
    document.querySelectorAll(".nav-item").forEach(item=>item.classList.remove("active"));button.classList.add("active");
    document.querySelectorAll(".view").forEach(view=>view.classList.remove("active"));$("view-"+button.dataset.view).classList.add("active");
    $("pageName").textContent=button.textContent.trim().toUpperCase();
  }));
}
function setupEvents() {
  $("settingsButton").addEventListener("click",()=>$("settingsDialog").showModal());
  $("keyForm").addEventListener("submit",async event=>{
    event.preventDefault();$("keyStatus").textContent="Saving key locally…";
    try {await api("/api/key",{key:$("apiKey").value});$("apiKey").value="";const ready=await refreshStatus();if(!ready)throw new Error("Key was saved locally, but it could not be configured.");$("keyStatus").textContent="Key saved. Enter or confirm the model ID in Reasoning Lab and Benchmark.";toast("Groq key saved. Model IDs are entered manually.");}
    catch(error){$("keyStatus").textContent=error.message;toast(error.message,true);}
  });
  $("runDemo").addEventListener("click",runDemo);$("resetDemo").addEventListener("click",resetDemo);
  $("askModel").addEventListener("click",()=>runLiveDecision(true));$("runReasoning").addEventListener("click",()=>runLiveDecision(false));
  $("runBenchmark").addEventListener("click",runBenchmark);$("stopBenchmark").addEventListener("click",stopBenchmark);$("clearBenchmark").addEventListener("click",clearBenchmark);$("downloadReport").addEventListener("click",downloadReport);
  $("reasoningSelect").addEventListener("change",syncReasoning);
}
fetch("/api/compare/status").then(r=>r.json()).then(snapshot=>{if(snapshot.savedRuns&&!snapshot.running&&!snapshot.results.length)$("benchmarkProgress").textContent=`${snapshot.savedRuns} saved run(s) on disk will be reused when you run the same model again.`;if(snapshot.running||snapshot.results.length){showBenchmark(snapshot);if(snapshot.running){$("runBenchmark").disabled=true;$("stopBenchmark").disabled=false;pollBenchmark();}}}).catch(()=>{});
makeWarehouse();populateCases();renderRobots();updateStats();renderMemory();setupNavigation();setupEvents();syncReasoning();refreshStatus();

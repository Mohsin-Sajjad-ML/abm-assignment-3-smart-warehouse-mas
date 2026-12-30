/* Natural-language task dispatch: operator text -> Manager Agent -> decision transparency.
   Loaded after app.js and reuses its globals ($, api, state, toast, addMessage, drawWarehouse, renderRobots, ...). */
const DISPATCH_EXAMPLES = [
  "Deliver one package to the packing station.",
  "Urgent: take two packages to the outbound gate as fast as possible.",
  "Deliver a package to cold storage, then another one to dock B.",
  "Deliver to the loading dock. The aisle cells (0, 2), (1, 2) and (2, 2) are blocked.",
  "Pick up 3 packages at shelf B and bring them to the returns bay."
];
const dispatchState = {since: 0, timer: null, queue: [], pumping: false, running: false, targets: null, lastResult: null};

function syncDispatchControls() {
  if (!$("dispatchModel").value && $("labModel").value) $("dispatchModel").value = $("labModel").value;
  $("sendTask").disabled = !state.keyConfigured || dispatchState.running;
  document.querySelectorAll("#fleetSetup button,#fleetSetup input").forEach(el => { el.disabled = dispatchState.running; });
}

function applyWorld(snapshot, targets) {
  state.robots = snapshot.robots.map(robot => ({id: robot.id, battery: robot.battery, load: robot.load, status: robot.status, pos: robot.position, knownBlocked: robot.knownBlocked.map(cell => cell.join(","))}));
  drawWarehouse(snapshot.blocked, snapshot.hidden || [], targets || dispatchState.targets);
  renderRobots();
  if (snapshot.lessons) { state.lessons = snapshot.lessons; renderMemory(); }
}

async function refreshWorld() {
  try { applyWorld(await fetch("/api/world").then(r => r.json())); } catch { /* server unavailable: refreshStatus reports it */ }
}

function delay2(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }

async function pumpEvents() {
  if (dispatchState.pumping) return;
  dispatchState.pumping = true;
  while (dispatchState.queue.length) {
    const event = dispatchState.queue.shift();
    state.tick = event.tick;
    state.robots = event.robots.map(robot => ({id: robot.id, battery: robot.battery, load: robot.load, status: robot.status, pos: robot.position, knownBlocked: robot.knownBlocked.map(cell => cell.join(","))}));
    if (event.targets) dispatchState.targets = event.targets;
    drawWarehouse(event.blocked, event.hidden || [], dispatchState.targets);
    renderRobots(); updateStats();
    if (event.type === "MOVE") { await delay2(120); continue; }
    addMessage(event.sender, event.type, event.message, event.kind, false);
    if (event.type === "REFLECT") { $("decisionMethod").textContent = "REFLECTION"; $("decisionWhy").textContent = event.message; }
    $("floorStatus").textContent = `Manager dispatch · ${event.sender} ${event.type.toLowerCase()}`;
    await delay2(240);
  }
  dispatchState.pumping = false;
}

async function waitForPump() { while (dispatchState.pumping || dispatchState.queue.length) await delay2(60); }

async function pollDispatch() {
  try {
    const snap = await fetch(`/api/dispatch/status?since=${dispatchState.since}`).then(r => r.json());
    dispatchState.since = snap.next;
    snap.events.forEach(event => dispatchState.queue.push(event));
    pumpEvents();
    $("dispatchProgress").textContent = snap.running ? `${snap.phase || "working"}…` : "";
    if (snap.running) { dispatchState.timer = setTimeout(pollDispatch, 700); return; }
    await waitForPump();
    finishDispatch(snap);
  } catch (error) { dispatchState.timer = setTimeout(pollDispatch, 2000); }
}

function finishDispatch(snap) {
  dispatchState.running = false; dispatchState.timer = null;
  $("dispatchStatus").textContent = "IDLE"; syncDispatchControls();
  if (snap.result) {
    dispatchState.lastResult = snap.result;
    state.completed += snap.result.jobs.filter(job => job.status === "completed").length;
    updateStats(); applyWorld(snap.result.world);
    renderTransparency(snap.result);
    $("floorStatus").textContent = `Request ${snap.result.status} · policy ${snap.result.policy}`;
    $("decisionMethod").textContent = snap.result.technique.name.toUpperCase();
    $("decisionWhy").textContent = snap.result.technique.why;
    refreshStatus();
    toast(`Request ${snap.result.status}: ${snap.result.totals.calls} Groq call(s), ${snap.result.totals.tokens} tokens.`, snap.result.status === "failed");
  } else if (snap.clarification) {
    renderMessagePanel("The Manager needs clarification", snap.task, snap.clarification);
    toast("The Manager needs clarification.", true);
  } else if (snap.error) {
    renderMessagePanel("The request could not be completed", snap.task, snap.error);
    toast(snap.error, true);
  }
}

function renderMessagePanel(title, task, text) {
  const panel = $("transparencyPanel");
  panel.classList.remove("hidden");
  panel.innerHTML = `<div class="panel-heading"><div><p class="eyebrow">DECISION TRANSPARENCY</p><h2>${escapeHtml(title)}</h2></div></div>
    <div class="t-block"><div class="t-label">YOUR TASK</div><blockquote class="t-quote">${escapeHtml(task)}</blockquote></div>
    <div class="benchmark-warning"><span>!</span><div>${escapeHtml(text)}</div></div>`;
}

async function sendTask() {
  const task = $("dispatchTask").value.trim(), model = ($("dispatchModel").value || "").trim(), method = $("dispatchMethod").value;
  if (!state.keyConfigured) { toast("Add a Groq API key in Settings or the project .env file.", true); $("settingsDialog").showModal(); return; }
  if (task.length < 3) { toast("Describe the task first.", true); $("dispatchTask").focus(); return; }
  if (!model) { toast("Enter a Groq model ID first.", true); $("dispatchModel").focus(); return; }
  dispatchState.running = true; dispatchState.since = 0; dispatchState.queue = []; dispatchState.targets = null;
  $("dispatchStatus").textContent = "MANAGER WORKING"; syncDispatchControls();
  state.messages = []; $("messageFeed").innerHTML = '<div class="empty-state">Manager is working…</div>';
  $("transparencyPanel").classList.add("hidden");
  try {
    await api("/api/dispatch", {task, method, model});
    pollDispatch();
  } catch (error) {
    dispatchState.running = false; $("dispatchStatus").textContent = "IDLE"; syncDispatchControls();
    toast(error.message, true);
  }
}

/* ---------- decision transparency ---------- */
const STATUS_LABEL = {"completed": "Completed", "failed": "Failed", "partial": "Partly completed", "unassigned": "Unassigned (no safe robot)",
  "model-error": "Model output unusable", "blocked-by-constraints": "Refused (violates constraints)"};
function pill(status) { return `<span class="pill ${escapeHtml(status)}">${escapeHtml(STATUS_LABEL[status] || status)}</span>`; }
function cellText(cell) { return cell ? `(${cell[0]}, ${cell[1]})` : "none"; }

function fleetTable(decision, executionRobot) {
  const rows = decision.fleet.map(item => {
    const chosen = item.id === decision.choice;
    const state = `${cellText(item.position)} · battery <b>${item.battery}%</b> · ${escapeHtml(item.status)}<br>${item.routeSafe ? `route ${item.distance} steps${item.detourSteps ? ` (detour +${item.detourSteps})` : ""}` : "<b>no safe route</b>"} · needs ${item.energy} + 15 reserve · load ${item.load}`;
    const check = item.violations.length ? `<span class="bad">✗ ${item.violations.map(escapeHtml).join("; ")}</span>` : '<span class="good">✓ eligible</span>';
    const assess = decision.evaluations[item.id] ? escapeHtml(decision.evaluations[item.id]) : '<span class="muted">not provided by the model</span>';
    const why = chosen ? `<b class="good">SELECTED</b><br>${escapeHtml(decision.reason || "")}` :
      `<b class="bad">Not selected</b><br>${decision.rejected[item.id] ? escapeHtml(decision.rejected[item.id]) : '<span class="muted">the model gave no reason</span>'}`;
    return `<tr class="${chosen ? "chosen" : ""}"><td><b>${item.id}</b></td><td>${state}</td><td>${check}</td><td>${assess}</td><td>${why}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="t-table"><thead><tr><th>Robot</th><th>State the Manager retrieved</th><th>Hard-constraint check</th><th>Model's assessment (Groq)</th><th>Outcome and reason (Groq)</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function attemptHtml(attempt, job) {
  const d = attempt.decision;
  const choice = ["NONE", "ERROR", "INVALID"].includes(d.choice) ? `<b class="bad">${escapeHtml(d.choice)}</b>` : `<b class="good">${escapeHtml(d.choice)}</b>`;
  const retry = d.constraintChecks.length ? `<div class="benchmark-warning"><span>!</span><div>The Manager's constraint check sent the model back ${d.constraintChecks.length} time(s): ${d.constraintChecks.map(c => escapeHtml(`${c.choice}: ${c.feedback}`)).join(" ")}</div></div>` : "";
  const execution = attempt.execution ? (attempt.execution.ok ? `<div class="exec ok">✓ ${escapeHtml(attempt.execution.robot)} executed the task: delivered, battery now ${attempt.execution.battery}%.</div>`
      : `<div class="exec fail">✗ ${escapeHtml(attempt.execution.robot)} could not complete it: ${escapeHtml(attempt.execution.reason)} The Monitor broadcast the failure and the Manager reconsidered.</div>`) : "";
  const lesson = attempt.lesson ? `<div class="lesson-line">Reflection → lesson saved (${escapeHtml(attempt.lesson.source)}, tag ${escapeHtml(attempt.lesson.tag)}): “${escapeHtml(attempt.lesson.text)}” Policy reloaded: <b>${escapeHtml(attempt.lesson.policy)}</b>.</div>` : "";
  const trace = d.trace && d.trace.length ? `<details class="raw-output"><summary>Raw model responses (${d.trace.length})</summary>${d.trace.map((t, i) => `<pre><b>Call ${i + 1}</b>\n${escapeHtml(t)}</pre>`).join("")}</details>` : "";
  return `<div class="attempt"><div class="attempt-head"><b>Attempt ${attempt.attempt}</b>${attempt.feedback ? `<span class="muted"> · reconsidered after: ${escapeHtml(attempt.feedback)}</span>` : ""}</div>
    ${fleetTable(d, attempt.execution && attempt.execution.robot)}${retry}
    <div class="t-line">Selected robot: ${choice} · ${d.calls} API call(s) · ${d.tokens} tokens · ${d.seconds}s</div>${execution}${lesson}${trace}</div>`;
}

function renderTransparency(result) {
  const panel = $("transparencyPanel");
  panel.classList.remove("hidden");
  const a = result.analysis, t = result.technique;
  const jobsHtml = result.jobs.map(record => {
    const job = record.job;
    const final = record.attempts[record.attempts.length - 1].decision;
    const rejections = Object.entries(record.rejections).map(([id, r]) => `<li><b>${id}</b>: ${r.modelReason ? escapeHtml(r.modelReason) : '<span class="muted">the model gave no reason</span>'}${r.violations.length ? ` <span class="bad">[rule check: ${r.violations.map(escapeHtml).join("; ")}]</span>` : ""}</li>`).join("");
    return `<article class="job-card"><div class="job-head"><div><b>${escapeHtml(job.id)}</b> · ${escapeHtml(job.description)}</div>${pill(record.status)}</div>
      <div class="job-meta">${job.pickup ? `pickup ${cellText(job.pickup)} → ` : ""}destination ${cellText(job.destination)} · ${job.packages} package(s) · ${escapeHtml(job.urgency)}</div>
      ${record.attempts.map(attempt => attemptHtml(attempt, job)).join("")}
      <div class="job-final"><div class="t-label">FINAL ASSIGNMENT</div>
        <div class="final-grid"><div><span>Final selected robot</span><b>${record.robot ? escapeHtml(record.robot) : "none"}</b></div><div><span>Final status</span><b>${escapeHtml(STATUS_LABEL[record.status] || record.status)}</b></div><div><span>API calls (this job)</span><b>${record.calls}</b></div><div><span>Tokens (this job)</span><b>${record.tokens}</b></div></div>
        <p><b>Reason for selecting ${record.robot ? escapeHtml(record.robot) : "no robot"}:</b> ${escapeHtml(final.reason || record.reason || "—")}</p>
        ${rejections ? `<p><b>Why the other robots were not selected:</b></p><ul class="reject-list">${rejections}</ul>` : ""}</div></article>`;
  }).join("");
  panel.innerHTML = `<div class="panel-heading"><div><p class="eyebrow">DECISION TRANSPARENCY · EVERY EXPLANATION BELOW IS FROM A LIVE GROQ RESPONSE</p><h2>How the Manager decided</h2></div>${pill(result.status)}</div>
    <div class="t-block"><div class="t-label">1 · YOUR ORIGINAL TASK</div><blockquote class="t-quote">${escapeHtml(result.task)}</blockquote></div>
    <div class="t-block"><div class="t-label">2 · MANAGER AGENT'S ANALYSIS <span class="muted">(Groq · ${a.calls} call · ${a.tokens} tokens)</span></div><p>${escapeHtml(a.analysis || "The model gave no analysis text.")}</p>
      <p class="muted">${result.jobs.length} job(s) · overall urgency ${escapeHtml(a.urgency)}${a.blockedCells.length ? ` · operator-reported blocked cells: ${a.blockedCells.map(cellText).join(", ")}` : ""}</p></div>
    <div class="t-block"><div class="t-label">3 · REASONING TECHNIQUE <span class="tag-mini">${t.mode === "auto" ? "CHOSEN BY MANAGER (AUTO)" : "CHOSEN BY OPERATOR"}</span></div><p><b>${escapeHtml(t.name)}</b></p>
      <p><b>Why:</b> ${escapeHtml(t.why)} <span class="muted">(source: ${escapeHtml(t.whySource)})</span></p></div>
    <div class="t-label" style="margin:14px 0 8px">4 · ROBOT EVALUATION, SELECTION, EXECUTION</div>${jobsHtml}
    <div class="totals-bar"><div><span>Total API calls</span><b>${result.totals.calls}</b></div><div><span>Total tokens</span><b>${result.totals.tokens}</b></div><div><span>Elapsed</span><b>${result.totals.seconds}s</b></div><div><span>Manager policy now</span><b>${escapeHtml(result.policy)}</b></div><div><span>Overall status</span><b>${escapeHtml(STATUS_LABEL[result.status] || result.status)}</b></div></div>
    <p class="form-hint">Model: ${escapeHtml(result.model)}. Hard-constraint checks and robot state are computed by the simulator; assessments, reasons and the technique rationale are the model's own words.</p>`;
  panel.scrollIntoView({behavior: "smooth", block: "nearest"});
}

/* ---------- fleet setup controls ---------- */
function renderFleetSetup() {
  const rows = ["R1", "R2", "R3"].map(id => `<div class="fleet-row"><b>${id}</b><label>Battery % <input type="number" min="0" max="100" value="${(state.robots.find(r => r.id === id) || {}).battery ?? 100}" data-battery="${id}"></label>
    <button class="button button-muted" data-set-battery="${id}">Set</button>
    <label class="check"><input type="checkbox" data-service="${id}"${(state.robots.find(r => r.id === id) || {}).status === "Out of service" ? " checked" : ""}> Out of service</label></div>`).join("");
  $("fleetSetup").innerHTML = `${rows}<div class="fleet-row"><b>Hidden hazard</b><label>x <input type="number" min="0" max="11" value="5" id="hazX"></label><label>y <input type="number" min="0" max="7" value="3" id="hazY"></label>
    <button class="button button-muted" id="addHazard">Add (unknown to robots)</button><button class="button button-muted" id="removeHazard">Remove</button></div>
    <div class="fleet-row"><button class="button button-muted" id="rechargeAll">Recharge all to 100%</button><button class="button button-muted" id="resetFleet">Reset fleet &amp; hazards</button><span class="form-hint">Lessons in lessons.json are kept on reset.</span></div>`;
  $("fleetSetup").querySelectorAll("[data-set-battery]").forEach(btn => btn.addEventListener("click", () => {
    const id = btn.dataset.setBattery, value = Number(document.querySelector(`[data-battery="${id}"]`).value);
    worldCall("/api/world/robot", {id, battery: value});
  }));
  $("fleetSetup").querySelectorAll("[data-service]").forEach(box => box.addEventListener("change", () => worldCall("/api/world/robot", {id: box.dataset.service, status: box.checked ? "Out of service" : "Idle"})));
  $("addHazard").addEventListener("click", () => worldCall("/api/world/hazard", {x: Number($("hazX").value), y: Number($("hazY").value), op: "add"}));
  $("removeHazard").addEventListener("click", () => worldCall("/api/world/hazard", {x: Number($("hazX").value), y: Number($("hazY").value), op: "remove"}));
  $("rechargeAll").addEventListener("click", async () => { for (const id of ["R1", "R2", "R3"]) await worldCall("/api/world/robot", {id, battery: 100}, true); toast("All robots recharged."); });
  $("resetFleet").addEventListener("click", () => worldCall("/api/world/reset", {}));
  syncDispatchControls();
}

async function worldCall(path, body, quiet = false) {
  try { applyWorld(await api(path, body)); renderFleetSetup(); if (!quiet) toast("Fleet updated."); }
  catch (error) { toast(error.message, true); }
}

function setupDispatch() {
  $("dispatchExamples").innerHTML = DISPATCH_EXAMPLES.map(text => `<button type="button" class="chip">${escapeHtml(text)}</button>`).join("");
  $("dispatchExamples").querySelectorAll(".chip").forEach(chip => chip.addEventListener("click", () => { $("dispatchTask").value = chip.textContent; $("dispatchTask").focus(); }));
  $("sendTask").addEventListener("click", sendTask);
  $("dispatchTask").addEventListener("keydown", event => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) sendTask(); });
  refreshWorld().then(renderFleetSetup);
  fetch("/api/dispatch/status?since=0").then(r => r.json()).then(snap => {
    if (snap.running) { dispatchState.running = true; $("dispatchStatus").textContent = "MANAGER WORKING"; syncDispatchControls(); pollDispatch(); }
  }).catch(() => {});
}
setupDispatch();

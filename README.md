# Smart Warehouse Multi-Agent System

**Demo video:** [demo/assignment-3-demo.mp4](demo/assignment-3-demo.mp4) · **Report:** [docs/Assignment_3_Report.pdf](docs/Assignment_3_Report.pdf) · **Portfolio:** [mohsin-sajjad-ml.github.io](https://mohsin-sajjad-ml.github.io/#assignment-3)

A runnable, local-first warehouse MAS for agent-based modeling. The dashboard and simulation use only Python's standard library. Live language-model reasoning and comparisons use the Groq API and require your own Groq API key.

## Run it

1. On Windows, double-click `run.bat`. It finds Python or installs Python 3.13 using `winget`, then starts the app and opens your browser.
2. Alternatively, with Python 3.8 or newer: `python run.py`.
3. Paste your key in the root `.env` file, after `GROQ_API_KEY=`, and save it. The app does not fetch Groq's model list. Enter a model ID manually in **Reasoning Lab** or **Benchmark**, or set `GROQ_MODEL` in `.env` as the default. You can also use **Settings** in the dashboard to save the key locally.
   The default model is `openai/gpt-oss-20b`, a smaller Groq-hosted model than the previous 120B configuration. Model access still depends on your Groq account. See `.env.example` for the format; do not replace your real key with its placeholder.
4. Click **Run guided demo** to see a deterministic agent-system scenario. A Groq key is not needed for this simulation.
5. If Groq returns `403 error code: 1010`, that is Groq's CDN rejecting Python's default User-Agent, not a bad key or model. The app now sends its own User-Agent. Free-tier accounts are limited to about 10 requests per minute per model; the app waits out each 429 and retries (up to 8 times) instead of failing.

The server listens only on `127.0.0.1:8765` by default. Set `WAREHOUSE_HOST` or `WAREHOUSE_PORT` before launch to override it.

## Guided demonstration script

1. Open **Operations** and click **Reset**. The fleet shows three independent robots and four open orders (O-17 to O-20).
2. Choose **Fresh session** and click **Run guided demo**. The Manager starts with no episodic lessons, so its policy is nearest-only. It issues a call for bids on O-17 and assigns the nearest robot, R1, even though R1 declined as unsafe.
3. R1 reports that it cannot safely complete the order. The Monitor broadcasts the failure and the Manager reflects. It writes a battery-feasibility lesson to `lessons.json` and then **reloads its policy from that file** (the policy is derived from stored lessons, not a hard-coded flag).
4. O-17 is bid again, and the battery-aware policy now assigns feasible robot R2.
5. After delivering O-18, R2's radius-2 sensor detects the blocked cell (5, 3), updates its private map and broadcasts it. The Monitor writes it to the shared blackboard. For O-19 and O-20, R3 reads that blackboard entry, plans a detour it never sensed itself, and wins the bids. All four orders finish and the loop stops with "all orders completed".
6. Run the demo again with **Continue (use stored lessons)**. The Manager loads the lesson at session start and avoids the O-17 failure entirely. This is the episodic-memory effect on a later decision.
7. To make an actual LLM decision, save a Groq key, choose a reasoning type in Operations, and click **Ask Groq**. The result panel identifies the method, choice, API calls and tokens. The model receives observations and memory, not the held-out answer.

This guided run intentionally illustrates a deterministic MAS policy, not a purported LLM response. Model-backed outputs are only displayed after a real Groq API response.

## Natural-language task dispatch (Operations)

Type a warehouse task in plain language, for example "Urgent: take two packages to the packing station; the aisle at (5, 3) is blocked", "deliver one package to cold storage, then another to dock B", or "pick up 3 packages at shelf B and bring them to the returns bay". You never choose the robot.

1. **Manager analysis (Groq).** The request goes to the Manager Agent first. One live Groq call turns it into structured jobs (destination, optional pickup, package count, urgency) and extracts operator-reported blocked cells. An unknown place, an empty request or more than four deliveries is returned as a request for clarification, never guessed. Reported blocked cells go on the shared blackboard.
2. **State retrieval.** For every job the Manager asks R1, R2 and R3 to assess it. Each reports location, battery, availability, route length via breadth-first search around the hazards it knows (private map plus blackboard), detour and route energy (2 battery points per step, 2 per package). A call for bids and bid or decline messages are emitted through the existing message system.
3. **Reasoning technique.** Choose Auto or any of the eight techniques. In Auto the same analysis call also chooses a technique from a menu that lists each technique's cost, and explains why in the model's own words. An unsupported suggestion falls back to CoT and says so. The selected technique runs through the existing `reason_for_case` code with an explanation mode, so every robot receives a one-sentence assessment and every rejected robot a reason, all from the Groq response (for Self-Consistency, from the winning sample).
4. **Hard constraints.** Status must be Idle, a route must exist, and battery must be at least route energy plus a 15-point reserve. A choice that breaks a rule is sent back to the model with the environment's feedback (up to twice). A model that keeps choosing an unsafe robot is refused, and nothing is dispatched.
5. **Execution and monitoring.** The chosen robot drives its route step by step, sensing hazards within radius 2, sharing them by broadcast and blackboard and replanning. The Monitor tracks start, midpoint and completion and reports failures.
6. **Failure, reflection, learning.** If a robot cannot finish (no route, or a detour its battery cannot cover), the Monitor broadcasts the failure, the Manager reassesses all robots with the updated hazards and battery, and the model decides again with the failure as feedback (up to 3 attempts per job). The model's lesson is saved to `lessons.json` (the Monitor's factual lesson is stored only if the model gives none), the Manager's policy is rebuilt from the lessons (`battery-aware`, `hazard-aware`), and recent lessons and short-term memory are included in later prompts.
7. **Transparency.** After every decision the page shows the original task, the Manager's analysis, the technique and why, the retrieved state and rule check for each robot next to the model's assessment, the selected robot and reason, the reasons the others were rejected, calls and tokens, the final assignment status, any reconsideration, and the saved lesson.

**Fleet setup** (collapsed panel) sets initial conditions only: battery, out of service, hidden hazards (unknown to robots until sensed or reported), reset. The world persists between tasks, so later tasks see drained batteries and moved robots. Hidden hazards are how you demonstrate a mid-route failure: for example set R1 to 23%, add hidden hazards at (0, 2), (1, 2), (2, 2), put R3 out of service and ask for a delivery to the loading dock.

Each task costs one analysis call plus the technique's calls (CoT 1, Self-Consistency 5, Tree of Thought 7, ReAct about 3-8), so mind your daily Groq quota. The guided demo, Reasoning Lab, Benchmark and report are unchanged, and the report gains a section for the latest dispatch.

## Reasoning and comparison

The Reasoning Lab provides zero-shot, answer-only Input-Output, concise numbered Chain of Thought, Few-Shot CoT, five-sample Self-Consistency, Tree of Thought, ReAct (up to 8 API steps), and ReAct + Reflection. Enter any Groq model ID enabled for your account. ReAct, Tree of Thought, Zero-shot and Input-Output requests use Groq JSON mode (this also stops `openai/gpt-oss-*` models from emitting pseudo tool calls). CoT, Few-Shot and Self-Consistency answer with numbered steps followed by one JSON object; Self-Consistency is therefore CoT sampled five times, then voted. The Operations selector offers **Auto** and manual choice, with a displayed reason for the selected method.

The Benchmark compares all eight methods on six common warehouse cases. Repeats are selectable from 1 to 3. All results, charts and technical-report metrics are computed from completed live model responses:

- **Correctness:** exact match to the server-side deterministic feasible-choice solver. The solver's result is not included in prompts; it is calculated after inference for scoring.
- **Consistency:** agreement of samples within a case and repeat group.
- **Time:** measured wall-clock duration for the reasoning run.
- **Steps / API calls:** actual requests made; Self-Consistency samples five times, Tree of Thought proposes and scores four branches, expands the best two, and asks the model to select and justify its final choice. ReAct executes candidate-inspection or distance-comparison tools and stops at a final response (only accepted after at least one tool ran) or eight calls. **ReAct + Reflection** then lets the warehouse execute the decision. The environment reports which hard constraints were violated (battery reserve, blocked route, out of service), never which robot is best. The agent critiques and revises, at most twice. Results record the first decision, whether it was correct, and whether reflection fixed or broke it.
- **Tokens:** `total_tokens` reported in each Groq response. If Groq omits usage data, the measured count is reported as zero rather than estimated.

The benchmark runs sequentially in a background thread; the page shows live progress and fills the tables as runs complete, and **Stop** keeps what was measured. A full repeat is roughly 130-150 model calls. **Check your Groq limits:** the account used during development allowed 100 requests per day and 8,000 tokens per minute per model, so one repeat does not fit in one day. For that reason every completed run is saved to `benchmark_results.jsonl` the moment it finishes, and starting the benchmark again with the same model ID and repeat count **resumes** instead of repeating work. When a daily limit is hit the run stops at once with a clear message; come back after the reset and click Run comparison again. **Discard saved** deletes the saved measurements. Use the same model for the whole benchmark, because results from different models are not comparable. Per-minute limits are waited out automatically and that waiting is excluded from the measured time (it is recorded in `waitSeconds`). Per-minute rate limits are waited out automatically. Unusable model output (malformed JSON, ReAct hitting its 8-call limit) is recorded as an incorrect run with its error text, which is a real measurement of that method. Invalid credentials, network failures and exhausted rate-limit retries stop the run, keep completed measurements and report the failure. There are no synthetic result rows. When the run ends the report is generated automatically; download it and use **Print / Save as PDF**. The report contains the design, techniques, protocol, results, computed interpretation, a self-consistency vs reflection vs adaptation comparison and the latest guided-demo transcript. Fill in group names and registration numbers in the HTML before printing.

## Files created at runtime

- `.env` — locally saved Groq key (saving a key from the dashboard replaces only the key line, so `GROQ_MODEL` is kept); never displayed back to the browser or written into logs.
- `execution_logs.jsonl` — timestamped simulation, inference, benchmark and error events. Credentials and raw model responses are not logged.
- `lessons.json` — episodic lessons. Repeats are merged and counted; the Manager's policy is rebuilt from the tagged lessons.
- `benchmark_results.jsonl` — one line per completed benchmark run (no raw model text), used for resuming and for the report.
- `last_dispatch.json` — the most recent natural-language dispatch record, embedded in the technical report.
- `last_demo.json` — the most recent guided-demo transcript, embedded in the technical report.
- `technical_report.html` — generated from actual completed benchmark records; includes a print-to-PDF control.

Keep `.env` private. The server binds to loopback by default and is intended for local use, not exposure to an untrusted network.

## Architecture

The diagram is available in the **Architecture** page and as [`web/architecture.svg`](web/architecture.svg). Manager, Monitor and robot roles coordinate through broadcast, bid request/response, direct assignment and a shared blackboard. Robot maps remain private and update from radius-limited observations. The main agent loop is **observe → communicate → decide → act → reflect**. The simulation has completion, tick-limit and no-progress stopping conditions.

## Design questions and answers

1. **Why are these separate agents rather than one controller?** Each role has private state, its own decisions and communication responsibilities: manager allocation, robot execution/bidding, and monitor feedback.
2. **How does a robot learn about a distant blockage?** A nearby robot senses it within its sensor radius and broadcasts an alert that updates shared short-term memory.
3. **What is the difference between private maps and the blackboard?** Each robot's private map is built from its own observations. The blackboard shares messages and hazards among agents.
4. **How is the initial bad assignment useful?** The nearest-only policy demonstrates a battery-feasibility failure; monitor feedback triggers reflection and a persistent lesson changes the next assignment.
5. **How are comparison results kept honest?** Only completed Groq responses generate measurements. A deterministic solver is kept out of the model prompt and is applied afterward for correctness scoring.
6. **What is the benchmark's main limitation?** Results depend on the selected live model, prompt, cases, repeats, network and API rate limits. They are empirical results for that run, not universal claims.
7. **How do Self-Consistency and Tree of Thought differ?** Self-Consistency votes over five independent answers. Tree of Thought scores four model-proposed branches, expands the best two, then chooses from their evaluations.
8. **What does ReAct do here?** It carries prior action/observation outputs into the next model call, stopping when the model emits a final choice or eight steps are reached.
9. **How are failures handled?** Missing or rejected keys and network errors stop the run with an explicit error. Rate limits are waited out. Malformed model output is scored as an incorrect run with its error; the app never replaces it with a guessed answer.
10. **Why use a blackboard and messages together?** The message feed exposes coordination events; the blackboard lets later agents use shared recent observations to alter their decisions.
11. **How do self-consistency, reflection and adaptation differ?** Self-consistency votes over independent samples of the same question and uses no feedback. Reflection evaluates an executed outcome, identifies the violated constraint and revises the answer. Adaptation changes agent behaviour across decisions (the Manager's policy after a failure, robots rerouting after a shared hazard). The report quantifies each from observed results.

## Dependencies and privacy

No Python packages are installed or required. Browser assets are served locally. Groq requests are made only when the user requests model inference or a comparison, and the API key is sent only to Groq as an authorization credential. The browser does not receive the stored key. Use a valid Groq key and follow Groq's current model and usage policies.

## Developer checks

Run the standard-library unit tests with `python -m unittest -v test_server`. They cover natural-language dispatch (analysis, three-robot assessment, constraint enforcement, Auto technique choice, execution, failure reconsideration, reflection and policy reload, route planning), the guided scenario in both session modes (including that the Manager's policy comes from `lessons.json`), sensor radius, solver-prompt isolation, five-sample voting, branch ranking/expansion, ReAct tool execution and step limits, the reflection loop and its limit, rate-limit retry, the User-Agent header, lesson de-duplication, the benchmark job and report generation.

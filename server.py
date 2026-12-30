import html
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
LOG_PATH = ROOT / "execution_logs.jsonl"
LESSONS_PATH = ROOT / "lessons.json"
REPORT_PATH = ROOT / "technical_report.html"
ENV_PATH = ROOT / ".env"
GROQ_BASE = "https://api.groq.com/openai/v1"
MAX_BODY = 128 * 1024
LOCK = threading.Lock()
MAX_RATE_LIMIT_RETRIES = 8
MAX_RATE_LIMIT_WAIT = 75.0
SLEEP = time.sleep  # replaceable in tests
WAITED = threading.local()  # seconds this thread spent waiting out rate limits, excluded from measured run time


class RateLimitError(RuntimeError):
    def __init__(self, message, wait):
        super().__init__(message)
        self.wait = wait


class ModelOutputError(RuntimeError):
    """The model answered, but not in a usable form. This is a measurable method failure, not an API failure."""


def load_env_value(name):
    value = os.environ.get(name, "").strip()
    if value:
        return value.strip('"').strip("'")
    try:
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(name + "="):
                return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def load_env_key():
    return load_env_value("GROQ_API_KEY")


API_KEY = load_env_key()


def refresh_api_key():
    global API_KEY
    API_KEY = load_env_key()
    return API_KEY


def save_event(event):
    record = {"time": datetime.now(timezone.utc).isoformat(), **event}
    with LOCK:
        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=True) + "\n")


BATTERY_TAG = "battery-feasibility"
ROUTE_TAG = "route-hazard"
BATTERY_LESSON = "Reject robots whose battery cannot cover route energy plus a 15% reserve; then compare distance and load."


def normalise_lessons(items):
    """Merge repeated lessons (counting them) and tag battery-related ones so agents can act on them."""
    merged = {}
    for item in items if isinstance(items, list) else []:
        entry = {"lesson": item} if isinstance(item, str) else dict(item) if isinstance(item, dict) else None
        text = str((entry or {}).get("lesson", "")).strip()
        if not text:
            continue
        key = text.lower()
        if key in merged:
            merged[key]["count"] += int(entry.get("count", 1) or 1)
            merged[key]["time"] = entry.get("time", merged[key].get("time"))
            continue
        entry["lesson"] = text
        entry["count"] = int(entry.get("count", 1) or 1)
        if "tag" not in entry and "battery" in text.lower():
            entry["tag"] = BATTERY_TAG
        merged[key] = entry
    return list(merged.values())


def load_lessons():
    try:
        return normalise_lessons(json.loads(LESSONS_PATH.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return []


def save_lessons(lessons):
    with LOCK:
        LESSONS_PATH.write_text(json.dumps(normalise_lessons(lessons)[-100:], indent=2), encoding="utf-8")


def add_lesson(text, source, tag=None):
    """Persist an episodic lesson. A lesson that already exists is reinforced (count + 1), not duplicated."""
    lessons = load_lessons()
    entry = {"time": datetime.now(timezone.utc).isoformat(), "lesson": text, "source": source, "count": 1}
    if tag:
        entry["tag"] = tag
    lessons.append(entry)
    save_lessons(lessons)
    return next(item for item in load_lessons() if item["lesson"].lower() == text.strip().lower())


def retry_delay(detail, headers, attempt):
    """Seconds to wait after a 429: Retry-After header, the 'try again in 1m2.5s' hint, else exponential backoff."""
    wait = None
    try:
        if headers is not None and headers.get("Retry-After"):
            wait = float(headers.get("Retry-After"))
    except (TypeError, ValueError):
        wait = None
    if wait is None:
        match = re.search(r"try again in (?:(\d+)m)?(?:([\d.]+)s)?", detail or "", re.IGNORECASE)
        if match and (match.group(1) or match.group(2)):
            wait = int(match.group(1) or 0) * 60 + float(match.group(2) or 0)
    if wait is None:
        wait = min(MAX_RATE_LIMIT_WAIT, 2.0 ** (attempt + 1))
    return min(MAX_RATE_LIMIT_WAIT, max(1.0, wait) + 0.5)


def groq_request(path, payload=None, timeout=60):
    """Call Groq, transparently waiting out per-minute rate limits (HTTP 429) before giving up."""
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return groq_request_once(path, payload, timeout)
        except RateLimitError as error:
            if attempt >= MAX_RATE_LIMIT_RETRIES:
                raise
            save_event({"type": "rate-limit", "message": "Groq 429; waiting %.1fs (retry %d of %d)." % (error.wait, attempt + 1, MAX_RATE_LIMIT_RETRIES)})
            SLEEP(error.wait)
            WAITED.total = getattr(WAITED, "total", 0.0) + error.wait


def groq_request_once(path, payload=None, timeout=60):
    provider = load_env_value("LLM_PROVIDER")
    if provider and provider.lower() != "groq":
        raise RuntimeError("Unsupported LLM_PROVIDER %r. This application uses Groq." % provider)
    key = refresh_api_key()
    if not key:
        raise RuntimeError("Missing Groq API key. Paste it into the project .env file or enter it in dashboard settings.")
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    # Groq's CDN rejects urllib's default User-Agent with HTTP 403 (Cloudflare error 1010).
    headers = {"Authorization": "Bearer " + key, "User-Agent": "warehouse-mas/1.0", "Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(GROQ_BASE + path, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raw_detail = error.read(2048).decode("utf-8", errors="replace")
        try:
            response_data = json.loads(raw_detail)
            provider_error = response_data.get("error", {})
            detail = provider_error.get("message", "") if isinstance(provider_error, dict) else str(provider_error)
        except (json.JSONDecodeError, AttributeError):
            detail = ""
        if not isinstance(detail, str):
            detail = str(detail or "")
        if key:
            detail = detail.replace(key, "[redacted]")
        suffix = ": " + detail[:400] if detail else ""
        if error.code == 401:
            raise RuntimeError("Groq rejected the API key (401)%s Check that it is active and copied correctly." % suffix)
        if error.code == 403:
            raise RuntimeError("Groq denied access (403)%s Check that this key/account is allowed to use the requested API endpoint and model." % suffix)
        if error.code == 429 and "per day" in detail:
            raise RuntimeError("Groq daily request/token limit reached%s Completed benchmark results are saved; run again later and it resumes where it stopped." % (": " + detail[:260] if detail else "."))
        if error.code == 429:
            raise RateLimitError("Groq rate limit reached (429)%s Retries exhausted; wait a minute, then run again." % suffix, retry_delay(detail, error.headers, 0))
        bad_generation = ("called a tool", "Failed to validate JSON", "tool_use_failed", "json_validate_failed")
        if error.code == 400 and any(marker in detail or marker in raw_detail for marker in bad_generation):
            # The model emitted a pseudo tool call or invalid JSON: a bad generation, not a bad request.
            raise ModelOutputError("Groq rejected the model's output as malformed (HTTP 400: %s)." % (detail[:80] or "invalid generation"))
        raise RuntimeError("Groq API returned HTTP %s%s." % (error.code, suffix))
    except urllib.error.URLError as error:
        raise RuntimeError("Could not reach Groq: %s" % error.reason)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Groq returned malformed JSON: %s" % error)


CASES = [
    {"id": "battery-nearest", "description": "Nearest robot is low on charge; choose a feasible bidder.",
     "robots": [{"id": "R1", "distance": 1, "battery": 12}, {"id": "R2", "distance": 3, "battery": 78}, {"id": "R3", "distance": 5, "battery": 90}], "energy": 24, "blocked": []},
    {"id": "blocked-shortcut", "description": "The shortest route is blocked; prefer a capable robot with an open route.",
     "robots": [{"id": "R1", "distance": 2, "battery": 84}, {"id": "R2", "distance": 4, "battery": 70}, {"id": "R3", "distance": 3, "battery": 55}], "energy": 18, "blocked": ["R1"]},
    {"id": "balanced-load", "description": "Two robots are feasible; avoid overloading the robot with more assigned work.",
     "robots": [{"id": "R1", "distance": 2, "battery": 82, "load": 3}, {"id": "R2", "distance": 3, "battery": 76, "load": 0}, {"id": "R3", "distance": 1, "battery": 65, "load": 2}], "energy": 20, "blocked": []},
    {"id": "urgent-order", "description": "An urgent order is near; the nearest robot cannot finish safely.",
     "robots": [{"id": "R1", "distance": 1, "battery": 25}, {"id": "R2", "distance": 2, "battery": 88}, {"id": "R3", "distance": 4, "battery": 68}], "energy": 30, "blocked": []},
    {"id": "detour-choice", "description": "One robot faces a blocked aisle; compare detour and battery feasibility.",
     "robots": [{"id": "R1", "distance": 2, "battery": 67, "blocked": True}, {"id": "R2", "distance": 4, "battery": 72}, {"id": "R3", "distance": 5, "battery": 90}], "energy": 28, "blocked": []},
    {"id": "maintenance", "description": "A robot is marked unavailable; choose among the remaining safe candidates.",
     "robots": [{"id": "R1", "distance": 1, "battery": 92, "broken": True}, {"id": "R2", "distance": 3, "battery": 61}, {"id": "R3", "distance": 4, "battery": 81}], "energy": 22, "blocked": []},
]


SAFETY_RESERVE = 15
REFLECTION_LIMIT = 2


def robot_violations(case, robot):
    """Hard constraints of the warehouse. Shared by the held-out solver and the post-execution environment check."""
    problems = []
    if robot.get("broken"):
        problems.append("the robot is out of service")
    needed = robot.get("energy", case["energy"])  # dispatch cases give each robot its own route energy
    if robot["battery"] < needed + SAFETY_RESERVE:
        problems.append("battery %s%% cannot cover %s energy units plus the %d%% safety reserve" % (robot["battery"], needed, SAFETY_RESERVE))
    if robot.get("blocked") or robot["id"] in case.get("blocked", []):
        problems.append("its route is blocked")
    return problems


def solve_ground_truth(case):
    candidates = []
    for robot in case["robots"]:
        if robot_violations(case, robot):
            continue
        load = robot.get("load", 0)
        score = robot["distance"] + load * 1.5 + max(0, 50 - robot["battery"]) / 10
        candidates.append((score, robot["id"]))
    return min(candidates)[1] if candidates else "NONE"


def environment_feedback(case, choice):
    """What the warehouse reports after an assignment is executed.

    It names violated constraints only. It never reveals the best robot, so it is feedback, not the answer key.
    Returns an empty string when the assignment executed without a constraint violation.
    """
    if choice == "ERROR":
        return ""
    if choice == "INVALID":
        return "The assignment was rejected because the choice was not one of the supplied robot ids."
    if choice == "NONE":
        if any(not robot_violations(case, robot) for robot in case["robots"]):
            return "No robot was dispatched and the order stayed open."
        return ""
    robot = next((item for item in case["robots"] if item["id"] == choice), None)
    problems = robot_violations(case, robot) if robot else ["unknown robot"]
    return "Executing the assignment to %s failed: %s." % (choice, "; ".join(problems)) if problems else ""


METHODS = {
    "zero-shot": "Zero-shot",
    "input-output": "Input-Output",
    "cot": "Chain of Thought",
    "few-shot": "Few-Shot CoT",
    "self-consistency": "Self-Consistency",
    "tree-of-thought": "Tree of Thought",
    "react": "ReAct",
    "react-reflection": "ReAct + Reflection",
}

METHOD_RATIONALES = {
    "zero-shot": "Use an instruction-only baseline with no example or requested intermediate trace.",
    "input-output": "Constrain this decision to an answer-only JSON response.",
    "cot": "Request concise numbered decision factors before the final choice.",
    "few-shot": "Apply a worked battery-feasibility example to this allocation.",
    "self-consistency": "Sample five independent answers and use their majority vote.",
    "tree-of-thought": "Score four candidate branches, expand the best two, then select and justify.",
    "react": "Use executed inspection/comparison tools and carry their observations forward, up to eight steps.",
    "react-reflection": "Combine executed tools with environment feedback, then revise and store a lesson.",
}


JSON_MODE_METHODS = ("zero-shot", "input-output", "tree-of-thought", "react", "react-reflection")


EXPLAIN_SUFFIX = (" EXPLANATION REQUIRED: the final JSON object must also contain (a) \"evaluations\": an object with one key for every robot id in the data, "
                  "each value one sentence assessing that robot's battery against its own route energy plus reserve, route distance and detour, route safety and availability, using only the supplied data; "
                  "(b) \"rejected\": an object mapping every robot id you did NOT choose to the specific reason it was not selected. Keep every sentence short.")
LESSON_SUFFIX = " Environment feedback was supplied, so the final JSON object must also contain \"lesson\": one sentence stating what to do differently next time."


def system_prompt(method, explain=False, with_feedback=False):
    schemas = {
        "zero-shot": "Return one JSON object with keys choice and reason. choice must be a robot id or NONE.",
        "input-output": "Return answer only as JSON: {\"choice\":\"R1\",\"reason\":\"short factual justification\"}. No preamble or other text.",
        "cot": "Give 2-5 concise numbered decision steps (brief decision factors only, no hidden deliberation). Then put exactly one final JSON object on the last line: {\"choice\":\"<robot id or NONE>\",\"reason\":\"short justification\"}. The key must be named choice.",
        "few-shot": "Use this worked example: input robots R1(distance 1,battery 10), R2(distance 3,battery 80), required energy 20 -> output {\"choice\":\"R2\",\"reason\":\"R1 lacks safe battery reserve\"}. Apply the same feasibility-first pattern. Return 2-5 concise numbered steps, then exactly one final JSON object on the last line: {\"choice\":\"<robot id or NONE>\",\"reason\":\"short justification\"}. The key must be named choice.",
        "self-consistency": "Independently assess the candidates with 2-4 concise numbered decision steps (chain of thought, brief factors only). Then put exactly one final JSON object on the last line: {\"choice\":\"<robot id or NONE>\",\"reason\":\"short justification\"}.",
        "tree-of-thought": "Assess options as branches and score each proposed candidate from 0 to 100. Return JSON with keys choice, reason, score (number), and branches (array of short option/score strings). When candidate_branches are supplied, expand and evaluate only those branches. When expanded_evaluations are supplied, choose one of those evaluated candidates and justify the final selection in reason; do not introduce a new candidate.",
        "react": "Follow one Reason-Act-Observe step at a time. Before a final answer, execute at least one information-gathering tool. Return JSON with keys thought (one short action rationale), action (inspect_candidate, compare_candidates, or final), robot_id (required for inspect_candidate), observation (briefly summarize the tool result from prior context), and choice (robot id or NONE only when final). The service executes non-final actions and supplies their actual result on your next call. Maximum 8 calls.",
        "react-reflection": "Use the same executable ReAct actions and JSON keys thought, action, robot_id, observation, choice. Before a final answer, execute at least one information-gathering tool. If feedback is supplied, reflect briefly, revise, and include lesson in the final answer. The service executes non-final actions and supplies their actual result on your next call. Maximum 8 calls.",
    }
    text = "You assign a warehouse order to one robot. Use only the supplied observations. Never invent robot state. " + schemas[method] + " Keep response concise."
    if explain:
        text += EXPLAIN_SUFFIX
        if with_feedback:
            text += LESSON_SUFFIX
    return text


def user_prompt(case, memory=None, feedback=None, react_step=None, react_context=None, method=None):
    allowed_fields = {"description", "robots", "energy", "blocked", "candidate_branches", "expanded_evaluations",
                      "task", "urgency", "pickup", "destination", "blackboard", "rules"}
    visible = {key: value for key, value in case.items() if key in allowed_fields}
    parts = ["Warehouse decision data (the only available world state):", json.dumps(visible, separators=(",", ":"))]
    if memory:
        parts += ["Relevant short-term/episodic memory:", json.dumps(memory, separators=(",", ":"))]
    if feedback:
        parts += ["Environment feedback from the previous decision:", str(feedback)]
    if react_step:
        if method == "tree-of-thought":
            parts += ["Tree of Thought stage %d: develop or evaluate the supplied branches." % react_step]
        else:
            parts += ["ReAct step %d of maximum 8. Execute an information-gathering tool before returning a final choice." % react_step]
            if react_step >= 5 and react_context:
                parts += ["You have gathered observations on %d tool call(s). Stop inspecting: return action \"final\" with your choice now." % len(react_context)]
    if react_context:
        parts += ["Previous ReAct action and observation (continue this trace):", json.dumps(react_context, separators=(",", ":"))]
    return "\n".join(parts)


def validate_case(case):
    robots = case.get("robots")
    energy = case.get("energy")
    if not isinstance(robots, list) or not robots:
        raise ValueError("A test case must include at least one robot.")
    if isinstance(energy, bool) or not isinstance(energy, (int, float)) or not math.isfinite(energy) or energy < 0:
        raise ValueError("Required energy must be a non-negative number.")
    robot_ids = set()
    for robot in robots:
        if not isinstance(robot, dict):
            raise ValueError("Each robot observation must be an object.")
        robot_id = robot.get("id")
        if not isinstance(robot_id, str) or not robot_id or robot_id in robot_ids:
            raise ValueError("Robot IDs must be unique non-empty strings.")
        robot_ids.add(robot_id)
        for field in ("distance", "battery"):
            value = robot.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Robot %s must have a numeric %s observation." % (robot_id, field))
        if not 0 <= robot["battery"] <= 100 or robot["distance"] < 0:
            raise ValueError("Robot battery must be 0–100 and distance cannot be negative.")
    blocked = case.get("blocked", [])
    if not isinstance(blocked, list) or any(not isinstance(robot_id, str) for robot_id in blocked):
        raise ValueError("Blocked robot IDs must be a list of strings.")


def parse_model_json(content):
    """Extract the final JSON object from a reply (CoT replies put numbered steps before it)."""
    if not isinstance(content, str) or not content.strip():
        raise ModelOutputError("Model returned empty output (it may have run out of tokens).")
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    result = None
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        # Replies may be numbered steps followed by one JSON object whose values contain nested objects. Decode every
        # top-level object from left to right and use the last one, so inner objects are never mistaken for the answer.
        decoder = json.JSONDecoder()
        found = []
        position = cleaned.find("{")
        while position != -1:
            try:
                value, end = decoder.raw_decode(cleaned, position)
            except json.JSONDecodeError:
                position = cleaned.find("{", position + 1)
                continue
            if isinstance(value, dict):
                found.append(value)
            position = cleaned.find("{", end)
        if found:
            result = found[-1]
        elif "{" not in cleaned:
            raise ModelOutputError("Model output was not valid JSON. No answer was substituted.")
        else:
            raise ModelOutputError("Model output contained malformed JSON. No answer was substituted.")
    if isinstance(result, list) and result and all(isinstance(item, dict) for item in result):
        result = result[-1]  # some models return several steps as an array; the last is the furthest-along step
    if not isinstance(result, dict):
        raise ModelOutputError("Model JSON must be an object.")
    return result


def call_model(model, method, case, memory=None, feedback=None, react_step=None, max_tokens=900, react_context=None, explain=False):
    # Tree of Thought only needs explanations from its final selection call.
    use_explain = explain and not (method == "tree-of-thought" and react_step != 3)
    if use_explain:
        max_tokens = max(max_tokens, 1500)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt(method, use_explain, bool(feedback))},
            {"role": "user", "content": user_prompt(case, memory, feedback, react_step, react_context, method)},
        ],
        "temperature": 0.7 if method in ("self-consistency", "tree-of-thought") else 0.2,
        "max_tokens": max_tokens,
    }
    if method in JSON_MODE_METHODS:
        # JSON mode also stops gpt-oss models from emitting pseudo tool calls (HTTP 400) in ReAct prompts.
        payload["response_format"] = {"type": "json_object"}
    started = time.perf_counter()
    for attempt in range(3):
        try:
            response = groq_request("/chat/completions", payload)
            break
        except ModelOutputError:
            if attempt == 2:
                raise  # three bad generations in a row: surface it as a failed run
    elapsed = time.perf_counter() - started
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelOutputError("Groq response did not contain a chat completion.")
    usage = response.get("usage") or {}
    tokens = int(usage.get("total_tokens", 0) or 0)
    return {"content": content, "elapsed": elapsed, "tokens": tokens, "usage": usage}


def valid_choice(choice, case):
    if not isinstance(choice, str):
        return "INVALID"
    allowed = {robot["id"] for robot in case["robots"]} | {"NONE"}
    return choice if choice in allowed else "INVALID"


def execute_react_tool(action, case):
    tool = action.get("action")
    if tool == "inspect_candidate":
        robot_id = action.get("robot_id")
        for robot in case.get("robots", []):
            if robot.get("id") == robot_id:
                return {"tool": tool, "observation": robot}
        return {"tool": tool, "error": "Unknown robot_id; inspect one of the supplied candidate IDs."}
    if tool == "compare_candidates":
        robots = sorted(case.get("robots", []), key=lambda robot: (robot.get("distance", float("inf")), robot.get("id", "")))
        return {"tool": tool, "observation": [{"id": robot.get("id"), "distance": robot.get("distance")} for robot in robots]}
    return {"tool": str(tool), "error": "Unsupported action. Use inspect_candidate, compare_candidates, or final."}


def run_react(model, method, case, memory, feedback, calls, explain=False):
    """One Reason-Act-Observe episode. Stops on a final choice (after at least one executed tool) or after 8 model calls."""
    previous = None
    react_context = []
    finished = False
    for index in range(1, 9):
        item = call_model(model, method, case, memory, feedback, react_step=index, react_context=react_context, explain=explain)
        calls.append(item)
        previous = parse_model_json(item["content"])
        if previous.get("action") == "final" and previous.get("choice") is not None and react_context:
            finished = True
            break
        tool_result = execute_react_tool(previous, case)
        react_context.append({"action": previous.get("action"), "thought": previous.get("thought"), "tool_result": tool_result})
    if not finished:
        raise ModelOutputError("ReAct reached its 8-step limit without a final choice.")
    return {**previous, "choice": valid_choice(previous.get("choice"), case)}


def reason_for_case(model, method, case, repeats=1, memory=None, feedback=None, explain=False):
    start = time.perf_counter()
    waited_before = getattr(WAITED, "total", 0.0)
    calls = []
    lesson = ""
    error = ""
    initial_choice = None
    reflections = []
    agreement = 1.0
    votes = None
    try:
        if method == "self-consistency":
            for _ in range(5):
                calls.append(call_model(model, method, case, memory, feedback, explain=explain))
            votes = []
            samples = []
            for item in calls:
                try:
                    sample = parse_model_json(item["content"])
                    samples.append(sample)
                    votes.append(valid_choice(sample.get("choice"), case))
                except ModelOutputError:
                    samples.append({})
                    votes.append("INVALID")  # an unusable sample is a failed vote, not a reason to discard the run
            tally = {}
            for vote in votes:
                tally[vote] = tally.get(vote, 0) + 1
            choice, top = sorted(tally.items(), key=lambda item: (-item[1], item[0] == "INVALID", item[0]))[0]
            agreement = top / len(votes)
            answer = {"choice": choice, "reason": "Majority vote across five independent model samples (%d of 5 agree)." % top, "votes": votes}
            if explain:
                # the explanation is the first winning sample's own words, never composed by the server
                winner = next((sample for sample, vote in zip(samples, votes) if vote == choice), {})
                for key in ("evaluations", "rejected", "lesson"):
                    if key in winner:
                        answer[key] = winner[key]
                if winner.get("reason"):
                    answer["reason"] = "%s (majority: %d of 5 samples agree)" % (winner["reason"], top)
        elif method == "tree-of-thought":
            initial = [call_model(model, method, case, memory, feedback, explain=explain) for _ in range(4)]
            calls.extend(initial)
            branch_data = [parse_model_json(item["content"]) for item in initial]
            # Rank the four model-proposed branches using the model's own scores, then expand the best two.
            branches = []
            for item in branch_data:
                score = item.get("score")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
                    raise ModelOutputError("Tree of Thought model output must include a numeric branch score from 0 to 100.")
                branches.append({"choice": valid_choice(item.get("choice"), case), "score": float(score), "reason": str(item.get("reason", ""))})
            branches.sort(key=lambda item: (-item["score"], item["choice"]))
            expand_case = dict(case)
            expand_case["candidate_branches"] = branches[:2]
            expanded = [call_model(model, method, expand_case, memory, feedback, react_step=i + 1, explain=explain) for i in range(2)]
            calls.extend(expanded)
            final_data = [parse_model_json(item["content"]) for item in expanded]
            final_case = dict(case)
            final_case["expanded_evaluations"] = final_data
            final_call = call_model(model, method, final_case, memory, feedback, react_step=3, explain=explain)
            calls.append(final_call)
            answer = parse_model_json(final_call["content"])
            expanded_choices = {valid_choice(item.get("choice"), case) for item in final_data}
            answer["choice"] = valid_choice(answer.get("choice"), case)
            if answer["choice"] not in expanded_choices:
                answer["choice"] = "INVALID"
            answer["branches"] = branches
        elif method in ("react", "react-reflection"):
            answer = run_react(model, method, case, memory, feedback, calls, explain)
            initial_choice = answer["choice"]
            if method == "react-reflection":
                # Reflection loop: execute the decision, read the environment's feedback, critique and revise.
                # Stops when the assignment executes cleanly or after REFLECTION_LIMIT revisions.
                while len(reflections) < REFLECTION_LIMIT:
                    report = environment_feedback(case, answer["choice"])
                    if not report:
                        break
                    reflections.append({"round": len(reflections) + 1, "previousChoice": answer["choice"], "feedback": report})
                    revision = "Your previous decision was %s. %s Reflect on which constraint you missed, revise the decision, and state a one-sentence lesson." % (answer["choice"], report)
                    if feedback:
                        revision = str(feedback) + " " + revision
                    answer = run_react(model, method, case, memory, revision, calls, explain)
                    reflections[-1]["revisedChoice"] = answer["choice"]
                lesson = str(answer.get("lesson", "")) if reflections else ""
                if reflections:
                    answer["reflections"] = reflections
                elif feedback:
                    answer["reflection"] = str(answer.get("lesson") or answer.get("thought") or "")
                    lesson = str(answer.get("lesson", ""))
        else:
            item = call_model(model, method, case, memory, feedback, explain=explain)
            calls.append(item)
            answer = parse_model_json(item["content"])
            answer["choice"] = valid_choice(answer.get("choice"), case)
        if explain and not lesson and feedback:
            lesson = str(answer.get("lesson") or "")
    except ModelOutputError as problem:
        error = str(problem)
        answer = {"choice": "ERROR", "reason": error}
    expected = solve_ground_truth(case)
    if initial_choice is None:
        initial_choice = answer["choice"]
    correct = answer["choice"] == expected
    consistent = len(set(votes)) <= 1 if votes is not None else answer["choice"] != "ERROR"
    return {
        "method": method,
        "methodName": METHODS[method],
        "methodRationale": METHOD_RATIONALES[method],
        "caseId": case.get("id", "custom"),
        "choice": answer["choice"],
        "reason": str(answer.get("reason") or answer.get("thought") or ""),
        "expected": expected,
        "correct": correct,
        "consistent": consistent,
        "agreement": round(agreement, 3),
        "steps": len(calls),
        "calls": len(calls),
        "tokens": sum(item["tokens"] for item in calls),
        "timeSeconds": round(max(0.0, time.perf_counter() - start - (getattr(WAITED, "total", 0.0) - waited_before)), 3),
        "waitSeconds": round(getattr(WAITED, "total", 0.0) - waited_before, 1),
        "details": answer,
        "lesson": lesson,
        "error": error,
        "initialChoice": initial_choice,
        "initialCorrect": initial_choice == expected,
        "reflectionRounds": len(reflections),
        "revised": bool(reflections) and answer["choice"] != initial_choice,
        "raw": [item["content"] for item in calls],
    }


LAST_DEMO_PATH = ROOT / "last_demo.json"
TECHNIQUES = [
    ("Zero-shot", "Instruction only; JSON answer. Extra baseline for the few-shot comparison.", "1 call"),
    ("Input-Output", "Answer-only JSON, no reasoning procedure (assignment baseline).", "1 call"),
    ("Chain of Thought", "2-5 concise numbered decision steps, then a JSON answer.", "1 call"),
    ("Few-Shot CoT", "CoT prompt plus one worked battery-feasibility example.", "1 call"),
    ("Self-Consistency", "Five independent CoT samples at temperature 0.7; majority vote (ties favour a valid answer, then alphabetical).", "5 calls"),
    ("Tree of Thought", "Four scored branches, the best two expanded, then one call selects and justifies the final branch.", "7 calls"),
    ("ReAct", "Reason-Act-Observe loop. The service executes inspect_candidate / compare_candidates and feeds back real observations. Stops on a final answer (after at least one tool) or 8 calls.", "2-8 calls"),
    ("ReAct + Reflection", "ReAct, then the warehouse environment executes the decision and reports constraint violations (never the answer). The agent critiques and revises, at most twice.", "2-24 calls"),
]


def method_stats(results):
    stats = {}
    for method, name in METHODS.items():
        values = [row for row in results if row["method"] == method]
        if not values:
            continue
        by_case = {}
        for row in values:
            by_case.setdefault(row["caseId"], []).append(row)
        mean = lambda key: sum(row[key] for row in values) / len(values)
        stats[method] = {
            "name": name, "n": len(values),
            "correct": sum(row["correct"] for row in values) / len(values) * 100,
            "initialCorrect": sum(row.get("initialCorrect", row["correct"]) for row in values) / len(values) * 100,
            "consistency": sum((all(row["consistent"] for row in group) and len({row["choice"] for row in group}) == 1) for group in by_case.values()) / max(1, len(by_case)) * 100,
            "agreement": mean("agreement") * 100 if "agreement" in values[0] else 100.0,
            "time": mean("timeSeconds"), "steps": mean("steps"), "calls": mean("calls"), "tokens": mean("tokens"),
            "errors": sum(1 for row in values if row.get("error")),
            "reflected": sum(1 for row in values if row.get("reflectionRounds", 0) > 0),
            "fixed": sum(1 for row in values if row.get("revised") and row["correct"] and not row.get("initialCorrect")),
            "broken": sum(1 for row in values if row.get("revised") and not row["correct"] and row.get("initialCorrect")),
        }
    return stats


def interpret(stats, repeats):
    """Observations computed from the measured numbers only; nothing here is asserted without a figure behind it."""
    notes = []
    def pair(label, a, b, cost_ref=None):
        if a in stats and b in stats:
            delta = stats[a]["correct"] - stats[b]["correct"]
            cost = ""
            if stats[b]["tokens"] > 0:
                cost = " at %.1fx the tokens and %.1fx the time" % (stats[a]["tokens"] / stats[b]["tokens"], stats[a]["time"] / stats[b]["time"] if stats[b]["time"] else 0)
            if delta == 0:
                notes.append("%s no change in correctness (%.1f%% for both)%s." % (label, stats[a]["correct"], cost))
            else:
                notes.append("%s correctness %s by %.1f points (%.1f%% vs %.1f%%)%s." % (label, "improved" if delta > 0 else "dropped", abs(delta), stats[a]["correct"], stats[b]["correct"], cost))
    pair("Few-shot CoT vs zero-shot:", "few-shot", "zero-shot")
    pair("Chain of Thought vs Input-Output:", "cot", "input-output")
    pair("Self-Consistency vs a single CoT sample:", "self-consistency", "cot")
    pair("Tree of Thought vs Input-Output:", "tree-of-thought", "input-output")
    pair("ReAct vs Input-Output:", "react", "input-output")
    pair("ReAct + Reflection vs plain ReAct:", "react-reflection", "react")
    if "react-reflection" in stats:
        r = stats["react-reflection"]
        notes.append("Reflection was triggered in %d of %d runs; it turned %d wrong first decisions into correct ones and broke %d correct ones (first-attempt correctness %.1f%%, after reflection %.1f%%)." % (r["reflected"], r["n"], r["fixed"], r["broken"], r["initialCorrect"], r["correct"]))
    if "self-consistency" in stats:
        notes.append("Self-Consistency samples agreed with their own majority on average %.1f%% of the time; low agreement marks cases where one sample would have been unreliable." % stats["self-consistency"]["agreement"])
    best = max(stats.values(), key=lambda item: (item["correct"], -item["tokens"]))
    notes.append("Highest correctness (ties go to fewer tokens): %s (%.1f%%). Cheapest method in tokens: %s (%.0f per run)." % (best["name"], best["correct"], min(stats.values(), key=lambda item: item["tokens"])["name"], min(item["tokens"] for item in stats.values())))
    failed = [item["name"] + " (%d)" % item["errors"] for item in stats.values() if item["errors"]]
    if failed:
        notes.append("Unusable outputs counted as incorrect: " + ", ".join(failed) + ".")
    if repeats < 2:
        notes.append("Only one repeat was run, so single-sample consistency is trivially 100%; use 2-3 repeats for a meaningful consistency figure.")
    n = min(item["n"] for item in stats.values())
    notes.append("Each method has %d scored runs, so one run is %.1f points: differences of a few points are within sampling noise at this size." % (n, 100.0 / n))
    return notes


def create_report(results, model, repeats):
    stats = method_stats(results)
    esc = html.escape
    rows = "".join("<tr><td>%s</td><td>%.1f%%</td><td>%.1f%%</td><td>%.2f s</td><td>%.2f</td><td>%.2f</td><td>%.0f</td><td>%d</td></tr>" % (
        esc(v["name"]), v["correct"], v["consistency"], v["time"], v["steps"], v["calls"], v["tokens"], v["n"]) for v in stats.values())
    case_rows = "".join("<tr><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        esc(row["caseId"]), esc(row["methodName"]), row.get("repeat", 1), esc(row["choice"]), esc(row["expected"]), "yes" if row["correct"] else "no") for row in results)
    case_list = "".join("<tr><td>%s</td><td>%s</td></tr>" % (esc(case["id"]), esc(case["description"])) for case in CASES)
    technique_rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % tuple(esc(x) for x in row) for row in TECHNIQUES)
    notes = "".join("<li>%s</li>" % esc(note) for note in interpret(stats, repeats)) if stats else "<li>No completed results.</li>"
    reflect = stats.get("react-reflection")
    demo_html = "<p>No guided demo transcript has been recorded yet; run the guided demo in the dashboard and regenerate the report.</p>"
    try:
        demo = json.loads(LAST_DEMO_PATH.read_text(encoding="utf-8"))
        demo_rows = "".join("<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (e["tick"], esc(e["sender"]), esc(e["type"]), esc(e["message"])) for e in demo["events"])
        demo_html = "<p>Session mode: <b>%s</b>. Stop reason: %s. Delivered %d orders; %d failure(s); final policy: %s.</p><table><thead><tr><th>Tick</th><th>Agent</th><th>Type</th><th>Message</th></tr></thead><tbody>%s</tbody></table>" % (
            esc(str(demo.get("session"))), esc(str(demo.get("stopReason"))), demo.get("completed", 0), demo.get("failures", 0), esc(str(demo.get("policy"))), demo_rows)
    except (OSError, json.JSONDecodeError, KeyError):
        pass
    dispatch_html = "<p>No natural-language task has been dispatched yet.</p>"
    try:
        run = json.loads(DISPATCH_HISTORY_PATH.read_text(encoding="utf-8"))
        job_rows = "".join("<tr><td>%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td></tr>" % (
            esc(rec["job"]["id"]), esc(rec["job"]["description"]), esc(str(rec["robot"] or "none")), len(rec["attempts"]), esc(rec["status"])) for rec in run["jobs"])
        lessons_made = [att["lesson"]["text"] for rec in run["jobs"] for att in rec["attempts"] if att.get("lesson")]
        dispatch_html = ("<p><b>Operator task:</b> %s</p><p><b>Technique:</b> %s (%s). <b>Why (%s):</b> %s</p><p>Groq calls: %d, tokens: %d, status: %s, Manager policy afterwards: %s.</p>"
                         "<table><thead><tr><th>Job</th><th>Description</th><th>Final robot</th><th>Attempts</th><th>Status</th></tr></thead><tbody>%s</tbody></table>%s") % (
            esc(run["task"]), esc(run["technique"]["name"]), esc(run["technique"]["mode"]), esc(run["technique"]["whySource"]), esc(run["technique"]["why"]),
            run["totals"]["calls"], run["totals"]["tokens"], esc(run["status"]), esc(run["policy"]), job_rows,
            ("<p><b>Lessons saved after failures:</b></p><ul>%s</ul>" % "".join("<li>%s</li>" % esc(text) for text in lessons_made)) if lessons_made else "")
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        pass
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    adaptation = ""
    if reflect:
        adaptation = "In this benchmark reflection changed %d of %d runs." % (sum(1 for r in results if r["method"] == "react-reflection" and r.get("revised")), reflect["n"])
    document = """<!doctype html><html><head><meta charset="utf-8"><title>Warehouse MAS technical report</title>
<style>body{font:15px/1.5 Arial,sans-serif;max-width:1000px;margin:40px auto;color:#17212b;padding:0 16px}h1{color:#147d79}h2{margin-top:30px;border-bottom:2px solid #e8f4f2;padding-bottom:4px}table{border-collapse:collapse;width:100%%;margin:10px 0}td,th{border:1px solid #ccd5dc;padding:7px 9px;text-align:left;vertical-align:top;font-size:13.5px}th{background:#e8f4f2}.note{background:#f1f5f8;padding:12px 14px}.sig td{height:30px}@media print{button{display:none}h2{break-after:avoid}tr{break-inside:avoid}}</style></head><body>
<button onclick="window.print()">Print / Save as PDF</button>
<h1>Smart Warehouse Multi-Agent System: Technical Report</h1>
<p>Generated %s from live Groq API results. Model: <code>%s</code>. Repeats per case: %d. Course: Agent Based Modeling, Assignment 3.</p>
<table class="sig"><tr><th>Group members</th><th>Registration numbers</th></tr><tr><td>&nbsp;</td><td>&nbsp;</td></tr><tr><td>&nbsp;</td><td>&nbsp;</td></tr><tr><td>&nbsp;</td><td>&nbsp;</td></tr></table>
<h2>1. Problem and system design</h2>
<p>A smart warehouse allocates orders to battery-powered robots. Five agents with distinct roles cooperate: a <b>Manager</b> (calls for bids, assigns, replans, reflects), three <b>Robots</b> R1-R3 (private map, radius-limited sensing, bidding, execution) and a <b>Monitor</b> (detects failures, broadcasts alerts, writes the shared blackboard).</p>
<table><thead><tr><th>Component</th><th>Implementation</th></tr></thead><tbody>
<tr><td>Communication</td><td>Request/response (call for bids and bids), direct assignment, broadcast alerts, shared blackboard.</td></tr>
<tr><td>Observation</td><td>Each robot senses hazards within radius 2 and updates only its private map; sharing happens through broadcast and the blackboard.</td></tr>
<tr><td>Loop and stopping</td><td>observe, communicate, decide, act, reflect, once per tick. Stops when every order is delivered, at the 12-tick limit, or after two ticks without progress. ReAct stops at a final answer or 8 calls; reflection stops when the assignment executes cleanly or after 2 revisions.</td></tr>
<tr><td>Short-term memory</td><td>Blackboard hazards and recent messages. R3 reads R2's hazard and plans a detour without having sensed it.</td></tr>
<tr><td>Episodic memory</td><td>lessons.json. The Manager rebuilds its allocation policy from stored lessons, so a later session avoids an earlier mistake.</td></tr>
<tr><td>Reflection</td><td>Monitor feedback after a failed assignment leads to a stored lesson and a revised policy. For LLM decisions, the environment reports violated constraints and the agent revises.</td></tr>
</tbody></table>
<h2>2. Reasoning techniques implemented</h2>
<table><thead><tr><th>Technique</th><th>How it is implemented</th><th>Model calls</th></tr></thead><tbody>%s</tbody></table>
<h2>3. Experimental method</h2>
<p>Six common warehouse cases, every method, %d repeat(s), same model and settings (temperature 0.2, or 0.7 for sampling-based methods). Correctness is exact agreement with a deterministic feasible-choice solver that is never shown to the model; consistency means all samples or repeats of a case agree; time is wall-clock per run excluding time spent waiting out Groq rate limits (recorded separately); steps and calls are actual API requests; tokens are the totals reported by Groq.</p>
<table><thead><tr><th>Case</th><th>Description</th></tr></thead><tbody>%s</tbody></table>
<h2>4. Results</h2>
<table><thead><tr><th>Technique</th><th>Correctness</th><th>Consistency</th><th>Mean time</th><th>Mean steps</th><th>Mean calls</th><th>Mean tokens</th><th>Runs</th></tr></thead><tbody>%s</tbody></table>
<h2>5. Interpretation (computed from the results above)</h2><ul>%s</ul>
<h2>6. Self-consistency, reflection and adaptation are different things</h2>
<table><thead><tr><th>Mechanism</th><th>What it does</th><th>Evidence in this project</th></tr></thead><tbody>
<tr><td>Self-consistency</td><td>Samples several independent answers to the <em>same</em> question and votes. It uses no feedback.</td><td>Mean agreement of samples with their majority: %s.</td></tr>
<tr><td>Reflection</td><td>Evaluates an outcome after the fact, finds the violated constraint, revises the answer and stores a lesson.</td><td>%s</td></tr>
<tr><td>Adaptation</td><td>Changes the agents' behaviour in response to new observations or feedback across decisions.</td><td>See the demo transcript: the Manager's policy changes after a failure, and robots reroute after a shared hazard.</td></tr>
</tbody></table>
<h2>7. Guided demonstration transcript</h2>%s
<h2>8. Natural-language dispatch (latest operator task)</h2>%s
<h2>9. Per-run results</h2>
<table><thead><tr><th>Case</th><th>Technique</th><th>Repeat</th><th>Choice</th><th>Solver</th><th>Correct</th></tr></thead><tbody>%s</tbody></table>
<h2>10. Limitations</h2>
<p class="note">Results are for this model, these six small cases, this number of repeats and the API conditions at the time. They are empirical observations, not general claims. The held-out solver encodes one reasonable scoring rule; other defensible rules could rank robots differently.</p>
</body></html>""" % (
        esc(generated), esc(model), repeats, technique_rows, repeats, case_list, rows, notes,
        ("%.1f%%" % stats["self-consistency"]["agreement"]) if "self-consistency" in stats else "not measured",
        esc(adaptation or "Not measured in this run."), demo_html, dispatch_html, case_rows)
    REPORT_PATH.write_text(document, encoding="utf-8")
    return document


class RobotAgent:
    def __init__(self, robot_id, battery, position):
        self.robot_id = robot_id
        self.battery = battery
        self.position = position
        self.load = 0
        self.status = "Idle"
        self.private_map = set()

    def observe(self, hazards, radius=2):
        """Radius-limited sensing: only hazards near the robot enter its private map. Returns newly seen cells."""
        new = []
        for hazard in hazards:
            cell = tuple(hazard)
            if abs(self.position[0] - cell[0]) + abs(self.position[1] - cell[1]) <= radius and cell not in self.private_map:
                self.private_map.add(cell)
                new.append(cell)
        return new

    def bid(self, order, shared_hazards):
        """Respond to a call for bids. Route cost uses private knowledge first, then the shared blackboard."""
        distance = order["distances"][self.robot_id]
        route = "direct route"
        if self.private_map:
            distance += 6
            route = "own map shows a blocked aisle (+6)"
        elif shared_hazards:
            distance += 1
            route = "detour around a hazard learned from the blackboard (+1)"
        feasible = self.status == "Idle" and self.battery >= order["energy"] + SAFETY_RESERVE
        return {"robot": self.robot_id, "distance": distance, "battery": self.battery, "load": self.load,
                "feasible": feasible, "route": route, "usesShared": route.endswith("(+1)")}

    def snapshot(self):
        return {"id": self.robot_id, "battery": self.battery, "load": self.load, "status": self.status, "position": list(self.position), "knownBlocked": [list(cell) for cell in sorted(self.private_map)]}

    def known_cells(self, shared_cells):
        """Everything this robot believes is blocked: its own private map plus the shared blackboard."""
        return set(self.private_map) | {tuple(cell) for cell in shared_cells}

    def plan(self, legs, shared_cells):
        """Shortest known-safe route through the given legs (breadth-first search), or None if a leg is unreachable."""
        hazards = self.known_cells(shared_cells)
        current = tuple(self.position)
        path = [current]
        for destination in legs:
            segment = bfs_path(current, destination, hazards)
            if segment is None:
                return None
            path += segment[1:]
            current = tuple(destination)
        return path

    def assess(self, job, shared_cells):
        """Facts the Manager retrieves from this robot for a job: location, battery, availability, route, detour and energy."""
        legs = job_legs(job)
        path = self.plan(legs, shared_cells)
        direct, cursor = 0, tuple(self.position)
        for leg in legs:
            direct += abs(cursor[0] - leg[0]) + abs(cursor[1] - leg[1])
            cursor = tuple(leg)
        steps = len(path) - 1 if path else None
        energy = (steps if steps is not None else direct) * STEP_COST + job["packages"] * HANDLING_COST
        return {"id": self.robot_id, "position": list(self.position), "battery": self.battery, "load": self.load, "status": self.status,
                "available": self.status == "Idle", "reachable": path is not None, "steps": steps, "directSteps": direct,
                "detour": (steps - direct) if steps is not None else None, "energy": energy,
                "privateMap": [list(cell) for cell in sorted(self.private_map)], "usesBlackboard": bool(shared_cells)}


class ManagerAgent:
    """Allocates orders. Its policy is derived from episodic memory (lessons.json), not hard-wired."""

    def __init__(self, lessons=()):
        self.nearest_only = True
        self.hazard_aware = False
        self.blackboard = []
        self.learn(lessons)

    def learn(self, lessons):
        """Rebuild the policy from stored lessons. Returns True if the policy changed."""
        before = (self.nearest_only, self.hazard_aware)
        self.nearest_only = not any(item.get("tag") == BATTERY_TAG for item in lessons)
        self.hazard_aware = any(item.get("tag") == ROUTE_TAG for item in lessons)
        return before != (self.nearest_only, self.hazard_aware)

    def policy(self):
        parts = ["nearest-only" if self.nearest_only else "battery-aware"]
        if self.hazard_aware:
            parts.append("hazard-aware")
        return " + ".join(parts)

    def select(self, bids):
        if self.nearest_only:
            return min(bids, key=lambda bid: (bid["distance"], bid["robot"]))["robot"]
        feasible = [bid for bid in bids if bid["feasible"]]
        if not feasible:
            return None
        return min(feasible, key=lambda bid: (bid["distance"] + bid["load"] * 1.5, bid["robot"]))["robot"]


class MonitorAgent:
    def evaluate_failure(self, robot, order):
        return ("%s could not complete %s: battery %d%% is below the %d energy units plus %d%% reserve. "
                "Nearest-distance allocation ignored battery feasibility." % (robot.robot_id, order["id"], robot.battery, order["energy"], SAFETY_RESERVE))


DEMO_ORDERS = [
    {"id": "O-17", "energy": 28, "at": (2, 2), "distances": {"R1": 1, "R2": 4, "R3": 7}},
    {"id": "O-18", "energy": 28, "at": (5, 2), "distances": {"R1": 1, "R2": 4, "R3": 7}},
    {"id": "O-19", "energy": 20, "at": (3, 4), "distances": {"R1": 1, "R2": 4, "R3": 7}},
    {"id": "O-20", "energy": 20, "at": (9, 5), "distances": {"R1": 2, "R2": 5, "R3": 3}},
]
DEMO_TICK_LIMIT = 12
BLOCKED_CELL = (5, 3)


def run_guided_simulation(session="fresh"):
    """Deterministic multi-agent run: observe -> communicate -> decide -> act -> reflect, once per tick.

    session="fresh":    the Manager starts with no episodic memory, makes the naive mistake, then learns from it.
    session="continue": the Manager starts from lessons.json, so the earlier mistake is not repeated.
    Stops when all orders are delivered, the tick limit is hit, or two consecutive ticks make no progress.
    """
    stored = load_lessons() if session == "continue" else []
    manager = ManagerAgent(stored)
    monitor = MonitorAgent()
    robots = [RobotAgent("R1", 24, (1, 1)), RobotAgent("R2", 86, (6, 2)), RobotAgent("R3", 73, (10, 6))]
    events = []
    tick = 0
    completed = 0
    no_progress = 0
    failures = 0
    queue = list(DEMO_ORDERS)
    active_hazards = []

    def emit(sender, kind, message, style="", blocked=None):
        nonlocal active_hazards
        if blocked is not None:
            active_hazards = blocked
        events.append({"sender": sender, "type": kind, "message": message, "kind": style, "tick": tick,
                       "robots": [robot.snapshot() for robot in robots], "blocked": [list(cell) for cell in active_hazards]})

    if session == "continue" and stored:
        emit("Manager", "MEMORY", "Session start: loaded %d episodic lesson(s) from lessons.json; policy is %s." % (len(stored), "nearest-only" if manager.nearest_only else "battery-aware"), "reflection")
    else:
        emit("Manager", "MEMORY", "Session start: no episodic lessons loaded; policy is nearest-only.")

    while queue and tick < DEMO_TICK_LIMIT and no_progress < 2:
        order = queue[0]
        tick += 1
        shared = [entry["cell"] for entry in manager.blackboard if entry["type"] == "blocked-aisle"]
        emit("Manager", "REQUEST", "Call for bids: %s requires %d energy units." % (order["id"], order["energy"]))
        bids = []
        for robot in robots:
            bid = robot.bid(order, shared)
            bids.append(bid)
            if bid["feasible"]:
                emit(robot.robot_id, "BID", "Bid: distance %d (%s); battery %d%%; reserve check passed." % (bid["distance"], bid["route"], bid["battery"]))
                if bid["usesShared"]:
                    emit(robot.robot_id, "MEMORY", "Used the shared blackboard hazard %s and planned a detour." % (tuple(shared[0]),), blocked=[list(cell) for cell in sorted(robots[1].private_map)])
            else:
                emit(robot.robot_id, "BID", "Decline: battery %d%% or status makes this assignment unsafe." % robot.battery)
        chosen = manager.select(bids)
        if chosen is None:
            no_progress += 1
            emit("Manager", "NO PROGRESS", "No robot submitted a feasible bid for %s." % order["id"], "failure")
            continue
        robot = next(item for item in robots if item.robot_id == chosen)
        emit("Manager", "DIRECT", "%s assigned to %s under the %s policy." % (order["id"], chosen, "nearest-only" if manager.nearest_only else "battery-aware"))
        if robot.battery < order["energy"] + SAFETY_RESERVE:
            failures += 1
            no_progress += 1
            robot.status = "Failed · low battery"
            robot.battery = max(0, robot.battery - 3)
            emit(chosen, "FAILURE", "Cannot complete safely: battery is below the route energy requirement.", "failure")
            feedback = monitor.evaluate_failure(robot, order)
            emit("Monitor", "BROADCAST", "Failure detected. " + feedback, "broadcast")
            add_lesson(BATTERY_LESSON, "guided-demo reflection", BATTERY_TAG)
            changed = manager.learn(load_lessons())
            emit("Manager", "REFLECT", "Reflected on the feedback, stored the lesson in lessons.json, reloaded memory; policy %s." % ("changed to battery-aware" if changed else "was already battery-aware"), "reflection")
            continue
        robot.status = "Delivering"
        robot.load += 1
        robot.battery -= 8
        emit("Manager", "REPLAN" if manager.blackboard else "ASSIGN", "%s assigned to %s%s." % (order["id"], chosen, " using the shared hazard observation" if manager.blackboard else " after the battery check"))
        robot.position = order["at"]
        robot.status = "Idle"
        robot.load -= 1
        completed += 1
        no_progress = 0
        queue.pop(0)
        emit(chosen, "DELIVERED", "%s delivered." % order["id"])
        seen = robot.observe([BLOCKED_CELL])
        if seen:
            emit(chosen, "OBSERVE", "Sensor radius 2 detected blocked cell %s; private map updated." % (seen[0],), blocked=[list(cell) for cell in sorted(robot.private_map)])
            manager.blackboard.append({"type": "blocked-aisle", "cell": list(seen[0]), "source": chosen})
            emit(chosen, "BROADCAST", "Hazard alert: cell %s is blocked; broadcasting to the fleet." % (seen[0],), "broadcast")
            emit("Monitor", "BLACKBOARD", "Added the hazard to shared short-term memory and alerted the other robots.")

    if not queue:
        stop_reason = "all orders completed"
    elif tick >= DEMO_TICK_LIMIT:
        stop_reason = "tick limit (%d) reached" % DEMO_TICK_LIMIT
    else:
        stop_reason = "no progress possible"
    return {
        "events": events,
        "robots": [robot.snapshot() for robot in robots],
        "completed": completed,
        "openOrders": len(queue),
        "ticks": tick,
        "failures": failures,
        "session": session,
        "policy": "nearest-only" if manager.nearest_only else "battery-aware",
        "lesson": BATTERY_LESSON,
        "blackboard": manager.blackboard,
        "stopReason": stop_reason,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Natural-language dispatch: operator task -> Manager analysis -> robot assessment -> reasoning technique -> assignment
# -> execution and monitoring -> failure feedback, reflection and reconsideration. It reuses RobotAgent, ManagerAgent,
# MonitorAgent, the blackboard, lessons.json and reason_for_case; nothing here replaces the existing architecture.
# ---------------------------------------------------------------------------------------------------------------------
GRID_W, GRID_H = 12, 8
SHELF_COLS, SHELF_ROWS = (3, 7, 10), (1, 2, 5, 6)
LOCATIONS = {
    "dock-a": (0, 0), "dock-b": (11, 0), "loading-dock": (0, 3), "outbound-gate": (10, 3), "packing-station": (8, 6),
    "returns-bay": (1, 6), "cold-storage": (11, 7), "shelf-a": (4, 1), "shelf-b": (6, 5), "shelf-c": (9, 2),
}
STEP_COST = 2          # battery % per grid step
HANDLING_COST = 2      # battery % per package handled
MAX_JOBS = 4
MAX_ATTEMPTS = 3       # assignment attempts per job (the first plus reconsiderations)
CONSTRAINT_RETRIES = 2  # times the Manager sends a rule-violating choice back to the model
HIDDEN_HAZARDS_DEFAULT = ((5, 3),)
TASK_MAX_CHARS = 600
DISPATCH_RULES = ("A robot may be assigned only if (1) its status is Idle, (2) a route to every stop exists around all hazards known from its private map "
                  "and the shared blackboard, and (3) its battery is at least that robot's own route energy plus a 15-point safety reserve. "
                  "Battery is a percentage and the reserve is 15 percentage points: eligible means battery >= route energy + 15 (for example 41 energy needs at least 56% battery). "
                  "Among eligible robots prefer the lower route cost: fewer steps and detours, lighter current load, healthier battery. "
                  "Urgent tasks weigh speed more heavily.")
METHOD_COSTS = {"zero-shot": "1 call", "input-output": "1 call", "cot": "1 call", "few-shot": "1 call", "self-consistency": "5 calls",
                "tree-of-thought": "7 calls", "react": "about 3-8 calls", "react-reflection": "about 3-8 calls plus a revision when a constraint is violated"}
DISPATCH_LOCK = threading.Lock()
DISPATCH_HISTORY_PATH = ROOT / "last_dispatch.json"


class DispatchInputError(ValueError):
    """The operator's request could not be turned into a deliverable job; the message is shown to the operator."""


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def shelf_cell(cell):
    return cell[0] in SHELF_COLS and cell[1] in SHELF_ROWS


def in_grid(cell):
    return 0 <= cell[0] < GRID_W and 0 <= cell[1] < GRID_H


def bfs_path(start, goal, hazards):
    """Shortest 4-neighbour path avoiding hazards and shelving (a start or goal cell on a shelf is allowed). None if unreachable."""
    start, goal = tuple(start), tuple(goal)
    if goal in hazards:
        return None
    if start == goal:
        return [start]
    previous = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            step = (current[0] + dx, current[1] + dy)
            if step in previous or not in_grid(step) or step in hazards or (shelf_cell(step) and step != goal):
                continue
            previous[step] = current
            if step == goal:
                path = [step]
                while previous[path[-1]] is not None:
                    path.append(previous[path[-1]])
                return path[::-1]
            queue.append(step)
    return None


def job_legs(job):
    return ([tuple(job["pickup"])] if job.get("pickup") else []) + [tuple(job["destination"])]


def resolve_location(value, what="location"):
    """Accept a known location name or an explicit [x, y] / "x,y" cell; anything else is an input error, never a guess."""
    if isinstance(value, str):
        key = re.sub(r"[\s_]+", "-", value.strip().lower())
        if key in LOCATIONS:
            return LOCATIONS[key]
        match = re.fullmatch(r"\(?\s*(\d+)\s*,\s*(\d+)\s*\)?", value.strip())
        if match:
            value = [int(match.group(1)), int(match.group(2))]
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in value) and in_grid(value):
        return (int(value[0]), int(value[1]))
    raise DispatchInputError("The Manager could not place the %s %r on the floor map. Known locations: %s; or give a cell like [x, y] with x 0-%d and y 0-%d." % (
        what, value, ", ".join(sorted(LOCATIONS)), GRID_W - 1, GRID_H - 1))


def call_groq_json(model, system, user, max_tokens=900, temperature=0.2):
    """One JSON-mode Groq call used for Manager analysis. Retries a rejected generation, never invents a reply."""
    payload = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    started = time.perf_counter()
    for attempt in range(3):
        try:
            response = groq_request("/chat/completions", payload)
            break
        except ModelOutputError:
            if attempt == 2:
                raise
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelOutputError("Groq response did not contain a chat completion.")
    usage = response.get("usage") or {}
    return {"content": content, "tokens": int(usage.get("total_tokens", 0) or 0), "elapsed": time.perf_counter() - started}


class Warehouse:
    """Persistent dispatch world: the three RobotAgents, the Manager, the Monitor, the blackboard and the hazards."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.robots = [RobotAgent("R1", 24, (1, 1)), RobotAgent("R2", 86, (6, 2)), RobotAgent("R3", 73, (10, 6))]
        self.manager = ManagerAgent(load_lessons())   # episodic memory survives a world reset
        self.monitor = MonitorAgent()
        self.hazards = {tuple(cell) for cell in HIDDEN_HAZARDS_DEFAULT}   # true hazards; robots only know what they sense or are told
        self.tick = 0
        self.counter = 0
        self.events = []
        self.sink = None

    def robot(self, robot_id):
        return next(item for item in self.robots if item.robot_id == robot_id)

    def shared_cells(self):
        return [tuple(entry["cell"]) for entry in self.manager.blackboard if entry["type"] == "blocked-aisle"]

    def known_cells(self):
        cells = set(self.shared_cells())
        for robot in self.robots:
            cells |= robot.private_map
        return sorted(cells)

    def hidden_cells(self):
        return sorted(self.hazards - set(self.known_cells()))

    def emit(self, sender, kind, message, style="", extra=None):
        event = {"sender": sender, "type": kind, "message": message, "kind": style, "tick": self.tick,
                 "robots": [robot.snapshot() for robot in self.robots], "blocked": [list(cell) for cell in self.known_cells()],
                 "hidden": [list(cell) for cell in self.hidden_cells()], **(extra or {})}
        self.events.append(event)
        if kind != "MOVE":
            save_event({"type": "agent-message", "message": "%s: %s" % (sender, message[:300])})
        if self.sink:
            self.sink(event)
        return event

    def post_hazard(self, cell, source):
        """Put a hazard on the shared blackboard (short-term memory). Returns False if it was already there."""
        cell = tuple(cell)
        if cell in self.shared_cells():
            return False
        self.manager.blackboard.append({"type": "blocked-aisle", "cell": list(cell), "source": source})
        return True

    def snapshot(self):
        return {"robots": [robot.snapshot() for robot in self.robots], "blocked": [list(c) for c in self.known_cells()], "hidden": [list(c) for c in self.hidden_cells()],
                "blackboard": self.manager.blackboard, "policy": self.manager.policy(), "locations": {k: list(v) for k, v in LOCATIONS.items()},
                "lessons": load_lessons()[-5:], "grid": [GRID_W, GRID_H]}

    # -- assessment ---------------------------------------------------------------------------------------------------
    def case_for(self, job):
        """The Manager retrieves every robot's state and turns it into the observation set the reasoning methods see."""
        shared = self.shared_cells()
        robots = []
        for robot in self.robots:
            facts = robot.assess(job, shared)
            entry = {"id": facts["id"], "position": facts["position"], "battery": facts["battery"], "load": facts["load"], "status": facts["status"],
                     "distance": facts["steps"] if facts["steps"] is not None else facts["directSteps"], "energy": facts["energy"],
                     "detourSteps": facts["detour"], "routeSafe": facts["reachable"], "available": facts["available"], "privateMap": facts["privateMap"]}
            if not facts["reachable"]:
                entry["blocked"] = True
            if not facts["available"]:
                entry["broken"] = True
            robots.append(entry)
        return {"id": job["id"], "description": job["description"], "task": job["description"], "urgency": job["urgency"],
                "pickup": list(job["pickup"]) if job.get("pickup") else None, "destination": list(job["destination"]),
                "robots": robots, "energy": min(item["energy"] for item in robots), "blocked": [],
                "blackboard": [list(cell) for cell in shared], "rules": DISPATCH_RULES}

    def fleet_report(self, case):
        """Deterministic per-robot facts plus the hard-constraint check, shown next to the model's own assessment."""
        report = []
        for robot in case["robots"]:
            report.append({**{key: robot[key] for key in ("id", "position", "battery", "load", "status", "distance", "energy", "detourSteps", "routeSafe", "available")},
                           "violations": robot_violations(case, robot)})
        return report

    # -- execution ----------------------------------------------------------------------------------------------------
    def _share(self, robot, cells):
        for cell in cells:
            self.emit(robot.robot_id, "OBSERVE", "Sensor radius 2 detected blocked cell %s; private map updated." % (cell,))
            if self.post_hazard(cell, robot.robot_id):
                self.emit(robot.robot_id, "BROADCAST", "Hazard alert: cell %s is blocked; broadcasting to the fleet." % (cell,), "broadcast")
                self.emit("Monitor", "BLACKBOARD", "Added hazard %s to shared short-term memory and alerted the other robots." % (cell,))

    def _fail(self, robot, kind, reason):
        robot.load = max(0, robot.load - 1)
        robot.status = "Out of service" if kind == "battery" else "Idle"
        self.emit(robot.robot_id, "FAILURE", reason, "failure")
        return {"ok": False, "robot": robot.robot_id, "kind": kind, "reason": reason, "battery": robot.battery, "position": list(robot.position)}

    def execute(self, robot, job):
        """The selected robot drives its route, sensing hazards as it goes; the Monitor tracks progress and failures."""
        remaining = job_legs(job)
        path = robot.plan(remaining, self.shared_cells())
        if path is None:
            return self._fail(robot, "route", "%s found no route around the known hazards." % robot.robot_id)
        robot.status = "Delivering"
        robot.load += 1
        planned = len(path) - 1
        self.tick += 1
        self.emit(robot.robot_id, "EXECUTE", "Starting %s: %d-step route, %d%% battery." % (job["id"], planned, robot.battery))
        self.emit("Monitor", "TRACK", "Tracking %s on %s: planned %d steps." % (job["id"], robot.robot_id, planned))
        index, moved, half_reported = 1, 0, False
        handling = job["packages"] * HANDLING_COST
        while True:
            self._share(robot, robot.observe(self.hazards))
            if tuple(robot.position) == remaining[0]:
                remaining.pop(0)
                if not remaining:
                    break
                self.emit(robot.robot_id, "PICKUP", "Picked up %d package(s) at %s." % (job["packages"], tuple(robot.position)))
                path, index = robot.plan(remaining, self.shared_cells()), 1
                if path is None:
                    return self._fail(robot, "route", "%s has no route from the pickup to the destination around the known hazards." % robot.robot_id)
                continue
            known = robot.known_cells(self.shared_cells())
            if any(cell in known for cell in path[index:]):
                path = robot.plan(remaining, self.shared_cells())
                if path is None:
                    return self._fail(robot, "route", "%s stopped at %s: no route to the destination around the hazards it now knows." % (robot.robot_id, tuple(robot.position)))
                need = (len(path) - 1) * STEP_COST + handling
                self.emit(robot.robot_id, "REPLAN", "Replanned around a newly known hazard: %d steps left, %d energy needed, %d%% battery." % (len(path) - 1, need, robot.battery))
                if need > robot.battery:
                    return self._fail(robot, "energy", "%s aborted at %s: the detour needs %d energy but only %d%% battery remains." % (robot.robot_id, tuple(robot.position), need, robot.battery))
                index = 1
                continue
            if robot.battery < STEP_COST:
                return self._fail(robot, "battery", "%s ran out of battery at %s." % (robot.robot_id, tuple(robot.position)))
            robot.position = path[index]
            robot.battery -= STEP_COST
            index += 1
            moved += 1
            self.emit(robot.robot_id, "MOVE", "-> %s · battery %d%%" % (tuple(robot.position), robot.battery))
            if not half_reported and planned >= 4 and moved >= planned // 2:
                half_reported = True
                self.emit("Monitor", "TRACK", "%s is %d of %d steps into %s; battery %d%%." % (robot.robot_id, moved, planned, job["id"], robot.battery))
        robot.battery = max(0, robot.battery - handling)
        robot.status = "Idle"
        robot.load = max(0, robot.load - 1)
        self.emit(robot.robot_id, "DELIVERED", "%s delivered at %s; battery %d%%." % (job["id"], tuple(job["destination"]), robot.battery))
        self.emit("Monitor", "TRACK", "%s completed %s." % (robot.robot_id, job["id"]))
        return {"ok": True, "robot": robot.robot_id, "kind": "", "reason": "Delivered.", "battery": robot.battery, "position": list(robot.position)}


WORLD = Warehouse()


METHOD_WHEN = {
    "zero-shot": "simple, low-risk request where one robot is obviously fine; no reasoning trace is produced",
    "input-output": "trivial request only; answer-only with no visible reasoning, so it is a poor fit when a constraint such as battery or a blocked route could decide the outcome",
    "cot": "a single delivery where a few factors (battery vs route energy, distance, load) must be compared in order",
    "few-shot": "a battery-feasibility decision where a worked example helps the model apply the reserve rule correctly",
    "self-consistency": "ambiguous or close calls between robots, or an important delivery where one answer should be cross-checked by voting",
    "tree-of-thought": "several competing options or trade-offs (many blocked cells, several jobs, urgency against battery risk)",
    "react": "uncertain or risky routes where inspecting robot state and route energy before deciding is valuable",
    "react-reflection": "high-risk or previously failed situations where a violated constraint should trigger a revision",
}


def method_menu(with_guidance=False):
    if with_guidance:
        return "\n".join("- %s (%s; %s): %s. Best for: %s." % (key, METHODS[key], METHOD_COSTS[key], METHOD_RATIONALES[key].rstrip("."), METHOD_WHEN[key]) for key in METHODS)
    return "\n".join("- %s (%s; %s): %s" % (key, METHODS[key], METHOD_COSTS[key], METHOD_RATIONALES[key]) for key in METHODS)


def analyze_task(world, model, task, auto):
    """The Manager Agent's first step: a real Groq call that turns the request into structured jobs (and, in Auto, picks a technique)."""
    system = ("You are the Manager Agent of a warehouse with three robots R1, R2, R3. Convert the operator's natural-language request into structured jobs. "
              "Use only the known locations given, or explicit [x, y] cells. Return one JSON object with keys: "
              "\"analysis\" (2-4 sentences: what the operator needs, urgency, constraints and risks such as blocked routes or several deliveries), "
              "\"urgency\" (normal or urgent), "
              "\"jobs\" (array of at most %d objects, one per separate delivery, each with description, pickup, destination (location), packages (integer >= 1) and urgency; "
              "pickup must be null unless the operator explicitly names where the packages are collected, never invent one), "
              "\"blocked_cells\" (array of locations or [x, y] cells that the operator reports as blocked; empty if none)." % MAX_JOBS)
    if auto:
        system += (" Also include \"method\" (exactly one id from the technique list) and \"method_reason\" (1-3 sentences explaining why this technique suits THIS request, "
                   "referring to its urgency, difficulty, route risk and the technique's cost). Techniques:\n" + method_menu(True) +
                   "\nChoose by matching the request to each technique's 'Best for' line. Weigh the risk of a wrong robot (low battery, blocked or hazardous routes, urgency, several jobs) against cost; "
                   "the daily Groq quota is limited, but do not default to a cheap technique when the request is risky or has competing options, and use the plain baselines only for genuinely simple requests.")
    system += " Never choose a robot; robot selection is a later step."
    user = json.dumps({
        "operatorRequest": task,
        "knownLocations": {name: list(cell) for name, cell in LOCATIONS.items()},
        "floor": "x 0-%d, y 0-%d; shelving blocks movement" % (GRID_W - 1, GRID_H - 1),
        "fleetNow": [{"id": r.robot_id, "position": list(r.position), "battery": r.battery, "status": r.status} for r in world.robots],
        "blackboardHazards": [list(cell) for cell in world.shared_cells()],
        "episodicLessons": [item["lesson"] for item in load_lessons()[-3:]],
    }, separators=(",", ":"))
    reply = call_groq_json(model, system, user, max_tokens=1100)
    data = parse_model_json(reply["content"])
    jobs_raw = data.get("jobs")
    if not isinstance(jobs_raw, list) or not jobs_raw:
        raise DispatchInputError("The Manager did not find a deliverable job in that request. Its analysis: %s" % str(data.get("analysis", "(none)"))[:400])
    if len(jobs_raw) > MAX_JOBS:
        raise DispatchInputError("That request contains more than %d separate deliveries. Please send them in smaller batches." % MAX_JOBS)
    jobs = []
    for item in jobs_raw:
        if not isinstance(item, dict):
            raise ModelOutputError("The Manager's job list was malformed.")
        destination = resolve_location(item.get("destination"), "destination")
        pickup = resolve_location(item["pickup"], "pickup") if item.get("pickup") else None
        packages = item.get("packages", 1)
        packages = packages if isinstance(packages, int) and not isinstance(packages, bool) and 1 <= packages <= 20 else 1
        urgency = "urgent" if str(item.get("urgency", data.get("urgency", "normal"))).lower() == "urgent" else "normal"
        world.counter += 1
        jobs.append({"id": "J-%d" % world.counter, "description": str(item.get("description") or task)[:200], "pickup": pickup, "destination": destination,
                     "packages": packages, "urgency": urgency})
    blocked = []
    for value in data.get("blocked_cells") or []:
        cell = resolve_location(value, "blocked cell")
        if cell not in blocked:
            blocked.append(cell)
    return {"analysis": str(data.get("analysis", "")), "urgency": "urgent" if str(data.get("urgency", "")).lower() == "urgent" else "normal", "jobs": jobs,
            "blockedCells": blocked, "method": data.get("method"), "methodReason": str(data.get("method_reason", "")), "calls": 1, "tokens": reply["tokens"],
            "seconds": round(reply["elapsed"], 3), "raw": reply["content"][:2500]}


def decide_robot(world, model, method, job, memory, feedback=None):
    """Run the chosen reasoning technique on the current fleet state, then enforce the hard constraints.

    A choice that breaks a rule (battery reserve, blocked route, out of service) is sent back to the model with the
    environment's feedback, up to CONSTRAINT_RETRIES times. The Manager never dispatches a robot that fails the check.
    """
    case = world.case_for(job)
    results, checks = [], []
    result = reason_for_case(model, method, case, memory=memory, feedback=feedback, explain=True)
    results.append(result)
    while result["choice"] != "ERROR":
        report = environment_feedback(case, result["choice"])
        if not report:
            break
        checks.append({"choice": result["choice"], "feedback": report})
        if len(checks) > CONSTRAINT_RETRIES:
            break
        retry_feedback = ((feedback + " ") if feedback else "") + "Constraint check rejected your choice %s. %s Reconsider with the same technique." % (result["choice"], report)
        result = reason_for_case(model, method, case, memory=memory, feedback=retry_feedback, explain=True)
        results.append(result)
    final = results[-1]
    details = final.get("details") or {}
    evaluations = details.get("evaluations") if isinstance(details.get("evaluations"), dict) else {}
    rejected = details.get("rejected") if isinstance(details.get("rejected"), dict) else {}
    unsafe = final["choice"] not in ("ERROR", "NONE") and bool(environment_feedback(case, final["choice"]))
    return {
        "case": case, "fleet": world.fleet_report(case), "method": method, "choice": final["choice"], "reason": final["reason"],
        "evaluations": {str(k): str(v) for k, v in evaluations.items()}, "rejected": {str(k): str(v) for k, v in rejected.items()},
        "lesson": final.get("lesson", ""), "error": final.get("error", ""), "constraintChecks": checks, "blockedByConstraintCheck": unsafe,
        "calls": sum(item["calls"] for item in results), "tokens": sum(item["tokens"] for item in results),
        "seconds": round(sum(item["timeSeconds"] for item in results), 3), "reflections": details.get("reflections", []),
        "trace": [text[:1800] for item in results for text in item["raw"]][:12],
    }


def failure_lesson(failure, job):
    """The Monitor's factual lesson, used only when the model supplies none."""
    if failure["kind"] in ("battery", "energy"):
        return ("%s failed %s because the route energy exceeded what its battery could deliver. Compare each robot's battery with its full route energy, including detours around "
                "hazards that are not yet reported, before assigning." % (failure["robot"], job["id"])), BATTERY_TAG
    return ("%s failed %s because a hazard blocked its route. Check the blackboard and each robot's private map for reachability before assigning, and prefer a robot "
            "with a safe route." % (failure["robot"], job["id"])), ROUTE_TAG


def dispatch_task(world, model, task, method, progress=None):
    """Full workflow for one operator request. Returns the transparency record shown to the operator."""
    progress = progress or (lambda text: None)
    task = str(task or "").strip()
    if not 3 <= len(task) <= TASK_MAX_CHARS:
        raise DispatchInputError("Describe the task in 3-%d characters." % TASK_MAX_CHARS)
    if not model:
        raise DispatchInputError("Enter a Groq model ID before sending a task.")
    auto = method == "auto"
    if not auto and method not in METHODS:
        raise DispatchInputError("Choose Auto or a supported reasoning method.")
    started = time.perf_counter()
    world.tick += 1
    world.emit("User", "TASK", task[:240])
    progress("The Manager is analysing the task")
    analysis = analyze_task(world, model, task, auto)
    totals = {"calls": analysis["calls"], "tokens": analysis["tokens"]}
    world.emit("Manager", "ANALYZE", "%d job(s): %s" % (len(analysis["jobs"]), "; ".join("%s: %s" % (j["id"], j["description"][:60]) for j in analysis["jobs"])),
               extra={"targets": [list(j["destination"]) for j in analysis["jobs"]]})
    for cell in analysis["blockedCells"]:
        world.hazards.add(tuple(cell))
        if world.post_hazard(cell, "operator"):
            world.emit("Manager", "BLACKBOARD", "Operator reported cell %s blocked; added to the shared blackboard." % (cell,), "broadcast")

    if auto:
        chosen = analysis["method"] if analysis["method"] in METHODS else None
        if chosen:
            technique = {"id": chosen, "name": METHODS[chosen], "mode": "auto", "why": analysis["methodReason"] or "The model gave no reason.", "whySource": "Groq (Manager analysis response)"}
        else:
            technique = {"id": "cot", "name": METHODS["cot"], "mode": "auto", "whySource": "fallback",
                         "why": "The model's suggested technique %r is not one of the supported methods, so the Manager fell back to Chain of Thought, the cheapest technique with visible steps." % (analysis["method"],)}
    else:
        technique = {"id": method, "name": METHODS[method], "mode": "manual", "why": "Selected manually by the operator. " + METHOD_RATIONALES[method], "whySource": "operator"}
    world.emit("Manager", "METHOD", "Reasoning technique: %s (%s)." % (technique["name"], technique["mode"]))

    job_records = []
    for job in analysis["jobs"]:
        record = {"job": {**job, "pickup": list(job["pickup"]) if job["pickup"] else None, "destination": list(job["destination"])}, "attempts": [], "status": "unassigned",
                  "robot": None, "reason": "", "rejections": {}, "calls": 0, "tokens": 0}
        feedback = None
        pending_failure = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            progress("%s: collecting robot state and deciding (attempt %d)" % (job["id"], attempt))
            world.tick += 1
            case = world.case_for(job)
            world.emit("Manager", "REQUEST", "Call for bids on %s (%s): %d package(s), %s." % (job["id"], job["description"][:50], job["packages"], job["urgency"]))
            for robot in case["robots"]:
                problems = robot_violations(case, robot)
                if problems:
                    world.emit(robot["id"], "BID", "Decline: %s." % "; ".join(problems))
                else:
                    world.emit(robot["id"], "BID", "Bid: %d steps (detour %+d), route energy %d, battery %d%%, load %d." % (robot["distance"], robot["detourSteps"] or 0, robot["energy"], robot["battery"], robot["load"]))
            memory = {"shortTerm": [event["sender"] + ": " + event["message"] for event in world.events[-12:] if event["type"] != "MOVE"][-6:],
                      "episodic": [item["lesson"] for item in load_lessons()[-3:]]}
            decision = decide_robot(world, model, technique["id"], job, memory, feedback)
            totals["calls"] += decision["calls"]
            totals["tokens"] += decision["tokens"]
            record["calls"] += decision["calls"]
            record["tokens"] += decision["tokens"]
            attempt_record = {"attempt": attempt, "decision": decision, "execution": None, "feedback": feedback}
            record["attempts"].append(attempt_record)
            if pending_failure is not None:
                # Reflection on the previous failure: the model's own lesson if it gave one, otherwise the Monitor's factual lesson.
                lesson, tag, source = decision["lesson"], pending_failure["tag"], "live model reflection"
                if not lesson.strip():
                    lesson, tag = pending_failure["lesson"], pending_failure["tag"]
                    source = "monitor feedback"
                entry = add_lesson(lesson[:500], source, tag)
                changed = world.manager.learn(load_lessons())
                attempt_record["lesson"] = {"text": entry["lesson"], "source": source, "tag": tag, "policyChanged": changed, "policy": world.manager.policy()}
                world.emit("Manager", "REFLECT", "Reflected on %s's failure and saved a lesson (%s); policy reloaded: %s." % (pending_failure["robot"], source, world.manager.policy()), "reflection")
                pending_failure = None
            if decision["choice"] in ("ERROR", "INVALID") or decision["blockedByConstraintCheck"]:
                record["status"] = "model-error" if decision["choice"] == "ERROR" else "blocked-by-constraints"
                record["reason"] = decision["error"] or "The model's choice kept violating hard constraints, so the Manager refused to dispatch it."
                world.emit("Manager", "NO ASSIGNMENT", record["reason"][:200], "failure")
                break
            if decision["choice"] == "NONE":
                record["status"] = "unassigned"
                record["reason"] = decision["reason"] or "No robot can safely take this task."
                world.emit("Manager", "NO ASSIGNMENT", "No robot can safely take %s: %s" % (job["id"], record["reason"][:160]), "failure")
                break
            robot = world.robot(decision["choice"])
            world.emit("Manager", "DIRECT", "%s assigned to %s using %s. %s" % (job["id"], robot.robot_id, technique["name"], decision["reason"][:180]))
            progress("%s: %s is executing" % (job["id"], robot.robot_id))
            outcome = world.execute(robot, job)
            attempt_record["execution"] = outcome
            if outcome["ok"]:
                record["status"] = "completed"
                record["reason"] = decision["reason"]
                break
            # failure: the Monitor reports it and the Manager reconsiders with the updated state
            world.emit("Monitor", "BROADCAST", "Failure on %s: %s" % (job["id"], outcome["reason"]), "broadcast")
            lesson_text, tag = failure_lesson(outcome, job)
            pending_failure = {"robot": outcome["robot"], "tag": tag, "lesson": lesson_text}
            feedback = "Attempt %d failed: %s %s is now at %s with battery %d%%. Robot states and hazards below are updated; reconsider the assignment." % (
                attempt, outcome["reason"], outcome["robot"], tuple(outcome["position"]), outcome["battery"])
            record["status"] = "failed"
            record["reason"] = outcome["reason"]
            if attempt == MAX_ATTEMPTS:
                # no further decision call will carry a model lesson, so store the Monitor's factual lesson now
                entry = add_lesson(lesson_text, "monitor feedback", tag)
                world.manager.learn(load_lessons())
                attempt_record["lesson"] = {"text": entry["lesson"], "source": "monitor feedback", "tag": tag, "policyChanged": False, "policy": world.manager.policy()}
                world.emit("Manager", "REFLECT", "Out of attempts for %s; saved the Monitor's lesson; policy: %s." % (job["id"], world.manager.policy()), "reflection")
        final_attempt = record["attempts"][-1]["decision"]
        chosen_id = final_attempt["choice"]
        record["robot"] = chosen_id if chosen_id not in ("NONE", "ERROR", "INVALID") else None
        record["rejections"] = {}
        for item in final_attempt["fleet"]:
            if item["id"] != chosen_id:
                record["rejections"][item["id"]] = {"modelReason": final_attempt["rejected"].get(item["id"]) or final_attempt["evaluations"].get(item["id"]) or "",
                                                    "violations": item["violations"]}
        job_records.append(record)
    statuses = [item["status"] for item in job_records]
    overall = "completed" if all(s == "completed" for s in statuses) else "partial" if any(s == "completed" for s in statuses) else "failed"
    world.emit("Manager", "SUMMARY", "Request %s: %d of %d job(s) completed." % (overall, statuses.count("completed"), len(statuses)))
    result = {"task": task, "analysis": {key: analysis[key] for key in ("analysis", "urgency", "blockedCells", "calls", "tokens", "seconds")},
              "technique": technique, "jobs": job_records, "status": overall,
              "totals": {**totals, "seconds": round(time.perf_counter() - started, 2)}, "policy": world.manager.policy(), "world": world.snapshot(), "model": model}
    try:
        DISPATCH_HISTORY_PATH.write_text(json.dumps(result), encoding="utf-8")
    except OSError:
        pass
    save_event({"type": "dispatch", "status": overall, "technique": technique["id"], "jobs": len(job_records), "calls": totals["calls"], "tokens": totals["tokens"]})
    return result


DISPATCH = {"running": False, "phase": "", "events": [], "result": None, "error": "", "task": "", "clarification": ""}
DISPATCH_STATE_LOCK = threading.Lock()


def run_dispatch_job(task, method, model):
    def progress(text):
        with DISPATCH_STATE_LOCK:
            DISPATCH["phase"] = text

    try:
        with DISPATCH_LOCK:
            WORLD.sink = lambda event: DISPATCH["events"].append(event)
            try:
                result = dispatch_task(WORLD, model, task, method, progress)
            finally:
                WORLD.sink = None
        with DISPATCH_STATE_LOCK:
            DISPATCH["result"] = result
    except DispatchInputError as error:
        with DISPATCH_STATE_LOCK:
            DISPATCH["clarification"] = str(error)
    except (RuntimeError, ValueError) as error:
        save_event({"type": "error", "message": str(error)})
        with DISPATCH_STATE_LOCK:
            DISPATCH["error"] = str(error)
    except Exception as error:  # never leave the UI waiting on a crashed worker
        save_event({"type": "error", "message": "Dispatch crashed: %s" % error})
        with DISPATCH_STATE_LOCK:
            DISPATCH["error"] = "Dispatch failed unexpectedly: %s" % error
    finally:
        with DISPATCH_STATE_LOCK:
            DISPATCH["running"] = False
            DISPATCH["phase"] = ""


def start_dispatch(task, method, model):
    with DISPATCH_STATE_LOCK:
        if DISPATCH["running"]:
            return False
        DISPATCH.update({"running": True, "phase": "starting", "events": [], "result": None, "error": "", "clarification": "", "task": str(task)[:TASK_MAX_CHARS]})
    threading.Thread(target=run_dispatch_job, args=(task, method, model), daemon=True).start()
    return True


def dispatch_snapshot(since=0):
    with DISPATCH_STATE_LOCK:
        events = DISPATCH["events"]
        return {"running": DISPATCH["running"], "phase": DISPATCH["phase"], "events": events[since:], "next": len(events), "result": DISPATCH["result"],
                "error": DISPATCH["error"], "clarification": DISPATCH["clarification"], "task": DISPATCH["task"]}


def world_control(path, data):
    """Simulation setup controls (initial conditions), not robot selection: reset, battery/service state, hidden hazards."""
    with DISPATCH_LOCK:
        if path == "/api/world/reset":
            WORLD.reset()
            with DISPATCH_STATE_LOCK:
                DISPATCH.update({"events": [], "result": None, "error": "", "clarification": "", "task": ""})
            return 200, WORLD.snapshot()
        if path == "/api/world/robot":
            robot_id = str(data.get("id", ""))
            if robot_id not in ("R1", "R2", "R3"):
                return 400, {"error": "Unknown robot."}
            robot = WORLD.robot(robot_id)
            if "battery" in data:
                battery = data["battery"]
                if isinstance(battery, bool) or not isinstance(battery, (int, float)) or not 0 <= battery <= 100:
                    return 400, {"error": "Battery must be a number from 0 to 100."}
                robot.battery = int(battery)
            if "status" in data:
                if data["status"] not in ("Idle", "Out of service"):
                    return 400, {"error": "Status must be Idle or Out of service."}
                robot.status = data["status"]
            save_event({"type": "world", "message": "Fleet setup changed for %s." % robot_id})
            return 200, WORLD.snapshot()
        cell = (data.get("x"), data.get("y"))
        if any(isinstance(v, bool) or not isinstance(v, int) for v in cell) or not in_grid(cell):
            return 400, {"error": "Hazard cell must be integers inside the %d x %d floor." % (GRID_W, GRID_H)}
        cell = (int(cell[0]), int(cell[1]))
        if data.get("op") == "remove":
            WORLD.hazards.discard(cell)
            WORLD.manager.blackboard = [e for e in WORLD.manager.blackboard if tuple(e["cell"]) != cell]
            for robot in WORLD.robots:
                robot.private_map.discard(cell)
        else:
            WORLD.hazards.add(cell)   # hidden: no robot knows until it senses it or someone reports it
        save_event({"type": "world", "message": "Hazard setup changed at %s." % (cell,)})
        return 200, WORLD.snapshot()


BENCH_STORE_PATH = ROOT / "benchmark_results.jsonl"
BENCH = {"running": False, "cancel": False, "results": [], "error": "", "done": 0, "total": 0, "current": "", "model": "", "repeats": 0, "finished": False, "reportAvailable": False, "resumed": 0}
BENCH_LOCK = threading.Lock()
LEAN_FIELDS_DROPPED = ("raw", "details")


def load_saved_results(model=None):
    rows = []
    try:
        for line in BENCH_STORE_PATH.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and (model is None or row.get("model") == model):
                rows.append(row)
    except OSError:
        pass
    return rows


def append_saved_result(model, result):
    row = {key: value for key, value in result.items() if key not in LEAN_FIELDS_DROPPED}
    row["model"] = model
    with LOCK:
        with BENCH_STORE_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def clear_saved_results():
    with LOCK:
        try:
            BENCH_STORE_PATH.unlink()
        except OSError:
            pass


def bench_snapshot():
    with BENCH_LOCK:
        snap = {key: value for key, value in BENCH.items() if key != "results"}
        # raw model text and details stay server-side to keep polling responses small
        snap["results"] = [{key: value for key, value in row.items() if key not in LEAN_FIELDS_DROPPED} for row in BENCH["results"]]
    snap["savedRuns"] = len(load_saved_results())
    return snap


def run_benchmark_job(model, repeats):
    """Runs sequentially in a background thread so a long, rate-limited benchmark never holds one HTTP request open.

    Every completed run is saved immediately, and runs already saved for this model are skipped, so a daily-limit stop
    or a closed browser costs nothing: start the benchmark again and it resumes where it stopped.
    """
    try:
        for case in CASES:
            for repeat in range(repeats):
                for method in METHODS:
                    with BENCH_LOCK:
                        if BENCH["cancel"]:
                            BENCH["error"] = "Benchmark stopped by the user. Completed measurements were kept."
                            return
                        if any(row["caseId"] == case["id"] and row["method"] == method and row.get("repeat") == repeat + 1 for row in BENCH["results"]):
                            continue
                        BENCH["current"] = "%s · %s · repeat %d" % (case["id"], METHODS[method], repeat + 1)
                    try:
                        result = reason_for_case(model, method, case)
                    except (RuntimeError, ValueError) as error:
                        # Credentials, network, daily limit or exhausted retries: keep what was measured and stop honestly.
                        with BENCH_LOCK:
                            BENCH["error"] = str(error)
                        save_event({"type": "error", "message": str(error)})
                        return
                    result["repeat"] = repeat + 1
                    append_saved_result(model, result)
                    with BENCH_LOCK:
                        BENCH["results"].append(result)
                        BENCH["done"] += 1
                    save_event({"type": "benchmark", "method": method, "case": case["id"], "repeat": repeat + 1, "correct": result["correct"], "calls": result["calls"], "tokens": result["tokens"], "error": result["error"]})
    finally:
        with BENCH_LOCK:
            results = list(BENCH["results"])
        try:
            BENCH["reportAvailable"] = bool(results) and bool(create_report(results, model, repeats))
        except Exception as error:  # report problems must not leave the job stuck in "running"
            save_event({"type": "error", "message": "Report generation failed: %s" % error})
        with BENCH_LOCK:
            BENCH["running"] = False
            BENCH["finished"] = True
            BENCH["current"] = ""


def start_benchmark(model, repeats):
    saved = [row for row in load_saved_results(model) if isinstance(row.get("repeat"), int) and row["repeat"] <= repeats and row.get("method") in METHODS]
    unique = {}
    for row in saved:
        unique[(row["caseId"], row["method"], row["repeat"])] = row
    with BENCH_LOCK:
        if BENCH["running"]:
            return None
        BENCH.update({"running": True, "cancel": False, "results": list(unique.values()), "error": "", "done": len(unique), "total": len(CASES) * len(METHODS) * repeats,
                      "current": "starting", "model": model, "repeats": repeats, "finished": False, "reportAvailable": False, "resumed": len(unique)})
    threading.Thread(target=run_benchmark_job, args=(model, repeats), daemon=True).start()
    return len(unique)


class Handler(BaseHTTPRequestHandler):
    server_version = "WarehouseMAS/1.0"

    def log_message(self, fmt, *args):
        # Never log headers, bodies, or credentials.
        print("%s - %s" % (self.address_string(), fmt % args))

    def send_json(self, status, data):
        encoded = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY:
            raise ValueError("Request body is too large.")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Request must be a JSON object.")
        return data

    def do_GET(self):
        global API_KEY
        path = urlparse(self.path).path
        if path == "/api/status":
            return self.send_json(200, {
                "keyConfigured": bool(refresh_api_key()),
                "configuredModel": load_env_value("GROQ_MODEL"),
                "lessons": load_lessons(),
            })
        if path == "/api/demo":
            session = parse_qs(urlparse(self.path).query).get("session", ["fresh"])[0]
            if session not in ("fresh", "continue"):
                return self.send_json(400, {"error": "session must be fresh or continue."})
            result = run_guided_simulation(session)
            try:
                LAST_DEMO_PATH.write_text(json.dumps(result), encoding="utf-8")
            except OSError:
                pass
            for event in result["events"]:
                save_event({"type": "agent-message", "message": "%s: %s" % (event["sender"], event["message"])})
            save_event({"type": "lesson", "source": "guided-demo reflection", "message": result["lesson"]})
            return self.send_json(200, result)
        if path == "/api/compare/status":
            return self.send_json(200, bench_snapshot())
        if path == "/api/world":
            with DISPATCH_STATE_LOCK:
                running = DISPATCH["running"]
            return self.send_json(200, {**WORLD.snapshot(), "dispatchRunning": running})
        if path == "/api/dispatch/status":
            try:
                since = max(0, int(parse_qs(urlparse(self.path).query).get("since", ["0"])[0]))
            except ValueError:
                since = 0
            return self.send_json(200, dispatch_snapshot(since))
        if path == "/api/logs":
            try:
                lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[-200:]
            except OSError:
                lines = []
            return self.send_json(200, {"events": [json.loads(line) for line in lines]})
        if path == "/api/report":
            if not REPORT_PATH.exists():
                return self.send_json(404, {"error": "Run a real comparison before generating a report."})
            return self.send_json(200, {"html": REPORT_PATH.read_text(encoding="utf-8")})
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        file_path = WEB / ("index.html" if path == "/" else path.lstrip("/"))
        try:
            resolved = file_path.resolve()
            if WEB.resolve() not in resolved.parents and resolved != WEB.resolve():
                raise OSError("Invalid path")
            content = resolved.read_bytes()
        except OSError:
            self.send_error(404)
            return
        content_type = "text/html; charset=utf-8" if resolved.suffix == ".html" else "text/css; charset=utf-8" if resolved.suffix == ".css" else "application/javascript; charset=utf-8" if resolved.suffix == ".js" else "image/svg+xml" if resolved.suffix == ".svg" else "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self):
        global API_KEY
        path = urlparse(self.path).path
        try:
            data = self.read_json()
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as error:
            return self.send_json(400, {"error": "Invalid request: %s" % error})
        if path == "/api/key":
            key = str(data.get("key", "")).strip()
            if not key:
                return self.send_json(400, {"error": "Enter a Groq API key."})
            if "\n" in key or "\r" in key or "\x00" in key:
                return self.send_json(400, {"error": "API key must be a single line of text."})
            # Keep the key server-side and restrict the local config file to the current user where supported.
            with LOCK:
                key_line = 'GROQ_API_KEY="%s"' % key.replace("\\", "\\\\").replace('"', '\\"')
                try:
                    existing = ENV_PATH.read_text(encoding="utf-8").splitlines()
                except OSError:
                    existing = []
                # Replace only the key line so GROQ_MODEL / LLM_PROVIDER in .env survive.
                kept = [line for line in existing if not line.strip().startswith("GROQ_API_KEY")]
                ENV_PATH.write_text("\n".join([key_line] + kept) + "\n", encoding="utf-8")
                try:
                    os.chmod(ENV_PATH, 0o600)
                except OSError:
                    pass
                API_KEY = key
            save_event({"type": "configuration", "message": "Groq API key saved (value redacted)."})
            return self.send_json(200, {"ok": True})
        if path == "/api/reason":
            try:
                method = data.get("method")
                model = str(data.get("model", ""))
                case = data.get("case")
                if method not in METHODS:
                    raise ValueError("Choose a supported reasoning method.")
                if not model or not isinstance(case, dict):
                    raise ValueError("A model and test case are required.")
                validate_case(case)
                result = reason_for_case(model, method, case, memory=data.get("memory"), feedback=data.get("feedback"))
                if method == "react-reflection" and result.get("lesson"):
                    add_lesson(result["lesson"][:500], "live model reflection")
                save_event({"type": "reasoning", "method": method, "model": model, "case": case.get("id", "custom"), "choice": result["choice"], "correct": result["correct"], "calls": result["calls"], "tokens": result["tokens"], "reflectionRounds": result["reflectionRounds"], "error": result["error"]})
                return self.send_json(200, result)
            except (RuntimeError, ValueError) as error:
                save_event({"type": "error", "message": str(error)})
                return self.send_json(400, {"error": str(error)})
        if path == "/api/dispatch":
            task = str(data.get("task", "")).strip()
            method = str(data.get("method", "auto"))
            model = str(data.get("model", "")).strip()
            if not 3 <= len(task) <= TASK_MAX_CHARS:
                return self.send_json(400, {"error": "Describe the task in 3-%d characters." % TASK_MAX_CHARS})
            if not model:
                return self.send_json(400, {"error": "Enter a Groq model ID before sending a task."})
            if method != "auto" and method not in METHODS:
                return self.send_json(400, {"error": "Choose Auto or a supported reasoning method."})
            if not refresh_api_key():
                return self.send_json(400, {"error": "Missing Groq API key. Add it in Settings or the project .env file."})
            if not start_dispatch(task, method, model):
                return self.send_json(409, {"error": "The Manager is still working on the previous task."})
            return self.send_json(200, {"started": True})
        if path in ("/api/world/reset", "/api/world/robot", "/api/world/hazard"):
            with DISPATCH_STATE_LOCK:
                if DISPATCH["running"]:
                    return self.send_json(409, {"error": "Wait for the current task to finish before changing the fleet."})
            return self.send_json(*world_control(path, data))
        if path == "/api/compare/stop":
            with BENCH_LOCK:
                BENCH["cancel"] = True
            return self.send_json(200, {"ok": True})
        if path == "/api/compare":
            model = str(data.get("model", ""))
            repeats = data.get("repeats", 1)
            if not model:
                return self.send_json(400, {"error": "Enter a Groq model ID."})
            if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1 or repeats > 3:
                return self.send_json(400, {"error": "Repeats must be between 1 and 3."})
            resumed = start_benchmark(model, repeats)
            if resumed is None:
                return self.send_json(409, {"error": "A benchmark is already running."})
            return self.send_json(200, {"started": True, "resumed": resumed, "total": len(CASES) * len(METHODS) * repeats})
        if path == "/api/benchmark/clear":
            if BENCH["running"]:
                return self.send_json(409, {"error": "Stop the running benchmark first."})
            clear_saved_results()
            with BENCH_LOCK:
                BENCH.update({"results": [], "done": 0, "total": 0, "error": "", "finished": False, "reportAvailable": False, "resumed": 0})
            return self.send_json(200, {"ok": True})
        if path == "/api/clear-lessons":
            save_lessons([])
            return self.send_json(200, {"ok": True})
        if path == "/api/lesson":
            lesson = str(data.get("lesson", "")).strip()
            source = str(data.get("source", "reflection"))[:40]
            if not lesson or len(lesson) > 500:
                return self.send_json(400, {"error": "A lesson of 1–500 characters is required."})
            entry = add_lesson(lesson, source)
            save_event({"type": "lesson", "source": source, "message": lesson})
            return self.send_json(200, {"ok": True, "lesson": entry})
        if path == "/api/log-event":
            event_type = str(data.get("type", "event"))[:30]
            message = str(data.get("message", "")).strip()
            if not message or len(message) > 500:
                return self.send_json(400, {"error": "A message of 1–500 characters is required."})
            save_event({"type": event_type, "message": message})
            return self.send_json(200, {"ok": True})
        self.send_json(404, {"error": "Unknown API endpoint."})


def main():
    host = os.environ.get("WAREHOUSE_HOST", "127.0.0.1")
    port = int(os.environ.get("WAREHOUSE_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    print("Smart Warehouse MAS: http://%s:%d" % (host, port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Smart Warehouse MAS.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

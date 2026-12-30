import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import server


def groq_reply(content):
    return {
        "choices": [{"message": {"content": json.dumps(content)}}],
        "usage": {"total_tokens": 7},
    }


class ReasoningTests(unittest.TestCase):
    def test_manual_model_id_is_sent_without_listing_models(self):
        response = {"choices": [{"message": {"content": '{"choice":"R2","reason":"Feasible."}'}}]}
        with patch.object(server, "groq_request", return_value=response) as request:
            result = server.reason_for_case("manual/model-id", "zero-shot", server.CASES[0])

        payload = request.call_args.args[1]
        self.assertEqual(payload["model"], "manual/model-id")
        self.assertEqual(result["choice"], "R2")

    def test_single_sample_methods_return_parsed_live_choices(self):
        examples = {
            "zero-shot": '{"choice":"R2","reason":"Feasible robot."}',
            "input-output": '{"choice":"R2","reason":"Feasible robot."}',
            "cot": '1. R1 is below reserve.\n2. R2 is feasible.\n{"choice":"R2","reason":"R2 is feasible."}',
            "few-shot": '1. Check battery reserve.\n{"choice":"R2","reason":"R2 is feasible."}',
        }
        for method, content in examples.items():
            with self.subTest(method=method):
                response = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 9}}
                with patch.object(server, "groq_request", return_value=response):
                    result = server.reason_for_case("model-id", method, server.CASES[0])
                self.assertEqual(result["choice"], "R2")
                self.assertEqual(result["calls"], 1)

    def test_self_consistency_uses_five_live_samples_and_majority_vote(self):
        samples = [{"choice": choice, "reason": "sample"} for choice in ["R2", "R2", "R2", "R3", "R3"]]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in samples]) as request:
            result = server.reason_for_case("model-id", "self-consistency", server.CASES[0])

        self.assertEqual(request.call_count, 5)
        self.assertEqual(result["choice"], "R2")
        self.assertEqual(result["calls"], 5)
        self.assertEqual(result["tokens"], 35)

    def test_tree_of_thought_scores_four_branches_and_expands_top_two(self):
        proposals = [
            {"choice": "R1", "score": 20, "reason": "low"},
            {"choice": "R2", "score": 90, "reason": "high"},
            {"choice": "R3", "score": 70, "reason": "mid"},
            {"choice": "R1", "score": 10, "reason": "low"},
            {"choice": "R2", "score": 90, "reason": "expanded"},
            {"choice": "R2", "score": 85, "reason": "expanded"},
            {"choice": "R2", "score": 95, "reason": "R2 is feasible and has the best combined distance and reserve."},
        ]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in proposals]) as request:
            result = server.reason_for_case("model-id", "tree-of-thought", server.CASES[0])

        self.assertEqual(request.call_count, 7)
        self.assertEqual(result["calls"], 7)
        self.assertEqual(result["choice"], "R2")
        self.assertEqual([branch["score"] for branch in result["details"]["branches"][:2]], [90.0, 70.0])
        expansion_prompt = request.call_args_list[4].args[1]["messages"][1]["content"]
        self.assertIn("candidate_branches", expansion_prompt)
        self.assertIn('"score":90.0', expansion_prompt)

    def test_react_carries_observations_forward_until_final(self):
        samples = [
            {"action": "inspect_candidate", "robot_id": "R1", "thought": "Check reserve", "observation": "R1 low", "choice": None},
            {"action": "compare_candidates", "thought": "Compare feasible", "observation": "R2 feasible", "choice": None},
            {"action": "final", "thought": "Select R2", "observation": "Safe", "choice": "R2"},
        ]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in samples]) as request:
            result = server.reason_for_case("model-id", "react", server.CASES[0])

        self.assertEqual(request.call_count, 3)
        self.assertEqual(result["choice"], "R2")
        next_prompt = request.call_args_list[1].args[1]["messages"][1]["content"]
        self.assertIn("Previous ReAct action and observation", next_prompt)
        self.assertIn('"battery":12', next_prompt)
        self.assertIn("tool_result", next_prompt)

    def test_react_stops_after_eight_steps_without_a_final_choice(self):
        sample = {"action": "inspect_candidate", "thought": "Inspect", "observation": "More data needed", "choice": None}
        with patch.object(server, "groq_request", side_effect=[groq_reply(sample) for _ in range(8)]) as request:
            result = server.reason_for_case("model-id", "react", server.CASES[0])

        self.assertEqual(request.call_count, 8)
        self.assertEqual(result["choice"], "ERROR")
        self.assertFalse(result["correct"])
        self.assertIn("8-step limit", result["error"])
        self.assertEqual(result["calls"], 8)

    def test_react_reflection_returns_a_lesson_from_environment_feedback(self):
        samples = [
            {"action": "inspect_candidate", "robot_id": "R1", "thought": "Check the failed bidder", "choice": None},
            {"action": "final", "thought": "Revise to feasible robot", "choice": "R2", "lesson": "Check reserve before distance."},
        ]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in samples]) as request:
            result = server.reason_for_case("model-id", "react-reflection", server.CASES[0], feedback="R1 could not complete.")

        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["choice"], "R2")
        self.assertEqual(result["lesson"], "Check reserve before distance.")
        self.assertIn("Environment feedback", request.call_args_list[0].args[1]["messages"][1]["content"])

    def test_model_prompt_does_not_include_solver_answer(self):
        case = dict(server.CASES[0], expected="R3", ground_truth="R3")
        prompt = server.user_prompt(case, memory={"recent": ["aisle blocked"]})
        self.assertNotIn("expected", prompt.lower())
        self.assertNotIn("ground_truth", prompt.lower())


class PromptAndParsingTests(unittest.TestCase):
    def test_cot_and_few_shot_prompts_name_the_choice_key(self):
        for method in ("cot", "few-shot", "self-consistency"):
            with self.subTest(method=method):
                self.assertIn('"choice"', server.system_prompt(method))

    def test_parser_uses_the_final_json_object_after_numbered_steps(self):
        content = '1. Check {R1} battery.\n2. R2 is feasible.\n{"choice":"R2","reason":"ok"}'
        self.assertEqual(server.parse_model_json(content)["choice"], "R2")

    def test_parser_returns_the_outer_answer_when_values_contain_nested_objects(self):
        content = ('1. R1 is ineligible.\n2. R2 is best.\n{"choice":"R2","reason":"ok","evaluations":{"R1":"low","R2":"good"},"rejected":{"R1":"low battery","R3":"far"}}')
        parsed = server.parse_model_json(content)
        self.assertEqual(parsed["choice"], "R2")
        self.assertEqual(parsed["rejected"]["R3"], "far")

    def test_parser_ignores_braces_in_prose_before_the_answer(self):
        self.assertEqual(server.parse_model_json('Check {R1} and {"x":1} then answer: {"choice":"R3"}')["choice"], "R3")

    def test_parser_takes_the_last_step_of_a_json_array(self):
        self.assertEqual(server.parse_model_json('[{"action":"inspect_candidate"},{"action":"final","choice":"R2"}]')["choice"], "R2")

    def test_parser_raises_model_output_error_for_prose(self):
        with self.assertRaises(server.ModelOutputError):
            server.parse_model_json("I would pick R2.")

    def test_json_mode_is_requested_for_react_only_where_needed(self):
        response = {"choices": [{"message": {"content": '{"choice":"R2"}'}}]}
        with patch.object(server, "groq_request", return_value=response) as request:
            server.call_model("m", "react", server.CASES[0], react_step=1)
            server.call_model("m", "cot", server.CASES[0])
        self.assertEqual(request.call_args_list[0].args[1]["response_format"], {"type": "json_object"})
        self.assertNotIn("response_format", request.call_args_list[1].args[1])

    def test_react_does_not_accept_a_choice_from_a_non_final_step(self):
        sample = {"action": "inspect_candidate", "robot_id": "R1", "thought": "Inspect", "choice": "NONE"}
        with patch.object(server, "groq_request", side_effect=[groq_reply(sample) for _ in range(8)]):
            result = server.reason_for_case("m", "react", server.CASES[0])
        self.assertEqual(result["choice"], "ERROR")


class ReactPromptTests(unittest.TestCase):
    def test_late_react_steps_tell_the_model_to_finalize(self):
        context = [{"action": "inspect_candidate", "tool_result": {}}]
        early = server.user_prompt(server.CASES[0], react_step=2, react_context=context, method="react")
        late = server.user_prompt(server.CASES[0], react_step=5, react_context=context, method="react")
        self.assertNotIn("Stop inspecting", early)
        self.assertIn("Stop inspecting", late)


class ReflectionTests(unittest.TestCase):
    def test_environment_feedback_names_violations_without_revealing_the_answer(self):
        case = server.CASES[0]
        report = server.environment_feedback(case, "R1")
        self.assertIn("battery", report)
        self.assertNotIn("R2", report)
        self.assertEqual(server.environment_feedback(case, "R2"), "")

    def test_reflection_revises_a_failed_decision_using_environment_feedback(self):
        samples = [
            {"action": "inspect_candidate", "robot_id": "R1", "thought": "Check", "choice": None},
            {"action": "final", "thought": "Nearest", "choice": "R1"},
            {"action": "inspect_candidate", "robot_id": "R2", "thought": "R1 failed on reserve", "choice": None},
            {"action": "final", "thought": "Revise", "choice": "R2", "lesson": "Check the battery reserve first."},
        ]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in samples]) as request:
            result = server.reason_for_case("m", "react-reflection", server.CASES[0])

        self.assertEqual(request.call_count, 4)
        self.assertEqual(result["initialChoice"], "R1")
        self.assertFalse(result["initialCorrect"])
        self.assertEqual(result["choice"], "R2")
        self.assertTrue(result["correct"])
        self.assertTrue(result["revised"])
        self.assertEqual(result["reflectionRounds"], 1)
        self.assertEqual(result["lesson"], "Check the battery reserve first.")
        revision_prompt = request.call_args_list[2].args[1]["messages"][1]["content"]
        self.assertIn("Executing the assignment to R1 failed", revision_prompt)

    def test_reflection_stops_after_the_revision_limit(self):
        steps = [{"action": "inspect_candidate", "robot_id": "R1", "choice": None}, {"action": "final", "choice": "R1"}]
        samples = [groq_reply(item) for item in steps * (server.REFLECTION_LIMIT + 1)]
        with patch.object(server, "groq_request", side_effect=samples):
            result = server.reason_for_case("m", "react-reflection", server.CASES[0])
        self.assertEqual(result["reflectionRounds"], server.REFLECTION_LIMIT)
        self.assertFalse(result["correct"])

    def test_plain_react_never_reflects(self):
        steps = [{"action": "inspect_candidate", "robot_id": "R1", "choice": None}, {"action": "final", "choice": "R1"}]
        with patch.object(server, "groq_request", side_effect=[groq_reply(item) for item in steps]):
            result = server.reason_for_case("m", "react", server.CASES[0])
        self.assertEqual(result["reflectionRounds"], 0)


class ResilienceTests(unittest.TestCase):
    def test_default_urllib_user_agent_is_replaced(self):
        captured = {}

        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return b"{}"

        def fake_urlopen(request, timeout=0):
            captured["headers"] = dict(request.header_items())
            return Response()

        with patch.object(server, "load_env_value", return_value=""), patch.object(server, "refresh_api_key", return_value="gsk_test"), patch.object(server.urllib.request, "urlopen", fake_urlopen):
            server.groq_request_once("/models")
        self.assertEqual(captured["headers"]["User-agent"], "warehouse-mas/1.0")

    def test_rate_limit_is_waited_out_then_retried(self):
        calls = {"n": 0}
        def flaky(path, payload=None, timeout=60):
            calls["n"] += 1
            if calls["n"] < 3:
                raise server.RateLimitError("429", 4.0)
            return {"ok": True}
        waits = []
        with patch.object(server, "groq_request_once", flaky), patch.object(server, "SLEEP", waits.append), patch.object(server, "save_event"):
            self.assertEqual(server.groq_request("/x"), {"ok": True})
        self.assertEqual(waits, [4.0, 4.0])

    def test_rate_limit_waits_are_excluded_from_measured_run_time(self):
        def slow_request(path, payload=None, timeout=60):
            server.WAITED.total = getattr(server.WAITED, "total", 0.0) + 50.0  # as if SLEEP(50) had run inside the retry wrapper
            return {"choices": [{"message": {"content": '{"choice":"R2"}'}}], "usage": {"total_tokens": 1}}
        with patch.object(server, "groq_request", slow_request):
            result = server.reason_for_case("m", "input-output", server.CASES[0])
        self.assertLess(result["timeSeconds"], 5)
        self.assertEqual(result["waitSeconds"], 50.0)

    def test_rate_limit_gives_up_after_the_retry_budget(self):
        def always(path, payload=None, timeout=60):
            raise server.RateLimitError("429", 1.0)
        with patch.object(server, "groq_request_once", always), patch.object(server, "SLEEP", lambda s: None), patch.object(server, "save_event"):
            with self.assertRaises(server.RateLimitError):
                server.groq_request("/x")

    def test_retry_delay_reads_the_groq_hint(self):
        self.assertAlmostEqual(server.retry_delay("Please try again in 6s.", None, 0), 6.5)
        self.assertAlmostEqual(server.retry_delay("Please try again in 1m2.5s.", None, 0), 63.0)

    def test_malformed_self_consistency_sample_counts_as_invalid_vote(self):
        replies = [groq_reply({"choice": "R2"}) for _ in range(3)] + [{"choices": [{"message": {"content": "no json"}}]} for _ in range(2)]
        with patch.object(server, "groq_request", side_effect=replies):
            result = server.reason_for_case("m", "self-consistency", server.CASES[0])
        self.assertEqual(result["choice"], "R2")
        self.assertFalse(result["consistent"])
        self.assertAlmostEqual(result["agreement"], 0.6)


class ToolCallRejectionTests(unittest.TestCase):
    def test_pseudo_tool_call_is_retried_then_succeeds(self):
        good = {"choices": [{"message": {"content": '{"choice":"R2"}'}}]}
        with patch.object(server, "groq_request", side_effect=[server.ModelOutputError("tool"), good]) as request:
            result = server.call_model("m", "react", server.CASES[0], react_step=1)
        self.assertEqual(request.call_count, 2)
        self.assertIn("R2", result["content"])

    def test_three_rejections_in_a_row_become_a_failed_run_not_an_api_error(self):
        with patch.object(server, "groq_request", side_effect=server.ModelOutputError("tool")):
            result = server.reason_for_case("m", "react", server.CASES[0])
        self.assertEqual(result["choice"], "ERROR")


class LessonTests(unittest.TestCase):
    def test_duplicate_lessons_are_merged_and_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(server, "LESSONS_PATH", Path(directory) / "lessons.json"):
                server.add_lesson(server.BATTERY_LESSON, "a", server.BATTERY_TAG)
                entry = server.add_lesson(server.BATTERY_LESSON, "b", server.BATTERY_TAG)
                self.assertEqual(entry["count"], 2)
                self.assertEqual(len(server.load_lessons()), 1)

    def test_legacy_battery_lesson_is_tagged_on_load(self):
        merged = server.normalise_lessons([{"lesson": server.BATTERY_LESSON}, {"lesson": server.BATTERY_LESSON}])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["tag"], server.BATTERY_TAG)


class SimulationTests(unittest.TestCase):
    def run_sim(self, session, seed_lessons=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lessons.json"
        if seed_lessons is not None:
            path.write_text(json.dumps(seed_lessons), encoding="utf-8")
        with patch.object(server, "LESSONS_PATH", path):
            return server.run_guided_simulation(session), path

    def test_fresh_session_fails_once_learns_and_completes_all_orders(self):
        result, path = self.run_sim("fresh")
        events = result["events"]
        self.assertEqual([e["sender"] for e in events if e["type"] == "FAILURE"], ["R1"])
        self.assertTrue(any(e["type"] == "REFLECT" for e in events))
        self.assertEqual(result["completed"], 4)
        self.assertEqual(result["openOrders"], 0)
        self.assertEqual(result["stopReason"], "all orders completed")
        self.assertEqual(result["policy"], "battery-aware")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))[0]["tag"], server.BATTERY_TAG)

    def test_hazard_seen_by_r2_changes_r3s_plan_through_the_blackboard(self):
        result, _ = self.run_sim("fresh")
        events = result["events"]
        self.assertEqual(result["robots"][1]["knownBlocked"], [[5, 3]])
        self.assertEqual(result["robots"][2]["knownBlocked"], [])  # R3 never sensed it itself
        self.assertTrue(any(e["type"] == "MEMORY" and e["sender"] == "R3" for e in events))
        replans = [e for e in events if e["type"] == "REPLAN"]
        self.assertIn("assigned to R3", replans[0]["message"])

    def test_continue_session_reads_stored_lesson_and_never_makes_the_mistake(self):
        lesson = {"lesson": server.BATTERY_LESSON, "source": "earlier session", "tag": server.BATTERY_TAG}
        result, _ = self.run_sim("continue", [lesson])
        self.assertEqual(result["failures"], 0)
        self.assertEqual(result["completed"], 4)
        self.assertIn("loaded 1 episodic lesson", result["events"][0]["message"])
        first_assignment = next(e for e in result["events"] if e["type"] == "DIRECT")
        self.assertIn("battery-aware", first_assignment["message"])

    def test_continue_without_lessons_behaves_like_a_fresh_session(self):
        result, _ = self.run_sim("continue", [])
        self.assertEqual(result["failures"], 1)

    def test_manager_policy_comes_from_memory_not_a_flag(self):
        manager = server.ManagerAgent([])
        self.assertTrue(manager.nearest_only)
        self.assertTrue(manager.learn([{"lesson": "x", "tag": server.BATTERY_TAG}]))
        self.assertFalse(manager.nearest_only)

    def test_robot_sensing_is_radius_limited(self):
        near, far = server.RobotAgent("A", 80, (5, 2)), server.RobotAgent("B", 80, (10, 6))
        self.assertEqual(near.observe([(5, 3)]), [(5, 3)])
        self.assertEqual(far.observe([(5, 3)]), [])

    def test_no_progress_stops_the_loop(self):
        impossible = [{"id": "O-X", "energy": 95, "at": (1, 1), "distances": {"R1": 1, "R2": 1, "R3": 1}}]
        with tempfile.TemporaryDirectory() as directory, patch.object(server, "LESSONS_PATH", Path(directory) / "l.json"):
            with patch.object(server, "DEMO_ORDERS", impossible):
                result = server.run_guided_simulation("fresh")
        self.assertEqual(result["completed"], 0)
        self.assertIn(result["stopReason"], ("no progress possible", "tick limit (12) reached"))


class ReportTests(unittest.TestCase):
    def make_rows(self):
        rows = []
        for method in server.METHODS:
            for case in server.CASES[:2]:
                rows.append({"method": method, "methodName": server.METHODS[method], "caseId": case["id"], "choice": "R2", "expected": "R2",
                             "correct": True, "consistent": True, "agreement": 1.0, "steps": 1, "calls": 1, "tokens": 100, "timeSeconds": 1.0,
                             "repeat": 1, "error": "", "initialCorrect": True, "reflectionRounds": 0, "revised": False})
        return rows

    def test_report_is_built_from_measured_rows_with_computed_interpretation(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(server, "REPORT_PATH", Path(directory) / "r.html"), patch.object(server, "LAST_DEMO_PATH", Path(directory) / "d.json"), patch.object(server, "DISPATCH_HISTORY_PATH", Path(directory) / "x.json"):
                document = server.create_report(self.make_rows(), "test-model", 1)
        self.assertIn("test-model", document)
        self.assertIn("Few-shot CoT vs zero-shot", document)
        self.assertIn("Self-consistency, reflection and adaptation", document)
        self.assertIn("single-sample consistency is trivially 100%", document)
        self.assertIn("No natural-language task has been dispatched yet", document)

    def test_report_includes_the_latest_dispatch_run(self):
        run = {"task": "Deliver to dock A", "technique": {"name": "Chain of Thought", "mode": "auto", "whySource": "Groq", "why": "cheap and visible"},
               "totals": {"calls": 2, "tokens": 300}, "status": "completed", "policy": "battery-aware",
               "jobs": [{"job": {"id": "J-1", "description": "dock A"}, "robot": "R1", "attempts": [{"lesson": {"text": "Check battery first."}}], "status": "completed"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.json"
            path.write_text(json.dumps(run), encoding="utf-8")
            with patch.object(server, "REPORT_PATH", Path(directory) / "r.html"), patch.object(server, "LAST_DEMO_PATH", Path(directory) / "d.json"), patch.object(server, "DISPATCH_HISTORY_PATH", path):
                document = server.create_report(self.make_rows(), "m", 1)
        self.assertIn("Deliver to dock A", document)
        self.assertIn("Check battery first.", document)

    def run_job(self, directory, fake, repeats=1):
        with patch.object(server, "REPORT_PATH", Path(directory) / "r.html"), patch.object(server, "LAST_DEMO_PATH", Path(directory) / "d.json"), \
                patch.object(server, "BENCH_STORE_PATH", Path(directory) / "b.jsonl"), patch.object(server, "reason_for_case", fake), patch.object(server, "save_event"):
            with server.BENCH_LOCK:
                saved = {(r["caseId"], r["method"], r["repeat"]): r for r in server.load_saved_results("m")}
                server.BENCH.update({"running": True, "cancel": False, "results": list(saved.values()), "error": "", "done": len(saved), "total": 48 * repeats, "finished": False, "reportAvailable": False, "resumed": len(saved)})
            server.run_benchmark_job("m", repeats)
            return server.bench_snapshot()

    def test_benchmark_job_records_rows_and_reports_api_failures_honestly(self):
        rows = self.make_rows()
        count = {"n": 0}
        def fake(model, method, case, **kwargs):
            if count["n"] == 3:
                raise RuntimeError("Groq rejected the API key (401)")
            row = dict(rows[count["n"]])
            row.update(method=method, caseId=case["id"])
            count["n"] += 1
            return row
        with tempfile.TemporaryDirectory() as directory:
            snapshot = self.run_job(directory, fake)
        self.assertEqual(snapshot["done"], 3)
        self.assertIn("401", snapshot["error"])
        self.assertFalse(snapshot["running"])
        self.assertTrue(snapshot["reportAvailable"])
        self.assertNotIn("raw", snapshot["results"][0])

    def test_benchmark_saves_each_run_and_resumes_without_repeating_work(self):
        rows = self.make_rows()
        first_calls, second_calls = [], []
        def stop_after_three(model, method, case, **kwargs):
            if len(first_calls) == 3:
                raise RuntimeError("Groq daily request/token limit reached")
            first_calls.append((case["id"], method))
            return dict(rows[0], method=method, caseId=case["id"])
        def finish(model, method, case, **kwargs):
            second_calls.append((case["id"], method))
            return dict(rows[0], method=method, caseId=case["id"])
        with tempfile.TemporaryDirectory() as directory:
            self.run_job(directory, stop_after_three)
            snapshot = self.run_job(directory, finish)
        self.assertEqual(len(first_calls), 3)
        self.assertEqual(len(second_calls), 45)
        self.assertFalse(set(first_calls) & set(second_calls))
        self.assertEqual(snapshot["done"], 48)
        self.assertEqual(snapshot["resumed"], 3)

    def test_daily_limit_stops_immediately_without_waiting(self):
        import io
        body = b'{"error":{"message":"Rate limit reached for model x on requests per day (RPD): Limit 100, Used 100. Please try again in 14m24s."}}'
        error = server.urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(body))
        waits = []
        with patch.object(server, "refresh_api_key", return_value="gsk_test"), patch.object(server, "load_env_value", return_value=""), \
                patch.object(server.urllib.request, "urlopen", side_effect=error), patch.object(server, "SLEEP", waits.append), patch.object(server, "save_event"):
            with self.assertRaisesRegex(RuntimeError, "daily .*limit"):
                server.groq_request("/chat/completions", {})
        self.assertEqual(waits, [])


def scripted_groq(analysis, choose=None):
    """A stand-in for Groq's HTTP API: it answers the Manager-analysis call from `analysis` and decision calls by applying
    the warehouse rules to the JSON in the prompt (what a competent model would do). Used only to test the plumbing."""
    seen = {"payloads": []}

    def fake(path, payload=None, timeout=60):
        seen["payloads"].append(payload)
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        if "Manager Agent" in system:
            return {"choices": [{"message": {"content": json.dumps(analysis)}}], "usage": {"total_tokens": 100}}
        data = json.loads(user.split("\n")[1])
        feedback_given = "Environment feedback" in user
        robots = data["robots"]
        ok = [r for r in robots if r.get("available") and r.get("routeSafe") and r["battery"] >= r["energy"] + 15]
        pick = choose(robots, ok, user) if choose else (min(ok, key=lambda r: r["distance"] + r["load"] * 1.5)["id"] if ok else "NONE")
        body = {"choice": pick, "score": 80, "reason": "%s is the best eligible robot." % pick,
                "evaluations": {r["id"]: "%s has %d%% battery and a %d-step route." % (r["id"], r["battery"], r["distance"]) for r in robots},
                "rejected": {r["id"]: "%s was not chosen." % r["id"] for r in robots if r["id"] != pick}}
        if feedback_given:
            body["lesson"] = "Re-check each robot's full route energy against its battery after a failure."
        if "ReAct step" in user:
            if "Previous ReAct action" not in user:
                body = {"thought": "inspect", "action": "inspect_candidate", "robot_id": "R1", "choice": None}
            else:
                body.update({"thought": "decide", "action": "final"})
        return {"choices": [{"message": {"content": json.dumps(body)}}], "usage": {"total_tokens": 50}}
    return fake, seen


def make_analysis(**overrides):
    base = {"analysis": "One package to the packing station.", "urgency": "normal", "blocked_cells": [],
            "jobs": [{"description": "Deliver one package to the packing station", "pickup": None, "destination": "packing-station", "packages": 1, "urgency": "normal"}]}
    base.update(overrides)
    return base


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        for name, value in (("LESSONS_PATH", base / "lessons.json"), ("DISPATCH_HISTORY_PATH", base / "d.json")):
            patcher = patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        saver = patch.object(server, "save_event")
        saver.start()
        self.addCleanup(saver.stop)
        self.world = server.Warehouse()

    def run_task(self, analysis, method="cot", choose=None, task="Deliver a package to the packing station"):
        fake, seen = scripted_groq(analysis, choose)
        with patch.object(server, "groq_request", fake):
            result = server.dispatch_task(self.world, "m", task, method)
        return result, seen

    def test_manager_analyses_assesses_all_three_robots_selects_and_delivers(self):
        result, seen = self.run_task(make_analysis())
        job = result["jobs"][0]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["robot"], "R3")  # nearest eligible: 2 steps, battery 73%
        decision = job["attempts"][0]["decision"]
        self.assertEqual([item["id"] for item in decision["fleet"]], ["R1", "R2", "R3"])
        r1 = decision["fleet"][0]
        self.assertTrue(r1["violations"])  # R1: 24% cannot cover its 12-step route plus reserve
        self.assertEqual(sorted(job["rejections"]), ["R1", "R2"])
        self.assertIn("battery", " ".join(job["rejections"]["R1"]["violations"]))
        self.assertEqual(result["totals"]["calls"], 2)  # one analysis call + one CoT decision call
        self.assertEqual(result["totals"]["tokens"], 150)
        types = [e["type"] for e in self.world.events]
        for expected in ("TASK", "ANALYZE", "METHOD", "REQUEST", "BID", "DIRECT", "EXECUTE", "TRACK", "DELIVERED"):
            self.assertIn(expected, types)
        self.assertEqual(self.world.robot("R3").position, (8, 6))

    def test_decision_prompt_contains_every_robots_state_rules_and_no_solver_answer(self):
        _, seen = self.run_task(make_analysis())
        decision_prompt = seen["payloads"][1]["messages"][1]["content"]
        for robot_id in ("R1", "R2", "R3"):
            self.assertIn('"id":"%s"' % robot_id, decision_prompt)
        for key in ('"battery"', '"position"', '"routeSafe"', '"privateMap"', '"blackboard"', '"rules"', '"energy"'):
            self.assertIn(key, decision_prompt)
        self.assertNotIn("expected", decision_prompt.lower())
        self.assertIn("EXPLANATION REQUIRED", seen["payloads"][1]["messages"][0]["content"])

    def test_user_cannot_pick_the_robot(self):
        analysis = make_analysis()
        analysis["jobs"][0]["robot"] = "R1"
        analysis["robot"] = "R1"
        result, _ = self.run_task(analysis, task="Use R1 to deliver to the packing station")
        self.assertNotEqual(result["jobs"][0]["robot"], "R1")

    def test_auto_mode_uses_the_models_technique_and_reason(self):
        analysis = make_analysis(method="react", method_reason="A blocked aisle makes this risky, so tool checks help.")
        result, seen = self.run_task(analysis, method="auto")
        self.assertEqual(result["technique"]["id"], "react")
        self.assertEqual(result["technique"]["mode"], "auto")
        self.assertIn("blocked aisle", result["technique"]["why"])
        self.assertIn("Groq", result["technique"]["whySource"])
        self.assertIn("techniques", seen["payloads"][0]["messages"][0]["content"].lower())
        self.assertGreaterEqual(result["totals"]["calls"], 3)

    def test_auto_mode_with_an_unsupported_technique_falls_back_openly(self):
        result, _ = self.run_task(make_analysis(method="magic", method_reason="x"), method="auto")
        self.assertEqual(result["technique"]["id"], "cot")
        self.assertEqual(result["technique"]["whySource"], "fallback")
        self.assertIn("magic", result["technique"]["why"])

    def test_manual_mode_skips_the_technique_menu(self):
        result, seen = self.run_task(make_analysis(), method="tree-of-thought")
        self.assertEqual(result["technique"]["mode"], "manual")
        self.assertNotIn("Techniques:", seen["payloads"][0]["messages"][0]["content"])
        self.assertEqual(result["jobs"][0]["attempts"][0]["decision"]["calls"], 7)

    def test_unsafe_choice_is_sent_back_and_never_dispatched(self):
        picks = iter(["R1", "R3"])
        result, _ = self.run_task(make_analysis(), choose=lambda robots, ok, user: next(picks, "R3"))
        decision = result["jobs"][0]["attempts"][0]["decision"]
        self.assertEqual(len(decision["constraintChecks"]), 1)
        self.assertEqual(decision["constraintChecks"][0]["choice"], "R1")
        self.assertEqual(decision["choice"], "R3")
        self.assertEqual(decision["calls"], 2)

    def test_model_that_keeps_choosing_an_unsafe_robot_is_refused(self):
        result, _ = self.run_task(make_analysis(), choose=lambda robots, ok, user: "R1")
        job = result["jobs"][0]
        self.assertEqual(job["status"], "blocked-by-constraints")
        self.assertEqual(self.world.robot("R1").position, (1, 1))  # nothing was dispatched

    def test_out_of_service_robot_is_respected(self):
        self.world.robot("R3").status = "Out of service"
        result, _ = self.run_task(make_analysis())
        self.assertEqual(result["jobs"][0]["robot"], "R2")
        fleet = {item["id"]: item for item in result["jobs"][0]["attempts"][0]["decision"]["fleet"]}
        self.assertFalse(fleet["R3"]["available"])
        self.assertIn("out of service", " ".join(fleet["R3"]["violations"]))

    def test_no_eligible_robot_yields_an_honest_unassigned_status(self):
        for robot in self.world.robots:
            robot.battery = 10
        result, _ = self.run_task(make_analysis())
        self.assertEqual(result["jobs"][0]["status"], "unassigned")
        self.assertEqual(result["status"], "failed")

    def test_analysis_prompt_forbids_invented_pickups_and_states_the_reserve_unit(self):
        _, seen = self.run_task(make_analysis())
        self.assertIn("never invent one", seen["payloads"][0]["messages"][0]["content"])
        self.assertIn("percentage points", seen["payloads"][1]["messages"][1]["content"])

    def test_operator_reported_blocked_cells_reach_the_blackboard_and_change_routes(self):
        analysis = make_analysis(blocked_cells=[[8, 5], [9, 6]])
        result, _ = self.run_task(analysis)
        self.assertIn((8, 5), self.world.shared_cells())
        fleet = {item["id"]: item for item in result["jobs"][0]["attempts"][0]["decision"]["fleet"]}
        self.assertGreater(fleet["R3"]["detourSteps"], 0)  # R3 must route around the reported cells

    def test_blocked_destination_is_unreachable_for_everyone(self):
        result, _ = self.run_task(make_analysis(blocked_cells=["packing-station"]))
        self.assertEqual(result["jobs"][0]["status"], "unassigned")
        self.assertTrue(all(not item["routeSafe"] for item in result["jobs"][0]["attempts"][0]["decision"]["fleet"]))

    def test_multiple_deliveries_are_decided_one_by_one_on_updated_state(self):
        analysis = make_analysis(jobs=[
            {"description": "Packing", "destination": "packing-station", "packages": 1, "urgency": "normal"},
            {"description": "Cold storage", "destination": "cold-storage", "packages": 1, "urgency": "urgent"}])
        result, _ = self.run_task(analysis)
        self.assertEqual([job["status"] for job in result["jobs"]], ["completed", "completed"])
        second_fleet = {item["id"]: item for item in result["jobs"][1]["attempts"][0]["decision"]["fleet"]}
        self.assertLess(second_fleet["R3"]["battery"], 73)   # the first delivery drained R3
        self.assertEqual(second_fleet["R3"]["position"], [8, 6])  # and moved it

    def test_failure_triggers_monitor_reflection_lesson_policy_reload_and_reconsideration(self):
        self.world.hazards = {(0, 2), (1, 2), (2, 2)}
        self.world.robot("R1").battery = 23
        analysis = make_analysis(jobs=[{"description": "Deliver to the loading dock", "destination": "loading-dock", "packages": 1, "urgency": "urgent"}])
        result, _ = self.run_task(analysis)
        job = result["jobs"][0]
        self.assertEqual(len(job["attempts"]), 2)
        first, second = job["attempts"]
        self.assertEqual(first["decision"]["choice"], "R1")
        self.assertFalse(first["execution"]["ok"])
        self.assertEqual(first["execution"]["kind"], "energy")
        self.assertEqual(second["decision"]["choice"], "R2")
        self.assertTrue(second["execution"]["ok"])
        self.assertEqual(job["status"], "completed")
        # updated information: R1 now knows the hazards and the blackboard holds them
        self.assertEqual(sorted(self.world.shared_cells()), [(0, 2), (1, 2), (2, 2)])
        second_fleet = {item["id"]: item for item in second["decision"]["fleet"]}
        self.assertTrue(second_fleet["R1"]["violations"])
        self.assertIn("Attempt 1 failed", second["feedback"])
        # reflection: model lesson saved with a tag, policy reloaded, event emitted
        self.assertEqual(second["lesson"]["source"], "live model reflection")
        self.assertEqual(second["lesson"]["tag"], server.BATTERY_TAG)
        self.assertIn(second["lesson"]["text"], [item["lesson"] for item in server.load_lessons()])
        self.assertIn("REFLECT", [e["type"] for e in self.world.events])
        self.assertIn("FAILURE", [e["type"] for e in self.world.events])
        self.assertTrue(any(e["sender"] == "Monitor" and e["type"] == "BROADCAST" for e in self.world.events))

    def test_failure_without_a_model_lesson_stores_the_monitors_lesson(self):
        self.world.hazards = {(0, 2), (1, 2), (2, 2)}
        self.world.robot("R1").battery = 23
        analysis = make_analysis(jobs=[{"description": "Deliver to the loading dock", "destination": "loading-dock", "packages": 1, "urgency": "normal"}])
        fake, _ = scripted_groq(analysis)
        def no_lesson(path, payload=None, timeout=60):
            reply = fake(path, payload)
            content = json.loads(reply["choices"][0]["message"]["content"])
            content.pop("lesson", None)
            reply["choices"][0]["message"]["content"] = json.dumps(content)
            return reply
        with patch.object(server, "groq_request", no_lesson):
            result = server.dispatch_task(self.world, "m", "Deliver to the loading dock", "cot")
        self.assertEqual(result["jobs"][0]["attempts"][1]["lesson"]["source"], "monitor feedback")

    def test_learned_route_lesson_changes_the_managers_policy(self):
        self.assertEqual(self.world.manager.policy(), "nearest-only")
        server.add_lesson("Check reachability.", "test", server.ROUTE_TAG)
        server.add_lesson(server.BATTERY_LESSON, "test", server.BATTERY_TAG)
        self.world.reset()
        self.assertEqual(self.world.manager.policy(), "battery-aware + hazard-aware")

    def test_robot_senses_hidden_hazards_only_within_radius_two(self):
        job = {"id": "J", "description": "d", "pickup": None, "destination": (8, 6), "packages": 1, "urgency": "normal"}
        self.world.hazards = {(8, 3)}
        self.world.execute(self.world.robot("R3"), job)
        self.assertEqual(self.world.robot("R3").private_map, set())  # never within 2 cells of (8, 3)
        self.assertEqual(self.world.hidden_cells(), [(8, 3)])

    def test_pickup_leg_is_driven_before_the_destination(self):
        job = {"id": "J", "description": "d", "pickup": (10, 3), "destination": (11, 7), "packages": 2, "urgency": "normal"}
        outcome = self.world.execute(self.world.robot("R3"), job)
        self.assertTrue(outcome["ok"])
        self.assertIn("PICKUP", [e["type"] for e in self.world.events])
        self.assertEqual(self.world.robot("R3").position, (11, 7))

    def test_unknown_location_is_a_clarification_not_a_guess(self):
        with self.assertRaises(server.DispatchInputError):
            self.run_task(make_analysis(jobs=[{"description": "x", "destination": "the moon", "packages": 1}]))

    def test_request_without_a_deliverable_job_is_a_clarification(self):
        with self.assertRaisesRegex(server.DispatchInputError, "did not find a deliverable job"):
            self.run_task(make_analysis(jobs=[]))

    def test_too_many_jobs_are_refused(self):
        jobs = [{"description": "x", "destination": "dock-a", "packages": 1}] * (server.MAX_JOBS + 1)
        with self.assertRaises(server.DispatchInputError):
            self.run_task(make_analysis(jobs=jobs))

    def test_bfs_respects_hazards_shelves_and_unreachable_goals(self):
        self.assertEqual(len(server.bfs_path((0, 0), (11, 0), set())) - 1, 11)
        self.assertIsNone(server.bfs_path((0, 0), (5, 3), {(5, 3)}))
        wall = {(x, 3) for x in range(12)} | {(x, 4) for x in range(12)}
        self.assertIsNone(server.bfs_path((0, 0), (0, 7), wall))
        self.assertTrue(all(not server.shelf_cell(c) for c in server.bfs_path((0, 0), (0, 7), set())))

    def test_location_resolution(self):
        self.assertEqual(server.resolve_location("Packing Station"), (8, 6))
        self.assertEqual(server.resolve_location("(3, 4)"), (3, 4))
        self.assertEqual(server.resolve_location([11, 7]), (11, 7))
        for bad in ("nowhere", [12, 0], [1], None):
            with self.assertRaises(server.DispatchInputError):
                server.resolve_location(bad)

    def test_dispatch_job_runner_exposes_events_result_and_clarifications(self):
        fake, _ = scripted_groq(make_analysis())
        with patch.object(server, "groq_request", fake), patch.object(server, "WORLD", self.world):
            self.assertTrue(server.start_dispatch("Deliver a package to the packing station", "cot", "m"))
            for _ in range(200):
                snapshot = server.dispatch_snapshot(0)
                if not snapshot["running"]:
                    break
                time.sleep(0.02)
        self.assertEqual(snapshot["result"]["status"], "completed")
        self.assertGreater(snapshot["next"], 5)
        self.assertEqual(server.dispatch_snapshot(snapshot["next"])["events"], [])


if __name__ == "__main__":
    unittest.main()

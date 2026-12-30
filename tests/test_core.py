import copy, json, tempfile, unittest, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from nreval.data import (
    ROOT,
    load_questions,
    validate_dataset,
    question_hash,
    read_jsonl,
    append_jsonl,
    read_json,
)
from nreval.evaluate import (
    answer_messages,
    run_answers,
    run_scores,
    selected_option,
    score_dimensions,
)
from nreval.api import chat
from nreval.sampling import sample
from nreval.deduplicate import find_duplicates


class DatasetTests(unittest.TestCase):
    def test_all_18_files_and_quotas(self):
        self.assertEqual(validate_dataset()["total_questions"], 3285)
        self.assertEqual(len(load_questions(level="理解应用", domain="海洋")), 131)

    def test_schema_and_only_question_fields(self):
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(read_json(ROOT / "schemas/question.schema.json"))
        for q in load_questions():
            validator.validate(q)
            self.assertNotIn("raw", q)
            self.assertNotIn("changes", q)
            self.assertNotIn("generation_api", q)

    def test_answers_are_not_sent_to_candidate(self):
        q = copy.deepcopy(load_questions(level="知识认知")[0])
        q["answer"] = "SECRET_REFERENCE"
        q["explanation"] = "SECRET_EXPLANATION"
        q["sources"] = [{"title": "SECRET_SOURCE"}]
        text = json.dumps(answer_messages(q), ensure_ascii=False)
        for marker in ["SECRET_REFERENCE", "SECRET_EXPLANATION", "SECRET_SOURCE"]:
            self.assertNotIn(marker, text)
        self.assertIn(q["question"], answer_messages(q)[1]["content"])

    def test_sampling_matches_paper(self):
        from collections import Counter

        with tempfile.TemporaryDirectory() as d:
            rows = sample(load_questions(), "consistency500", Path(d) / "sample.json")
            self.assertEqual(len({q["question_id"] for q in rows}), 500)
            self.assertEqual(
                Counter(r["level"] for r in rows), {"理解应用": 326, "操作方案生成": 174}
            )
            self.assertEqual(
                sorted(Counter(r["model"] for r in rows).values()), [55] * 4 + [56] * 5
            )
            prompts = sample(load_questions(), "prompt180", Path(d) / "prompt.json")
            self.assertEqual(
                Counter((r["level"], r["domain"]) for r in prompts),
                Counter(
                    {
                        (l, v): 10
                        for l in ["知识认知", "理解应用", "操作方案生成"]
                        for v in ["土地资源", "地质勘查", "国土空间规划", "测绘", "林业", "海洋"]
                    }
                ),
            )


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.q = copy.deepcopy(load_questions(level="知识认知")[0])
        self.cfg = {
            "name": "test_model",
            "model": "test_served_model",
            "base_url": "http://localhost",
            "api_key": "unit-test-token",
        }

    def test_option_parsing(self):
        for response in [
            "答案：C",
            "1. 正确答案为（C）。",
            "**答案：C**\nA不成立，B也不成立。",
            "C. 对应正确概念",
            '{"answer":"C"}',
        ]:
            self.assertEqual(selected_option(response), "C", response)
        self.assertIsNone(selected_option("答案：A或B"))
        self.assertIsNone(selected_option("这里对A、B、C、D逐项讨论。"))

    def test_wrong_option_gate_never_calls_judge(self):
        with tempfile.TemporaryDirectory() as d:
            answers = Path(d) / "answers.jsonl"
            output = Path(d) / "scores.jsonl"
            wrong = next(k for k in "ABCD" if k != self.q["answer"])
            append_jsonl(
                answers,
                {
                    "question_id": self.q["id"],
                    "question_hash": question_hash(self.q),
                    "model": "candidate",
                    "protocol": "baseline",
                    "response": "答案：" + wrong,
                    "status": "ok",
                },
            )

            def forbidden(*args):
                raise AssertionError("wrong option must not call judge")

            run_scores([self.q], answers, self.cfg, output, caller=forbidden)
            self.assertEqual(read_jsonl(output)[0]["score"], 0)

    def test_correct_option_five_dimensions_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            answers = Path(d) / "answers.jsonl"
            output = Path(d) / "scores.jsonl"
            append_jsonl(
                answers,
                {
                    "question_id": self.q["id"],
                    "question_hash": question_hash(self.q),
                    "model": "candidate",
                    "protocol": "baseline",
                    "response": "答案：" + self.q["answer"] + "\n理由见业务事实。",
                    "status": "ok",
                },
            )
            called = []

            def judge(cfg, messages, parameters):
                called.append(messages)
                return (
                    json.dumps(
                        {
                            "rationale": "评分依据",
                            "dimensions": dict.fromkeys(
                                ["correctness", "basis", "logic", "scenario", "expression"], 8
                            ),
                        }
                    ),
                    {},
                )

            self.assertEqual(run_scores([self.q], answers, self.cfg, output, caller=judge), 1)
            self.assertEqual(read_jsonl(output)[0]["score"], 8)
            self.assertEqual(run_scores([self.q], answers, self.cfg, output, caller=judge), 0)
            self.assertEqual(len(called), 1)

    def test_operation_prioritizes_coverage_and_invalid_scores_fail(self):
        rubric = read_json(ROOT / "configs/rubrics.json")["操作方案生成"]
        self.assertEqual(
            score_dimensions(
                {"tools": 10, "coverage": 0, "logic": 0, "scenario": 0, "expression": 0}, rubric
            ),
            2,
        )
        self.assertEqual(
            score_dimensions(
                {"tools": 0, "coverage": 10, "logic": 0, "scenario": 0, "expression": 0}, rubric
            ),
            4,
        )
        self.assertEqual(
            score_dimensions(
                {"tools": 8, "coverage": 5, "logic": 7, "scenario": 9, "expression": 10}, rubric
            ),
            6.9,
        )
        with self.assertRaises(ValueError):
            score_dimensions(
                {"tools": 11, "coverage": 0, "logic": 0, "scenario": 0, "expression": 0}, rubric
            )
        with self.assertRaises(ValueError):
            score_dimensions(
                {"tools": True, "coverage": 0, "logic": 0, "scenario": 0, "expression": 0}, rubric
            )

    def test_invalid_rubric_weights_fail(self):
        rubric = read_json(ROOT / "configs/rubrics.json")["操作方案生成"]
        scores = dict.fromkeys([d["key"] for d in rubric["dimensions"]], 8)
        for invalid in [0.7, -0.2, float("nan"), True]:
            modified = copy.deepcopy(rubric)
            modified["dimensions"][1]["weight"] = invalid
            with self.assertRaises(ValueError):
                score_dimensions(scores, modified)

    def test_operation_prompt_matches_rubric(self):
        rubric = read_json(ROOT / "configs/rubrics.json")["操作方案生成"]
        prompt = (ROOT / "prompts/judge_operation.txt").read_text(encoding="utf-8")
        for dimension in rubric["dimensions"]:
            self.assertIn(dimension["name"], prompt)
            self.assertIn(f'{dimension["key"]}，权重{dimension["weight"]:.2f}', prompt)
            self.assertIn(dimension["description"], prompt)
        self.assertNotIn("五维等权", prompt)
        self.assertIn("完成度为核心", prompt)

    def test_question_version_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "answers.jsonl"
            append_jsonl(
                p,
                {
                    "question_id": self.q["id"],
                    "question_hash": "old",
                    "model": "candidate",
                    "protocol": "baseline",
                    "response": "答案：C",
                    "status": "ok",
                },
            )
            with self.assertRaises(ValueError):
                run_scores([self.q], p, self.cfg, Path(d) / "out.jsonl", caller=lambda *args: None)

    def test_answer_resume_and_prompt_variant(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "answers.jsonl"
            calls = []

            def answer(cfg, messages, parameters):
                calls.append(parameters["temperature"])
                return "答案：C", {}

            self.assertEqual(run_answers([self.q], self.cfg, p, caller=answer), 1)
            self.assertEqual(run_answers([self.q], self.cfg, p, caller=answer), 0)
            self.assertEqual(run_answers([self.q], self.cfg, p, "temperature_05", caller=answer), 1)
            self.assertEqual(calls, [0.1, 0.5])

    def test_http_payload_and_metadata(self):
        captured = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                captured.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                value = {
                    "id": "test-response",
                    "model": "returned-test-model",
                    "choices": [{"finish_reason": "stop", "message": {"content": "答案：C"}}],
                }
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = {
                **self.cfg,
                "base_url": "http://127.0.0.1:" + str(server.server_port),
                "supports_temperature": False,
                "extra_body": {"thinking": {"type": "enabled"}},
            }
            answer, meta = chat(
                cfg,
                [{"role": "user", "content": "测试题"}],
                {"temperature": 0.1, "max_tokens": 100},
            )
            self.assertNotIn("temperature", captured)
            self.assertEqual(captured["thinking"], {"type": "enabled"})
            self.assertNotIn("api_key", json.dumps(meta))
            self.assertEqual(meta["returned_model"], "returned-test-model")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class DuplicateTests(unittest.TestCase):
    def test_different_options_are_included_in_comparison(self):
        a = {
            "id": "a",
            "question": "土地调查分类标准规定了什么？",
            "options": {"A": "耕地", "B": "林地", "C": "草地", "D": "湿地"},
        }
        b = {**a, "id": "b"}
        with tempfile.TemporaryDirectory() as d:
            result = find_duplicates([a, b], Path(d) / "pairs.json")
            self.assertEqual(len(result["pairs"]), 1)
            self.assertAlmostEqual(result["pairs"][0]["similarity"], 1)


if __name__ == "__main__":
    unittest.main()


import tempfile, unittest, csv, json
from pathlib import Path
import numpy as np
from nreval.statistics import (
    icc21,
    paired_metrics,
    item_metrics,
    group_comparison,
    kendall_w,
    prompt_sensitivity,
    summarize,
)
from nreval.data import append_jsonl, ROOT


class StatisticalTests(unittest.TestCase):
    def test_absolute_agreement_penalizes_offset(self):
        a = np.arange(1.0, 7.0)
        self.assertAlmostEqual(icc21(np.column_stack([a, a])), 1)
        metrics = paired_metrics(a + 1, a, iterations=50)
        self.assertAlmostEqual(metrics["r"], 1)
        self.assertLess(metrics["icc_2_1"], 1)
        self.assertAlmostEqual(metrics["mae"], 1)
        self.assertAlmostEqual(metrics["bias"], 1)

    def test_discrimination_excludes_item_itself(self):
        rows = item_metrics(
            [[0, 5, 10], [10, 5, 0], [0, 5, 10]], ["q1", "q2", "q3"], ["理解应用"] * 3
        )
        self.assertEqual(rows[0]["difficulty_index"], 0.5)
        self.assertIsNone(rows[0]["discrimination"])
        self.assertAlmostEqual(rows[1]["discrimination"], -1)

    def test_kendall_w_ties_and_permutation_unit(self):
        self.assertAlmostEqual(kendall_w([[1, 2, 2, 4], [1, 2, 2, 4]]), 1)
        result = group_comparison(
            {"a": 8, "b": 7, "c": 6, "d": 5, "e": 4},
            {"a": "closed", "b": "closed", "c": "closed", "d": "open", "e": "open"},
        )
        self.assertEqual(result["permutations"], 10)
        self.assertEqual(result["unit"], "model")

    def test_prompt_uses_questions_as_paired_units(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input.csv"
            with p.open("w", newline="", encoding="utf-8") as stream:
                w = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "question_id",
                        "model",
                        "baseline",
                        "p1",
                        "p2_relaxed",
                        "p2_strict",
                        "p3",
                    ],
                )
                w.writeheader()
                for i in range(4):
                    for m in ["a", "b"]:
                        w.writerow(
                            {
                                "question_id": "q" + str(i),
                                "model": m,
                                **{
                                    k: 4 + i + (0.1 if k == "p1" else 0)
                                    for k in ["baseline", "p1", "p2_relaxed", "p2_strict", "p3"]
                                },
                            }
                        )
            result = prompt_sensitivity(p, d, iterations=20)
            self.assertEqual(result["n_questions"], 4)
            self.assertEqual(result["variants"]["p1"]["n"], 4)

    def test_summary_uses_question_means_then_level_weights(self):
        items = [
            {"id": "k1", "level": "知识认知", "domain": "土地资源"},
            {"id": "a1", "level": "理解应用", "domain": "土地资源"},
            {"id": "o1", "level": "操作方案生成", "domain": "土地资源"},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "scores.jsonl"
            for item, score in zip(items, [10, 5, 0]):
                append_jsonl(
                    p,
                    {
                        "question_id": item["id"],
                        "model": "test",
                        "judge": "judge",
                        "judge_config_hash": "one",
                        "protocol": "baseline",
                        "status": "ok",
                        "score": score,
                    },
                )
            result = summarize([p], items, d)
            self.assertEqual(result["overall_scores"]["test"], 4.5)


if __name__ == "__main__":
    unittest.main()

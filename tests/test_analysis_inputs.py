import tempfile, unittest, math
from pathlib import Path
from nreval.statistics import consistency, self_preference, write_csv


class AnalysisInputTests(unittest.TestCase):
    def test_consistency_and_self_preference_inputs(self):
        models = [
            "Doubao-Seed-2.0-pro",
            "GLM-5",
            "Hunyuan3-preview",
            "Kimi K3",
            "DeepSeek-V4-Pro",
            "Qwen3.6-Max",
            "Qwen2.5-Instruct-32b",
            "MiniMax M2.5-229b",
            "DeepSeek-R1-671b",
        ]
        rows = []
        for i in range(27):
            base = 5 + (i % 9) * 0.15 + (i // 9) * 0.03
            rows.append(
                {
                    "response_id": "test-response-" + str(i),
                    "candidate_model": models[i % 9],
                    "baseline": base,
                    "repeat": base + 0.1 * math.sin(i),
                    "qwen_judge": base + 0.15 * math.cos(i),
                    "kimi_judge": base + 0.08 * math.sin(i + 0.4),
                    "deepseek_judge": base - 0.05 * math.cos(i + 0.5),
                    "synonym": base + 0.04 * math.sin(i + 0.2),
                    "format": base - 0.03 * math.cos(i),
                    "expert_1": base + 0.1,
                    "expert_2": base - 0.12 * math.sin(i),
                    "expert_3": base + 0.1 * math.cos(i),
                }
            )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.csv"
            write_csv(path, rows)
            result = consistency(path, d, iterations=20)
            self.assertEqual(result["repeat"]["n"], 27)
            self.assertGreater(result["experts"]["icc_2_1"], 0.8)
            bias = self_preference(path, d)
            self.assertEqual(bias["n_responses"], 27)
            self.assertEqual(len(bias["leave_one_judge_out"]), 5)
            self.assertTrue(math.isfinite(bias["glm_self_effect"]))


if __name__ == "__main__":
    unittest.main()

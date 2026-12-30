"""Reproducible stratified question sampling from the published dataset."""

import random
from .data import DOMAINS, LEVELS, write_json

MODELS = [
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


def sample(items, kind, output, seed=42):
    rng = random.Random(seed)
    selected = []
    if kind == "consistency500":
        for level, quotas in [
            ("理解应用", [48, 68, 58, 68, 43, 41]),
            ("操作方案生成", [29, 28, 29, 30, 29, 29]),
        ]:
            for domain, count in zip(DOMAINS, quotas):
                selected.extend(
                    rng.sample(
                        [q for q in items if q["level"] == level and q["domain"] == domain], count
                    )
                )
        assignments = [m for i, m in enumerate(MODELS) for _ in range(56 if i < 5 else 55)]
        rng.shuffle(assignments)
        result = [
            {"question_id": q["id"], "level": q["level"], "domain": q["domain"], "model": model}
            for q, model in zip(selected, assignments)
        ]
    elif kind == "prompt180":
        for level in LEVELS:
            for domain in DOMAINS:
                selected.extend(
                    rng.sample(
                        [q for q in items if q["level"] == level and q["domain"] == domain], 10
                    )
                )
        result = [
            {
                "question_id": q["id"],
                "level": q["level"],
                "domain": q["domain"],
                "models": ["Kimi K3", "Qwen3.6-Max", "Qwen2.5-Instruct-32b", "MiniMax M2.5-229b"],
            }
            for q in selected
        ]
    else:
        raise ValueError("未知抽样方案")
    write_json(output, {"scheme": kind, "seed": seed, "questions": result})
    return result

"""Item-level summaries, reliability, paired comparisons and sensitivity analyses."""

from __future__ import annotations
import csv, itertools, json, math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy import stats
from .data import (
    ROOT,
    LEVELS,
    DOMAINS,
    read_json,
    read_jsonl,
    write_json,
    question_hash,
    finite_score,
)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fields:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean(rows))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def correlation(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def icc21(values):
    """Two-way random-effects single-rater absolute-agreement ICC(2,1)."""
    y = np.asarray(values, dtype=float)
    n, k = y.shape
    if n < 2 or k < 2:
        return None
    grand = y.mean()
    row = y.mean(axis=1)
    column = y.mean(axis=0)
    msr = k * np.square(row - grand).sum() / (n - 1)
    msc = n * np.square(column - grand).sum() / (k - 1)
    mse = np.square(y - row[:, None] - column[None, :] + grand).sum() / ((n - 1) * (k - 1))
    denominator = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denominator) if denominator else None


def bootstrap_icc(values, iterations=2000, seed=42):
    y = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(iterations):
        v = icc21(y[rng.integers(0, len(y), len(y))])
        if v is not None and np.isfinite(v):
            estimates.append(v)
    return np.quantile(estimates, [0.025, 0.975]).tolist() if estimates else [None, None]


def paired_metrics(a, b, iterations=2000, seed=42):
    """Differences always equal the first score minus the comparison score."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("配对数据须完整、有限且至少两对")
    diff = a - b
    n = len(diff)
    mean = diff.mean()
    sd = diff.std(ddof=1)
    se = sd / math.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    if sd > 1e-12:
        t = mean / se
        p = 2 * stats.t.sf(abs(t), n - 1)
        dz = mean / sd
    else:
        t = 0 if mean == 0 else None
        p = 1 if mean == 0 else 0
        dz = None
    y = np.column_stack([a, b])
    return clean(
        {
            "n": n,
            "r": correlation(a, b),
            "mae": np.abs(diff).mean(),
            "bias": mean,
            "bias_ci95": [mean - half, mean + half],
            "icc_2_1": icc21(y),
            "icc_ci95": bootstrap_icc(y, iterations, seed),
            "paired_t": t,
            "df": n - 1,
            "p": p,
            "d_z": dz,
            "bland_altman_limits": [mean - 1.96 * sd, mean + 1.96 * sd],
        }
    )


def kendall_w(values):
    """Rows are raters/weight schemes; columns are objects; includes tie correction."""
    y = np.asarray(values, dtype=float)
    m, n = y.shape
    if m < 2 or n < 2:
        return None
    ranks = np.vstack([stats.rankdata(row) for row in y])
    s = np.square(ranks.sum(axis=0) - m * (n + 1) / 2).sum()
    ties = sum(sum(t**3 - t for t in Counter(row).values()) for row in y)
    denominator = m * m * (n**3 - n) - m * ties
    return float(12 * s / denominator) if denominator else None


def item_metrics(matrix, item_ids, levels):
    """Across models: mean/10 and correlation with same-level rest-item totals."""
    y = np.asarray(matrix, dtype=float)
    totals = {l: y[np.asarray(levels) == l].sum(axis=0) for l in set(levels)}
    return [
        {
            "question_id": qid,
            "level": level,
            "n_models": y.shape[1],
            "difficulty_index": float(y[i].mean() / 10),
            "discrimination": correlation(y[i], totals[level] - y[i]),
        }
        for i, (qid, level) in enumerate(zip(item_ids, levels))
    ]


def weight_sensitivity(level_means, schemes):
    models = list(level_means)
    results = {}
    rank_vectors = []
    for name, weights in schemes.items():
        values = np.array([sum(level_means[m][l] * weights[l] for l in LEVELS) for m in models])
        ranks = stats.rankdata(-values, method="average")
        results[name] = {
            "scores": dict(zip(models, values.tolist())),
            "ranks": dict(zip(models, ranks.tolist())),
        }
        rank_vectors.append(ranks)
    baseline = np.array([results["baseline"]["ranks"][m] for m in models])
    for name in results:
        results[name]["spearman_with_baseline"] = correlation(
            baseline, [results[name]["ranks"][m] for m in models]
        )
    return {"schemes": results, "kendall_w": kendall_w(rank_vectors)}


def group_comparison(values, types):
    closed = np.array([v for m, v in values.items() if types.get(m) == "closed"])
    opened = np.array([v for m, v in values.items() if types.get(m) == "open"])
    if min(len(closed), len(opened)) < 2:
        return None
    n1, n2 = len(closed), len(opened)
    v1, v2 = closed.var(ddof=1), opened.var(ddof=1)
    difference = closed.mean() - opened.mean()
    variance = v1 / n1 + v2 / n2
    df = variance**2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) if variance else None
    t = difference / math.sqrt(variance) if variance else None
    p = 2 * stats.t.sf(abs(t), df) if t is not None else None
    pooled = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    y = np.r_[closed, opened]
    observed = abs(difference)
    hits = 0
    total = 0
    for indices in itertools.combinations(range(len(y)), n1):
        selected = set(indices)
        d = y[list(selected)].mean() - y[[i for i in range(len(y)) if i not in selected]].mean()
        hits += abs(d) >= observed - 1e-12
        total += 1
    return clean(
        {
            "unit": "model",
            "n_closed": n1,
            "n_open": n2,
            "closed_mean": closed.mean(),
            "closed_sd": closed.std(ddof=1),
            "open_mean": opened.mean(),
            "open_sd": opened.std(ddof=1),
            "difference_closed_minus_open": difference,
            "welch_t": t,
            "welch_df": df,
            "welch_p": p,
            "exact_permutation_p": hits / total,
            "permutations": total,
            "cohen_d": difference / pooled if pooled else None,
        }
    )


def summarize(scores, items, outdir, root=ROOT, protocol="baseline"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    qmap = {q["id"]: q for q in items}
    records = {}
    judges = set()
    for path in scores:
        for r in read_jsonl(path):
            if r.get("status") != "ok" or r.get("protocol", "baseline") != protocol:
                continue
            if r["question_id"] not in qmap:
                raise ValueError("评分题目不在题库：" + r["question_id"])
            if r.get("question_hash") and r["question_hash"] != question_hash(
                qmap[r["question_id"]]
            ):
                raise ValueError("评分对应的题目版本不同：" + r["question_id"])
            key = (r["question_id"], r["model"])
            if key in records:
                raise ValueError("输入含重复的题目/模型评分，请选定一次运行：" + str(key))
            finite_score(r["score"])
            records[key] = r
            judges.add((r.get("judge"), r.get("judge_config_hash")))
    if not records:
        raise ValueError("没有匹配的成功评分记录")
    if len(judges) > 1:
        raise ValueError("请分别分析不同评分器或不同评分设置的记录")
    models = sorted({m for _, m in records})
    qids = [q["id"] for q in items if any((q["id"], m) in records for m in models)]
    if any((qid, m) not in records for qid in qids for m in models):
        raise ValueError("逐题模型评分面板不完整，请补齐缺失评分后再统计")
    y = np.array([[records[(qid, m)]["score"] for m in models] for qid in qids])
    levels = [qmap[qid]["level"] for qid in qids]
    settings = read_json(root / "configs/evaluation.json")
    long = [
        {
            "question_id": qid,
            "level": qmap[qid]["level"],
            "domain": qmap[qid]["domain"],
            "model": m,
            "score": float(y[i, j]),
        }
        for i, qid in enumerate(qids)
        for j, m in enumerate(models)
    ]
    write_csv(outdir / "scores_long.csv", long)
    metrics = item_metrics(y, qids, levels)
    write_json(outdir / "item_metrics.json", metrics)
    level_means = {m: {} for m in models}
    domain_rows = []
    for j, m in enumerate(models):
        for level in LEVELS:
            values = [y[i, j] for i, qid in enumerate(qids) if qmap[qid]["level"] == level]
            if values:
                level_means[m][level] = float(np.mean(values))
            for domain in DOMAINS:
                group = [
                    y[i, j]
                    for i, qid in enumerate(qids)
                    if qmap[qid]["level"] == level and qmap[qid]["domain"] == domain
                ]
                if group:
                    domain_rows.append(
                        {
                            "model": m,
                            "level": level,
                            "domain": domain,
                            "n_questions": len(group),
                            "mean_score": float(np.mean(group)),
                        }
                    )
    complete_levels = all(set(v) == set(LEVELS) for v in level_means.values())
    types = {
        k: v["type"] for k, v in read_json(root / "configs/models.example.json")["models"].items()
    }
    summary = {
        "n_questions_scored": len(qids),
        "n_questions_in_dataset": len(items),
        "n_models": len(models),
        "level_means": level_means,
        "domain_level_means": domain_rows,
    }
    if complete_levels:
        summary["overall_scores"] = {
            m: sum(v[l] * settings["level_weights"][l] for l in LEVELS)
            for m, v in level_means.items()
        }
        summary["weight_sensitivity"] = weight_sensitivity(level_means, settings["weight_variants"])
        summary["open_closed_comparison"] = group_comparison(summary["overall_scores"], types)
    write_json(outdir / "summary.json", clean(summary))
    return clean(summary)


def consistency(input_csv, outdir, iterations=2000, seed=42):
    rows = read_csv(input_csv)
    if len({r["response_id"] for r in rows}) != len(rows):
        raise ValueError("response_id重复")
    columns = [
        "baseline",
        "repeat",
        "qwen_judge",
        "kimi_judge",
        "deepseek_judge",
        "synonym",
        "format",
        "expert_1",
        "expert_2",
        "expert_3",
    ]
    values = {c: np.array([finite_score(float(r[c])) for r in rows]) for c in columns}
    base = values["baseline"]
    out = {}
    for col in ["repeat", "synonym", "format"]:
        out[col] = paired_metrics(base, values[col], iterations, seed)
    cross = [
        paired_metrics(base, values[c], iterations, seed)
        for c in ["qwen_judge", "kimi_judge", "deepseek_judge"]
    ]
    crossmean = np.mean([values[c] for c in ["qwen_judge", "kimi_judge", "deepseek_judge"]], axis=0)
    out["cross_judge"] = {
        "pairs": cross,
        "mean_pair_r": np.mean([v["r"] for v in cross]),
        "mean_pair_mae": np.mean([v["mae"] for v in cross]),
        "mean_pair_icc_2_1": np.mean([v["icc_2_1"] for v in cross]),
        "bias_against_three_judge_mean": paired_metrics(base, crossmean, iterations, seed),
    }
    expert = np.column_stack([values[c] for c in ["expert_1", "expert_2", "expert_3"]])
    out["against_expert_mean"] = paired_metrics(base, expert.mean(axis=1), iterations, seed)
    expert_pairs = [
        paired_metrics(expert[:, a], expert[:, b], iterations, seed)
        for a, b in itertools.combinations(range(3), 2)
    ]
    out["experts"] = {
        "icc_2_1": icc21(expert),
        "icc_ci95": bootstrap_icc(expert, iterations, seed),
        "kendall_w": kendall_w(expert.T),
        "mean_pair_r": np.mean([v["r"] for v in expert_pairs]),
        "mean_pair_mae": np.mean([v["mae"] for v in expert_pairs]),
    }
    write_json(Path(outdir) / "consistency.json", clean(out))
    return clean(out)


def prompt_sensitivity(input_csv, outdir, iterations=2000, seed=42):
    rows = read_csv(input_csv)
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)
    columns = ["baseline", "p1", "p2_relaxed", "p2_strict", "p3"]
    arrays = {c: [] for c in columns}
    model_sets = []
    for qid, group in sorted(groups.items()):
        models = [r["model"] for r in group]
        if len(set(models)) != len(models):
            raise ValueError("同题同模型出现重复记录")
        model_sets.append(set(models))
        for c in columns:
            arrays[c].append(np.mean([finite_score(float(r[c])) for r in group]))
    if any(s != model_sets[0] for s in model_sets):
        raise ValueError("各题参与敏感性比较的模型不一致")
    out = {
        "paired_unit": "question_mean_across_the_same_models",
        "n_questions": len(groups),
        "n_models": len(model_sets[0]),
        "variants": {
            c: paired_metrics(arrays[c], arrays["baseline"], iterations, seed) for c in columns[1:]
        },
    }
    write_json(Path(outdir) / "prompt_sensitivity.json", clean(out))
    return clean(out)


def self_preference(input_csv, outdir, root=ROOT):
    import pandas as pd
    import statsmodels.formula.api as smf

    rows = read_csv(input_csv)
    judge_columns = {
        "baseline": "GLM-5",
        "qwen_judge": "Qwen3.6-Max",
        "kimi_judge": "Kimi K3",
        "deepseek_judge": "DeepSeek-V4-Pro",
    }
    long = []
    if len({r["response_id"] for r in rows}) != len(rows):
        raise ValueError("response_id重复")
    for r in rows:
        for col, judge in judge_columns.items():
            long.append(
                {
                    "response_id": r["response_id"],
                    "candidate_model": r["candidate_model"],
                    "judge": judge,
                    "score": finite_score(float(r[col])),
                    "self_glm": int(judge == "GLM-5" and r["candidate_model"] == "GLM-5"),
                }
            )
    frame = pd.DataFrame(long)
    fit = smf.ols("score ~ C(response_id) + C(judge) + self_glm", data=frame).fit(
        cov_type="cluster", cov_kwds={"groups": frame["response_id"]}
    )
    ci = fit.conf_int().loc["self_glm"].tolist()
    out = {
        "glm_self_effect": float(fit.params["self_glm"]),
        "ci95": ci,
        "p": float(fit.pvalues["self_glm"]),
        "n_responses": len(rows),
        "standard_errors": "clustered_by_response",
    }
    # The same response sample is used in every leave-one-judge-out comparison.
    schemes = {
        "all": list(judge_columns),
        **{
            judge: [c for c in judge_columns if c != column]
            for column, judge in judge_columns.items()
        },
    }
    rankings = {}
    for name, columns in schemes.items():
        means = defaultdict(list)
        for r in rows:
            means[r["candidate_model"]].append(float(np.mean([float(r[c]) for c in columns])))
        models = sorted(means)
        values = [float(np.mean(means[m])) for m in models]
        ranks = stats.rankdata(-np.asarray(values))
        rankings[name] = {
            "scores": dict(zip(models, values)),
            "ranks": dict(zip(models, ranks.tolist())),
        }
    models = sorted(rankings["all"]["ranks"])
    baseline = [rankings["all"]["ranks"][m] for m in models]
    for name in rankings:
        rankings[name]["spearman_with_all"] = correlation(
            baseline, [rankings[name]["ranks"][m] for m in models]
        )
    out["leave_one_judge_out"] = rankings
    write_json(Path(outdir) / "self_preference.json", clean(out))
    return clean(out)

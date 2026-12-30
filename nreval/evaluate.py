"""Answer with question text only; grade with a reference and five criteria."""

from __future__ import annotations
import json, math, re
from .data import ROOT, read_json, read_jsonl, append_jsonl, digest, question_hash, finite_score
from .api import chat, model_fingerprint, utc_now


def answer_messages(item, protocol="baseline", root=ROOT):
    protocols = read_json(root / "prompts/answer.json")
    if protocol == "temperature_05":
        protocol = "baseline"
    text = item["question"]
    if "options" in item:
        text += "\n" + "\n".join(k + ". " + v for k, v in item["options"].items())
    return [
        {"role": "system", "content": protocols[protocol]["system"]},
        {"role": "user", "content": text},
    ]


def parse_json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("评分结果必须为JSON对象")
    return value


def selected_option(text):
    try:
        obj = json.loads(text)
        answer = obj.get("answer") or obj.get("option")
        if isinstance(answer, str) and re.fullmatch("[ABCD]", answer.strip().upper()):
            return answer.strip().upper()
    except (ValueError, AttributeError):
        pass
    compact = text.strip()
    explicit = list(
        re.finditer(
            r"(?:最终答案|正确答案|正确选项|答案|应选|我选择|选择|ANSWER)\s*[】\]]?\s*[:：为是]?\s*[（(【\[]?\s*\**\s*([ABCD])(?![A-Za-z])",
            compact,
            re.I,
        )
    )
    if explicit:
        if len({m.group(1).upper() for m in explicit}) != 1:
            return None
        if any(
            re.match(r"\s*\**\s*[或和及、,/]\s*[ABCD](?![A-Za-z])", compact[m.end() :], re.I)
            for m in explicit
        ):
            return None
        return explicit[0].group(1).upper()
    found = re.match(r"^\s*\**([ABCD])(?:\s*$|[.。、:：）)\s])", compact, re.I)
    if found:
        return found.group(1).upper()
    return None


def score_dimensions(dimensions, rubric):
    """Combine the five AI-assigned scores using the configured rubric weights."""
    names = [d["key"] for d in rubric["dimensions"]]
    weights = [d["weight"] for d in rubric["dimensions"]]
    if len(names) != 5 or len(set(names)) != 5:
        raise ValueError("评分规程必须包含五个不同维度")
    if any(
        isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0
        for w in weights
    ) or not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("五维权重必须为非负有限数值，且总和为1")
    if set(dimensions) != set(names):
        raise ValueError("必须返回且仅返回规定的五个维度")
    values = {key: finite_score(dimensions[key]) for key in names}
    return round(sum(values[d["key"]] * d["weight"] for d in rubric["dimensions"]), 6)


def judge_messages(item, response, root=ROOT):
    level_key = {"知识认知": "knowledge", "理解应用": "application", "操作方案生成": "operation"}[
        item["level"]
    ]
    system = (root / "prompts" / ("judge_" + level_key + ".txt")).read_text(encoding="utf-8")
    rubric = read_json(root / "configs/rubrics.json")[item["level"]]
    system += "\n维度定义与权重：\n" + json.dumps(rubric, ensure_ascii=False)
    content = {
        "question": item["question"],
        "reference_answer": item["answer"],
        "reference_explanation": item["explanation"],
        "sources": item["sources"],
        "candidate_response": response,
    }
    if "options" in item:
        content["options"] = item["options"]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(content, ensure_ascii=False)},
    ]


def run_answers(items, cfg, output, protocol="baseline", root=ROOT, limit=None, caller=chat):
    settings = read_json(root / "configs/evaluation.json")
    parameters = dict(settings["answer_parameters"])
    if protocol == "temperature_05":
        parameters["temperature"] = 0.5
    fingerprint = digest(
        {
            "model_config": model_fingerprint(cfg, parameters),
            "extra_body": cfg.get("extra_body", {}),
            "supports_temperature": cfg.get("supports_temperature", True),
            "prompt": read_json(root / "prompts/answer.json"),
        }
    )
    completed = {
        (r["question_id"], r["question_hash"], r["protocol"], r["model_config_hash"])
        for r in read_jsonl(output)
        if r.get("status") == "ok"
    }
    count = 0
    for item in items:
        ident = (item["id"], question_hash(item), protocol, fingerprint)
        if ident in completed:
            continue
        if limit is not None and count >= limit:
            break
        record = {
            "question_id": item["id"],
            "question_hash": ident[1],
            "model": cfg["name"],
            "protocol": protocol,
            "model_config_hash": fingerprint,
            "created_at": utc_now(),
        }
        try:
            record["response"], record["api"] = caller(
                cfg, answer_messages(item, protocol, root), parameters
            )
            record["status"] = "ok"
        except (RuntimeError, ValueError) as exc:
            record.update(status="error", error=str(exc))
        append_jsonl(output, record)
        count += 1
        if record["status"] == "ok":
            completed.add(ident)
    return count


def run_scores(items, answers, cfg, output, root=ROOT, limit=None, caller=chat):
    qmap = {q["id"]: q for q in items}
    settings = read_json(root / "configs/evaluation.json")
    parameters = settings["judge_parameters"]
    rubrics = read_json(root / "configs/rubrics.json")
    fingerprint = digest(
        {
            "model_config": model_fingerprint(cfg, parameters),
            "extra_body": cfg.get("extra_body", {}),
            "supports_temperature": cfg.get("supports_temperature", True),
            "prompts": [
                (root / "prompts" / ("judge_" + k + ".txt")).read_text(encoding="utf-8")
                for k in ["knowledge", "application", "operation"]
            ],
            "rubrics": rubrics,
        }
    )
    done = {
        (r["question_id"], r["model"], r["protocol"], r["response_hash"], r["judge_config_hash"])
        for r in read_jsonl(output)
        if r.get("status") == "ok"
    }
    latest = {}
    for r in read_jsonl(answers):
        if r.get("status") == "ok":
            latest[(r["question_id"], r["model"], r["protocol"])] = r
    count = 0
    for response in latest.values():
        if response["question_id"] not in qmap:
            continue
        item = qmap[response["question_id"]]
        if response["question_hash"] != question_hash(item):
            raise ValueError("题目版本与作答不符：" + item["id"])
        response_hash = digest(response["response"])
        key = (item["id"], response["model"], response["protocol"], response_hash, fingerprint)
        if key in done:
            continue
        if limit is not None and count >= limit:
            break
        record = {
            "question_id": item["id"],
            "question_hash": question_hash(item),
            "level": item["level"],
            "domain": item["domain"],
            "model": response["model"],
            "protocol": response["protocol"],
            "judge": cfg["name"],
            "judge_config_hash": fingerprint,
            "response_hash": response_hash,
            "created_at": utc_now(),
        }
        try:
            option = selected_option(response["response"]) if item["level"] == "知识认知" else None
            if item["level"] == "知识认知" and option != item["answer"]:
                record.update(
                    score=0.0,
                    selected_option=option,
                    answer_correct=False,
                    dimensions={},
                    rationale="所选答案与标准答案不符或没有明确给出唯一选项。",
                )
            else:
                text, api = caller(
                    cfg, judge_messages(item, response["response"], root), parameters
                )
                graded = parse_json_object(text)
                record.update(
                    dimensions=graded["dimensions"],
                    rationale=graded.get("rationale", ""),
                    score=score_dimensions(graded["dimensions"], rubrics[item["level"]]),
                    api=api,
                )
                if item["level"] == "知识认知":
                    record.update(selected_option=option, answer_correct=True)
            record["status"] = "ok"
            done.add(key)
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            record.update(status="error", error=str(exc))
        append_jsonl(output, record)
        count += 1
    return count


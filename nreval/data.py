"""Read the 18 published JSON question files and validate their structure."""

from __future__ import annotations
import hashlib, json, math
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ["知识认知", "理解应用", "操作方案生成"]
DOMAINS = ["土地资源", "地质勘查", "国土空间规划", "测绘", "林业", "海洋"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    return hashlib.sha256(value).hexdigest()


def question_hash(item):
    return digest(
        {
            k: item[k]
            for k in ["id", "level", "domain", "question", "answer", "explanation", "sources"]
            if k in item
        }
        | ({"options": item["options"]} if "options" in item else {})
    )


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def load_questions(root=ROOT, level=None, domain=None):
    root = Path(root)
    manifest = read_json(root / "data/manifest.json")
    items = []
    for file in manifest["files"]:
        if level and file["level"] != level:
            continue
        if domain and file["domain"] != domain:
            continue
        rows = read_json(root / file["path"])
        if not isinstance(rows, list):
            raise ValueError("题目文件必须是JSON数组：" + file["path"])
        items.extend(rows)
    return items


def validate_dataset(root=ROOT):
    root = Path(root)
    manifest = read_json(root / "data/manifest.json")
    ids = set()
    counts = Counter()
    checks = []
    for file in manifest["files"]:
        path = root / file["path"]
        rows = read_json(path)
        if digest(path.read_bytes()) != file["sha256"]:
            raise ValueError("文件哈希不符：" + file["path"])
        if len(rows) != file["count"]:
            raise ValueError("题数不符：" + file["path"])
        for q in rows:
            required = {
                "id",
                "level",
                "domain",
                "question_type",
                "question",
                "answer",
                "explanation",
                "sources",
            }
            if not required <= q.keys():
                raise ValueError("缺少字段：" + str(q.get("id")))
            if q["id"] in ids:
                raise ValueError("ID重复：" + q["id"])
            ids.add(q["id"])
            counts[(q["level"], q["domain"])] += 1
            if q["level"] != file["level"] or q["domain"] != file["domain"]:
                raise ValueError("层级/领域错位：" + q["id"])
            for name in ["question", "answer", "explanation"]:
                if not isinstance(q[name], str) or not q[name].strip():
                    raise ValueError("空字段：" + q["id"] + "/" + name)
            if not isinstance(q["sources"], list) or not q["sources"]:
                raise ValueError("缺少来源：" + q["id"])
            for source in q["sources"]:
                if not source.get("title") or not source.get("section"):
                    raise ValueError("来源缺少题名/定位：" + q["id"])
            if q["level"] == "知识认知":
                if (
                    q["question_type"] != "single_choice"
                    or set(q.get("options", {})) != set("ABCD")
                    or q["answer"] not in "ABCD"
                    or len(q["answer"]) != 1
                ):
                    raise ValueError("单选题结构有误：" + q["id"])
                if len(set(q["options"].values())) != 4:
                    raise ValueError("选项文本重复：" + q["id"])
            elif "options" in q:
                raise ValueError("主观题/工具题不应含options：" + q["id"])
        checks.append({"path": file["path"], "count": len(rows)})
    if len(ids) != manifest["total_questions"] or len(checks) != 18:
        raise ValueError("总题数/分文件数量不符")
    for level, by_domain in manifest["counts"].items():
        for domain, n in by_domain.items():
            if counts[(level, domain)] != n:
                raise ValueError("六领域配额不符")
    return {"total_questions": len(ids), "files": checks, "passed": True}


def finite_score(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 10
    ):
        raise ValueError("分数必须为0至10之间的有限数值")
    return float(value)

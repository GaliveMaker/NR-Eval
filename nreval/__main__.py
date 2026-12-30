"""Command-line entry points for NR-Eval."""

from __future__ import annotations
import argparse, json
from pathlib import Path
from .data import ROOT, LEVELS, DOMAINS, load_questions, validate_dataset, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description="NR-Eval JSON题库与评测工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="核对题目字段、文件哈希和三层六领域配额")
    for name in ["answer", "score"]:
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(ROOT / "configs/models.local.json"))
        p.add_argument("--model", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--level", choices=LEVELS)
        p.add_argument("--domain", choices=DOMAINS)
        p.add_argument("--limit", type=int)
        if name == "answer":
            p.add_argument(
                "--protocol",
                default="baseline",
                choices=["baseline", "paraphrase", "free_format", "numbered", "temperature_05"],
            )
            p.add_argument("--sample")
        else:
            p.add_argument("--answers", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--scores", required=True, nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--protocol", default="baseline")
    for name in ["consistency", "prompt-sensitivity", "self-preference"]:
        p = sub.add_parser(name)
        p.add_argument("--input", required=True)
        p.add_argument("--output", required=True)
        if name != "self-preference":
            p.add_argument("--bootstrap", type=int, default=2000)
            p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("deduplicate")
    p.add_argument("--output", required=True)
    p.add_argument("--against")
    p.add_argument("--embeddings")
    p.add_argument("--threshold", type=float, default=0.85)
    p.add_argument("--semantic-threshold", type=float, default=0.9)
    p = sub.add_parser("sample")
    p.add_argument("--scheme", choices=["consistency500", "prompt180"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    p = sub.add_parser("reference")
    p.add_argument("--input", required=True, help="含question、source_texts等字段的JSON文件")
    p.add_argument("--config", default=str(ROOT / "configs/models.local.json"))
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {}
    if args.command == "validate":
        result = validate_dataset()
    elif args.command in ["answer", "score"]:
        from .api import resolve_model
        from .evaluate import run_answers, run_scores

        cfg = resolve_model(args.config, args.model)
        items = load_questions(level=args.level, domain=args.domain)
        if args.command == "answer":
            if args.sample:
                entries = read_json(args.sample)["questions"]
                ids = {
                    e["question_id"]
                    for e in entries
                    if e.get("model") == args.model or args.model in e.get("models", [])
                }
                items = [q for q in items if q["id"] in ids]
            result = {
                "processed": run_answers(items, cfg, args.output, args.protocol, limit=args.limit)
            }
        else:
            result = {
                "processed": run_scores(items, args.answers, cfg, args.output, limit=args.limit)
            }
    elif args.command == "analyze":
        from .statistics import summarize

        result = summarize(args.scores, load_questions(), args.output, protocol=args.protocol)
    elif args.command in ["consistency", "prompt-sensitivity", "self-preference"]:
        from .statistics import consistency, prompt_sensitivity, self_preference

        if args.command == "self-preference":
            result = self_preference(args.input, args.output)
        else:
            result = {"consistency": consistency, "prompt-sensitivity": prompt_sensitivity}[
                args.command
            ](args.input, args.output, args.bootstrap, args.seed)
    elif args.command == "deduplicate":
        from .deduplicate import find_duplicates

        result = find_duplicates(
            load_questions(),
            args.output,
            args.threshold,
            read_json(args.against) if args.against else None,
            args.embeddings,
            args.semantic_threshold,
        )
        result = {"candidate_pairs": len(result["pairs"]), "clusters": len(result["clusters"])}
    elif args.command == "sample":
        from .sampling import sample

        result = {"questions": len(sample(load_questions(), args.scheme, args.output, args.seed))}
    elif args.command == "reference":
        from .api import resolve_model, chat
        from .evaluate import parse_json_object

        protocol = read_json(ROOT / "prompts/reference.json")
        provided = read_json(args.input)
        if not provided.get("source_texts"):
            raise ValueError("参考答案编写需要source_texts正文材料")
        response, api = chat(
            resolve_model(args.config, args.model),
            [
                {"role": "system", "content": protocol["system"]},
                {"role": "user", "content": json.dumps(provided, ensure_ascii=False)},
            ],
            {"temperature": 0.1, "max_tokens": 8192},
        )
        write_json(args.output, {"reference": parse_json_object(response), "api": api})
        result = {"output": args.output}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

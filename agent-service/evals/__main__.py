"""从 agent-service 目录运行 python -m evals。"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

from .metrics import normalized
from .report import TITLES, markdown, summarize

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "intent": ["intent.jsonl"],
    "retrieval": ["clauses.jsonl"],
    "agent": ["tasks.jsonl", "clauses.jsonl"],
}


def positive(value): #校验命令行输入的参数 -1报错 后面会用到：
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description="安心保量化评测。每个命令生成独立的原始记录和报告。")
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind, title in TITLES.items():
        command = sub.add_parser(kind, help=title)
        command.add_argument("--timeout", type=positive, default=90, help="单次操作超时秒数")
        if kind in DATASETS:
            command.add_argument("--cases", type=Path, help="自定义 UTF-8 JSONL 题集")
            command.add_argument("--limit", type=positive, help="只采集前 N 条")
        if kind == "agent":
            command.add_argument(
                "--judge-model", nargs="?", const="", metavar="MODEL",
                help="启用语义评审，省略模型名时使用 CHAT_MODEL",
            )
        if kind == "perf":
            command.add_argument("--base-url", default="http://127.0.0.1:8001")
            command.add_argument("--requests", type=positive, default=10)
            command.add_argument("--warmup", type=int, default=1)
            command.add_argument("--concurrency", type=positive, default=2)
            command.add_argument("--prompt", default="我有社保，想了解医疗险，选产品前需要提供哪些信息？")
    score = sub.add_parser("score", help="复核后从 run.json 离线重算，无需连接服务")
    score.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.kind == "perf" and (args.warmup < 0 or args.concurrency > args.requests or not args.prompt.strip()):
        parser.error("预热次数应 ≥ 0，并发数应 ≤ 请求数，问题不能为空")
    return args


def read_cases(args):
    from typing import get_args
    from app.agents.schemas import Intent

    paths = [args.cases] if args.cases else [ROOT / "data" / name for name in DATASETS[args.kind]]
    cases = []
    ids = set()
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            case = json.loads(line)
            location = f"{path.name} 第 {line_no} 行"
            if not case.get("id") or case["id"] in ids or not case.get("query", "").strip():
                raise ValueError(f"{location} 需要唯一 id 和非空 query")
            if args.kind == "intent":
                if case.get("intent") not in get_args(Intent):
                    raise ValueError(f"{location} 意图不在项目的 Intent 中")
            else:
                if args.kind == "agent" and sum(
                    key in case for key in ("product_id", "categories", "save_product_id", "no_tool")
                ) != 1:
                    raise ValueError(f"{location} 需要且只能有一种任务类型")
                if args.kind == "retrieval" or "product_id" in case:
                    evidence = case.get("evidence")
                    if type(case.get("product_id")) is not int or not isinstance(evidence, list) or not evidence:
                        raise ValueError(f"{location} 需要整数 product_id 及非空 evidence 数组")
                    if not all(isinstance(s, str) and normalized(s) for s in evidence):
                        raise ValueError(f"{location} 证据片段无效")
                if "no_tool" in case and case["no_tool"] is not True:
                    raise ValueError(f"{location} 无工具任务需要 no_tool 为 true")
                if "save_product_id" in case and type(case["save_product_id"]) is not int:
                    raise ValueError(f"{location} save_product_id 应为整数")
                if "categories" in case:
                    categories = case["categories"]
                    if not isinstance(categories, list) or not categories or not all(
                        isinstance(category, str) and category.strip() for category in categories
                    ):
                        raise ValueError(f"{location} categories 应为非空险种数组")
                for expr in case.get("answer_patterns", []):
                    re.compile(expr)
            cases.append(case)
            ids.add(case["id"])
    if not cases:
        raise ValueError("题集为空")
    return cases[:args.limit]


async def collect(args, run):
    if args.kind == "perf":
        from .benchmark import benchmark
        run.update(await benchmark(args))
        return

    cases = read_cases(args)
    serialized = json.dumps(cases, ensure_ascii=False, sort_keys=True)
    run["dataset_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
    if args.kind == "retrieval":
        from .retrieval import collect as retrieve
        records = retrieve(cases, args.timeout)
    else:
        from app.core.config import settings
        from .agent import intents, tasks
        run["model"] = settings.llm.chat_model
        if args.kind == "intent":
            records = intents(cases, args.timeout)
        else:
            from .judge import make_judge
            judge = None
            if args.judge_model is not None:
                run["judge_model"] = args.judge_model or settings.llm.chat_model
                judge = make_judge(run["judge_model"])
            records = tasks(cases, args.timeout, judge)

    try:
        index = 0
        async for row in records:
            label = cases[index]["id"]
            index += 1
            run["rows"].append(row)
            issue = row.get("error") or row.get("label_error") or row.get("errors") or row.get("judge_error")
            print(f"[{index}/{len(cases)}] {label} {issue or ''}", flush=True)
    finally:
        if "app.rag" in sys.modules:
            from app.rag import close_rag, retriever
            try:
                await retriever.vector_store.aclient.close()
            finally:
                close_rag()
        if "app.infra.database" in sys.modules:
            from app.infra.database import close_database
            await close_database()


def main():
    args = parse_args()
    now = datetime.now(timezone.utc)
    if args.kind == "score":
        run = json.loads(args.input.read_text(encoding="utf-8-sig"))
    else:
        run = {"kind": args.kind, "created_at": now.isoformat(), "rows": []}
        asyncio.run(collect(args, run))

    scores = summarize(run)
    directory = ROOT / "reports" / f"{now:%Y%m%dT%H%M%S%fZ}-{args.kind}"
    directory.mkdir(parents=True)
    for name, content in (("run", run), ("summary", scores)):
        (directory / f"{name}.json").write_text(
            json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    report = markdown(run, scores)
    (directory / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print("报告目录", directory)
    if scores.get("errors") or scores.get("unresolved_labels") or scores.get("quality", {}).get("judge_errors"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

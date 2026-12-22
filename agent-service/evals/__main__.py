"""从 agent-service 目录运行 python -m evals。"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

from .metrics import agent_outcome, normalized
from .report import TITLES, markdown, review_markdown, summarize

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "intent": ["intent.jsonl"],
    "retrieval": ["clauses.jsonl"],
    "agent": ["tasks.jsonl", "clauses.jsonl"],
}
EXTRA_DATASETS = {
    "retrieval": ["clauses_extra.jsonl"],
    "agent": ["tasks_extra.jsonl", "clauses_extra.jsonl"],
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
        command.add_argument("--timeout", type=positive, default=90, help="单次操作超时秒数") #添加多少秒超时
        if kind in DATASETS:
            source = command.add_mutually_exclusive_group()
            source.add_argument("--cases", type=Path, help="自定义 UTF-8 JSONL 题集")
            if kind in EXTRA_DATASETS:
                source.add_argument("--baseline", action="store_true", help="使用最初的 28 道 Agent 题或 20 道条款题")
            command.add_argument("--limit", type=positive, help="只采集前 N 条")
        if kind == "agent":
            command.add_argument(
                "--case-id", nargs="+", metavar="ID", help="仅运行指定的 Agent 题号，可传多个",
            )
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
    judge = sub.add_parser("rejudge", help="复用已有 Agent 回答和证据，仅调用评审模型")
    judge.add_argument("input", type=Path, help="旧 Agent 报告的 run.json")
    judge.add_argument("--judge-model", metavar="MODEL", help="默认为项目 CHAT_MODEL")
    judge.add_argument("--case-id", nargs="+", metavar="ID", help="仅复评指定的条款题")
    judge.add_argument("--limit", type=positive, help="最多复评的回答数")
    judge.add_argument("--timeout", type=positive, default=90, help="单题评审超时秒数")
    judge.add_argument("--only-missing", action="store_true", help="只补评未评审或评审失败的回答")
    judge.add_argument("--resplit", action="store_true", help="重新提取事实，默认沿用原回答的事实文本")
    judge.add_argument("--dry-run", action="store_true", help="列出待评题号，不调用模型或写文件")
    args = parser.parse_args()
    if args.kind == "perf" and (args.warmup < 0 or args.concurrency > args.requests or not args.prompt.strip()):
        parser.error("预热次数应 ≥ 0，并发数应 ≤ 请求数，问题不能为空")
    return args


def read_cases(args):
    from typing import get_args
    from app.agents.schemas import Intent

    files = DATASETS[args.kind]
    if not getattr(args, "baseline", False):
        files = files + EXTRA_DATASETS.get(args.kind, [])
    paths = [args.cases] if args.cases else [ROOT / "data" / name for name in files]
    cases = []
    ids = set()
    for path in paths:
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            case = json.loads(line) #将json转为字典
            location = f"{path.name} 第 {line_no} 行"
            if not case.get("id") or case["id"] in ids or not case.get("query", "").strip():
                raise ValueError(f"{location} 需要唯一 id 和非空 query")
            if args.kind == "intent":
                if case.get("intent") not in get_args(Intent):
                    raise ValueError(f"{location} 意图不在项目的 Intent 中")
            else:
                if args.kind == "agent" and sum(
                    key in case for key in ("product_id", "categories", "save_product_id", "no_tool", "match_status")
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
                if "match_status" in case and (
                    case["match_status"] not in {"ambiguous", "not_found"}
                    or not isinstance(case.get("product_hint"), str) or not case["product_hint"].strip()
                ):
                    raise ValueError(f"{location} 产品澄清题需要合法的 match_status 和 product_hint")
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
    if args.kind == "agent" and args.case_id:
        selected = set(args.case_id)
        missing = selected.difference(case["id"] for case in cases)
        if missing:
            raise ValueError(f"题集中未找到题号 {', '.join(sorted(missing))}")
        cases = [case for case in cases if case["id"] in selected]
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


async def rejudge(args, run, now):
    from .judge import make_judge, prepare_facts, select_rows

    selected = select_rows(run, args.case_id, args.only_missing, args.limit)
    ids = [row["case"]["id"] for row in selected]
    print(f"待复评 {len(ids)} 题", " ".join(ids))
    for row in selected:
        prepare_facts(row, resplit=args.resplit)
    fixed = [row["fact_set"]["texts"] for row in selected if row.get("fact_set")]
    print(f"固定 {len(fixed)} 题共 {sum(map(len, fixed))} 条事实，重新提取 {len(ids) - len(fixed)} 题")
    if args.dry_run or not ids:
        return False

    from app.core.config import settings

    model = args.judge_model or settings.llm.chat_model
    evaluate = make_judge(model)
    run["judge_model"] = model
    run["rejudge"] = {
        "created_at": now.isoformat(), "input": args.input.parent.name,
        "model": model, "case_ids": ids,
        "fixed_answers": len(fixed), "fixed_facts": sum(map(len, fixed)),
    }
    for index, row in enumerate(selected, 1):
        await evaluate(row, args.timeout)
        print(f"[{index}/{len(ids)}] {row['case']['id']} {row.get('judge_error', '')}", flush=True)
    return True


def main():
    args = parse_args()
    now = datetime.now(timezone.utc)
    if args.kind in {"score", "rejudge"}:
        run = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.kind == "rejudge" and not asyncio.run(rejudge(args, run, now)):
            return
        if run["kind"] == "agent":
            # 复算目录的逐题记录与新汇总保持一致，原始报告不变。
            for row in run["rows"]:
                row["correct_tool"], row["task_completed"] = agent_outcome(row)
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
    if run["kind"] == "agent":
        details = review_markdown(run)
        if details:
            (directory / "reviews.md").write_text(details, encoding="utf-8")
            report += "\n[查看逐题评审理由和引用原文](reviews.md)\n"
    (directory / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print("报告目录", directory)
    # 局部复评只按本次评审的失败情况退出，避免其他题的历史错误触发重复付费重试。
    if args.kind == "rejudge":
        failed = scores["rejudged_quality"]["judge_errors"]
    else:
        failed = scores.get("errors") or scores.get("unresolved_labels") or scores.get("quality", {}).get("judge_errors")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

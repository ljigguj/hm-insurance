"""离线计分。没有可用样本的指标返回 None，保留真实分母。"""
from collections import Counter
from math import ceil, log2
import re
from statistics import fmean
from unicodedata import normalize

MODES = ("dense", "hybrid", "rerank")
K = 5
REFERENCE = re.compile(r"\[(ref-[\w-]+)\]")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def normalized(text: str) -> str:
    return "".join(c for c in normalize("NFKC", text).lower() if c.isalnum())


def intent_scores(rows):
    expected = Counter(row["intent"] for row in rows)
    predicted = Counter(row.get("prediction") for row in rows)
    correct = Counter(row["intent"] for row in rows if row["intent"] == row.get("prediction"))
    labels = sorted((set(expected) | set(predicted)) - {None})
    by_label = {}
    for label in labels:
        by_label[label] = {
            "n": expected[label],
            "f1": 2 * correct[label] / (expected[label] + predicted[label]),
        }
    return {
        "n": len(rows),
        "errors": predicted[None],
        "accuracy": ratio(sum(correct.values()), len(rows)),
        "macro_f1": fmean(m["f1"] for m in by_label.values()) if labels else None,
        "classes": by_label,
    }


def ranking_scores(relevant, returned):
    gold = set(relevant)
    # 先去掉同一父块的多个子块，保留首次出现的排名。
    ranked = list(dict.fromkeys(returned))[:K]
    hits = [rank for rank, key in enumerate(ranked, 1) if key in gold]
    ideal = sum(1 / log2(i + 1) for i in range(1, min(K, len(gold)) + 1))
    return {
        "recall@5": len(hits) / len(gold),
        "mrr@5": 1 / hits[0] if hits else 0.0,
        "ndcg@5": sum(1 / log2(i + 1) for i in hits) / ideal,
    }


def mean_ranking(rows, mode):
    scores = [ranking_scores(row["gold_ids"], row["rankings"][mode]) for row in rows]
    return {
        key: fmean(s[key] for s in scores) if scores else None
        for key in ("recall@5", "mrr@5", "ndcg@5")
    }


def retrieval_scores(rows):
    labeled = [r for r in rows if r.get("gold_ids")]
    paired = [r for r in labeled if all(m in r["rankings"] for m in MODES)]
    summary = {
        "n": len(rows),
        "unresolved_labels": len(rows) - len(labeled),
        "paired": len(paired),
        "errors": len(labeled) - len(paired),
    }
    for mode in MODES:
        available = [r for r in labeled if mode in r["rankings"]]
        summary[mode] = mean_ranking(paired, mode)
        summary[mode]["errors"] = len(labeled) - len(available)
        if len(available) > len(paired):
            summary[mode]["available_only"] = {"n": len(available), **mean_ranking(available, mode)}
    if paired:
        summary["recall@5_delta_pp"] = {
            f"{end}_vs_{start}": 100 * (summary[end]["recall@5"] - summary[start]["recall@5"])
            for start, end in (("dense", "hybrid"), ("hybrid", "rerank"), ("dense", "rerank"))
        }
    return summary


def citation_ids(answer):
    return REFERENCE.findall(answer)


def cited_documents(row):
    target = row["case"]["product_id"]
    ambiguous = set(row.get("ambiguous_refs", []))
    return {
        key: source for key, source in row["sources"].items()
        if key not in ambiguous and type(source.get("product_id")) is int
        and source["product_id"] == target and source.get("content")
    }


def matched_names(row, product_id):
    """记录的是匹配工具输入的名字。旧报告只有成功时由工具返回的 ID，没有 status。"""
    return list(dict.fromkeys(
        call["product_name"].strip() for call in row.get("calls", [])
        if call.get("name") == "match_product_name"
        and not call.get("invalid") and not call.get("rejected")
        and type(call.get("product_id")) is int and call["product_id"] == product_id
        and call.get("match_status", "matched") == "matched"
        and isinstance(call.get("product_name"), str) and call["product_name"].strip()
    ))


def _recommendation_calls_ok(row):
    """按执行顺序校验推荐，可选的条款核实只能针对已经查询到的候选产品。"""
    categories = set()
    candidate_ids = set()
    # 旧报告只保留了候选名称，无法从数据库追溯当时的在售目录。
    legacy_names = {normalized(name) for name in row["products"]}
    has_ids = any("candidate_ids" in call for call in row["calls"])
    matched_id = None
    queried_ids = set()
    for call in row["calls"]:
        if call.get("rejected"):
            return False
        name = call["name"]
        if name == "query_candidate_products":
            categories.update(call["categories"])
            candidate_ids.update(call.get("candidate_ids", []))
        elif name == "match_product_name":
            matched_id = call.get("product_id")
            if not categories or type(matched_id) is not int or matched_id <= 0:
                return False
            if has_ids:
                if matched_id not in candidate_ids:
                    return False
            elif normalized(call.get("product_name", "")) not in legacy_names:
                return False
        elif name == "query_product_clause":
            if matched_id is None or call.get("product_id") != matched_id or not call.get("valid_query"):
                return False
            queried_ids.add(matched_id)
        else:
            return False
    return categories == set(row["case"]["categories"]) and all(
        doc.get("product_id") in queried_ids for doc in row.get("sources", {}).values()
    )


def agent_outcome(row):
    """检查工具选择和关键参数，再检查实际工具结果及可观察的任务目标。"""
    case = row["case"]
    if "error" in row or any(call.get("invalid") for call in row["calls"]):
        return False, False
    calls = row["calls"]
    answer = row["answer"]
    interrupted = row["interrupted"]
    text = normalize("NFKC", REFERENCE.sub("", answer)).lower()
    # 证据和产品名可忽略标点，回答的数值需区分 1.4、14 和 1.4%。
    pattern_body = re.sub(r"(?<!\d)\.|\.(?!\d)|[^\w.%]|_", "", text)
    patterns_ok = all(re.search(pattern, pattern_body) for pattern in case.get("answer_patterns", []))
    answered = bool(answer.strip()) and patterns_ok and not interrupted
    names = {c["name"] for c in calls}
    if case.get("no_tool"):
        return not calls, not calls and answered

    candidates = "query_candidate_products"
    matcher = "match_product_name"
    matches = [c for c in calls if c["name"] == matcher]
    if "match_status" in case:
        correct = (
            len(calls) == len(matches) == 1
            and matches[0].get("match_status") == case["match_status"]
            and matches[0].get("product_id") is None
            and normalized(case["product_hint"]) in normalized(matches[0]["product_name"])
            and row["tools_succeeded"]
        )
        return correct, correct and answered and not citation_ids(answer)
    if "save_product_id" in case:
        saves = [c for c in calls if c["name"] == "save_insurance_plan"]
        correct = (
            len(saves) == 1 and names <= {candidates, matcher, "save_insurance_plan"}
            and all(c.get("product_id") == case["save_product_id"] for c in matches)
            and saves[0]["product_ids"] == [case["save_product_id"]]
        )
        return correct, correct and interrupted and row["pending_ids"] == [case["save_product_id"]]

    if "categories" in case:
        correct = _recommendation_calls_ok(row)
        body = normalized(text)
        mentioned = any(
            normalized(name) and normalized(name) in body
            for name in row["products"]
        )
        if len(case["categories"]) > 1 and "products_by_category" in row:
            mentioned = all(
                any(normalized(name) and normalized(name) in body
                    for name in row["products_by_category"].get(category, []))
                for category in case["categories"]
            )
        return correct, correct and answered and mentioned and row["tools_succeeded"]

    clause = "query_product_clause"
    lookups = [c for c in calls if c["name"] == clause]
    correct = (
        bool(lookups) and names <= {clause, candidates, matcher}
        and all(c.get("product_id") == case["product_id"] for c in matches)
        and all(
            c.get("product_id") == case["product_id"] and c["valid_query"]
            and not c.get("rejected") for c in lookups
        )
    )
    ids = citation_ids(answer)
    sources = cited_documents(row)
    cited = [sources[key] for key in ids if key in sources]
    found = all(
        any(normalized(snippet) in normalized(doc["content"]) for doc in cited)
        for snippet in case["evidence"]
    )
    return correct, (
        correct and answered and row["tools_succeeded"] and found
        and bool(ids) and len(cited) == len(ids)
    )


def quality_scores(rows):
    """引用按出现次数，事实按原子陈述计数。语义指标仅统计已复核的回答。"""
    answers = [r for r in rows if "product_id" in r["case"] and r.get("answer", "").strip()]
    references = valid = reviewed = reviewed_refs = supported_refs = 0
    claims = supported = judge_errors = 0
    methods = Counter()
    for row in answers:
        refs = citation_ids(row["answer"])
        sources = cited_documents(row)
        resolvable = [key in sources for key in refs]
        references += len(refs)
        valid += sum(resolvable)
        review = row.get("review")
        if review is None:
            if row.get("judge_error"):
                judge_errors += 1
            continue
        if len(review["citations"]) != len(refs) or any(
            type(v) is not bool for v in review["citations"]
        ):
            raise ValueError(f"{row['case']['id']} 引用判断需与回答中的引用逐一对应")
        reviewed += 1
        methods[review["method"]] += 1
        reviewed_refs += len(refs)
        supported_refs += sum(ok and verdict for ok, verdict in zip(resolvable, review["citations"]))
        for claim in review["claims"]:
            if type(claim["supported"]) is not bool or not claim["text"].strip():
                raise ValueError(f"{row['case']['id']} 请填写事实和布尔值 supported")
            claims += 1
            supported += claim["supported"]
    return {
        "questions": sum("product_id" in r["case"] for r in rows),
        "answers": len(answers),
        "answers_with_citations": sum(bool(citation_ids(r["answer"])) for r in answers),
        "citation_count": references,
        "citation_resolution_rate": ratio(valid, references),
        "reviewed_answers": reviewed,
        "review_methods": dict(methods),
        "judge_errors": judge_errors,
        "reviewed_citations": reviewed_refs,
        "citation_accuracy": ratio(supported_refs, reviewed_refs),
        "claims": claims,
        "faithfulness": ratio(supported, claims),
        "unsupported_claim_rate": ratio(claims - supported, claims),
    }


def agent_scores(rows):
    results = [agent_outcome(r) for r in rows]
    required = [result for r, result in zip(rows, results) if not r["case"].get("no_tool")]
    return {
        "n": len(rows),
        "errors": sum("error" in r for r in rows),
        "tool_tasks": len(required),
        "tool_call_accuracy": ratio(sum(correct for correct, _ in required), len(required)),
        "task_completion_rate": ratio(sum(done for _, done in results), len(results)),
        "quality": quality_scores(rows),
    }


def percentile(values, p):
    return sorted(values)[ceil(p * len(values)) - 1] if values else None


def performance_scores(rows, elapsed):
    completed = [r for r in rows if "error" not in r]
    ttft = [r["ttft_ms"] for r in completed]
    latency = [r["duration_ms"] for r in completed]
    return {
        "requests": len(rows),
        "completed": len(completed),
        "errors": len(rows) - len(completed),
        "success_rate": ratio(len(completed), len(rows)),
        "ttft_ms_p50": percentile(ttft, 0.5),
        "ttft_ms_p95": percentile(ttft, 0.95),
        "latency_ms_p50": percentile(latency, 0.5),
        "latency_ms_p95": percentile(latency, 0.95),
        "successful_requests_per_second": ratio(len(completed), elapsed),
        "elapsed_seconds": elapsed,
    }

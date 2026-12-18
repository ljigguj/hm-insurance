"""从原始记录生成汇总，便于复核后离线重算。"""
from .metrics import agent_scores, intent_scores, performance_scores, retrieval_scores

TITLES = {"intent": "意图识别", "retrieval": "检索对照", "agent": "Agent 任务和回答质量", "perf": "SSE 接口性能"}
LABELS = {
    "n": "样本数", "errors": "执行错误数", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
    "classes": "分意图统计", "f1": "F1", "unresolved_labels": "标注未定位题数",
    "paired": "三组均成功的可比题数", "dense": "纯向量", "hybrid": "向量 + BM25（RRF）",
    "available_only": "单组全部成功样本（仅供排查）",
    "rerank": "向量 + BM25（GTE 重排）", "recall@5_delta_pp": "Recall@5 差值（百分点）",
    "tool_tasks": "需要工具的任务数", "tool_call_accuracy": "工具选择和关键参数准确率",
    "task_completion_rate": "任务完成率（按规则）", "quality": "条款问答质量",
    "questions": "条款题数", "answers": "非空回答数", "answers_with_citations": "带引用的回答数",
    "citation_count": "引用次数", "citation_resolution_rate": "编号可解析且产品匹配率",
    "reviewed_answers": "已复核回答数", "review_methods": "复核方式", "judge_errors": "评审失败数",
    "reviewed_citations": "已复核引用次数", "citation_accuracy": "引用准确率",
    "claims": "已复核事实数", "faithfulness": "回答忠实度",
    "unsupported_claim_rate": "幻觉率（无依据事实占比）",
    "requests": "计时请求数", "completed": "成功请求数", "success_rate": "成功率",
    "ttft_ms_p50": "首段文字 P50（ms）", "ttft_ms_p95": "首段文字 P95（ms）",
    "latency_ms_p50": "完成延迟 P50（ms）", "latency_ms_p95": "完成延迟 P95（ms）",
    "successful_requests_per_second": "成功吞吐量（请求/秒）", "elapsed_seconds": "计时窗口（秒）",
}


def summarize(run):
    rows = run["rows"]
    match run["kind"]:
        case "intent":
            return intent_scores(rows)
        case "retrieval":
            return retrieval_scores(rows)
        case "agent":
            return agent_scores(rows)
        case "perf":
            return performance_scores(rows, run["elapsed"])
        case _:
            raise ValueError("未知报告类型")


def table_lines(values, prefix=""):
    for key, value in values.items():
        label = prefix + LABELS.get(key, key)
        if isinstance(value, dict):
            yield from table_lines(value, label + " / ")
            continue
        if value is None:
            display = "暂无可评样本"
        elif isinstance(value, float):
            display = f"{value:.4f}"
        else:
            display = str(value)
        yield f"| {label} | {display} |"


def markdown(run, scores):
    lines = [f"# 安心保 · {TITLES[run['kind']]}", "", f"采集于 {run['created_at']}"]
    if run["kind"] == "perf":
        lines.append(f"并发 {run['concurrency']}，预热 {run['warmup']} 次。延迟仅统计收到正文和结束标记的请求。")
    else:
        lines.append(f"题集指纹 `{run['dataset_sha256']}`")
    if run.get("model"):
        lines.append(f"对话模型 `{run['model']}`")
    lines.extend(["", "| 指标 | 结果 |", "| --- | ---: |", *table_lines(scores)])
    if run["kind"] == "agent":
        lines.extend(["", "语义指标按已复核样本计算。模型评审结果为估计值，详见复核方式和覆盖量。"])
    return "\n".join(lines) + "\n"

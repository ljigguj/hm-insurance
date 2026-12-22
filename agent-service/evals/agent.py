"""使用实际分流器和主图采集结果。独立的内存会话只执行到保存确认。"""
import asyncio
import json
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.schemas import InsuranceAgentContext

from .metrics import agent_outcome


async def intents(cases, timeout):
    from app.agents.intent_router import intent_router

    for case in cases:
        context = (
            f"上轮对话工作流:{case.get('previous_workflow', '')}\n"
            f"上轮对话AI回复:{case.get('previous_reply', '')}"
        )
        row = {"id": case["id"], "query": case["query"], "intent": case["intent"]}
        if case.get("previous_reply"):
            row["context"] = context
        try:
            async with asyncio.timeout(timeout):
                result = await intent_router.route(case["query"], context)
            if isinstance(result, str):
                row.update(prediction="chitchat", path="rule")
            elif result.intent == "fallback" and result.reason == "模型意图识别失败":
                row["error"] = "IntentModelError"
            else:
                row.update(prediction=result.intent, path="model")
        except Exception as exc:
            row["error"] = type(exc).__name__
        yield row


def summarize_call(call, matches, rejected, candidates):
    args = call["args"]
    name = call["name"]
    info = {"name": name}
    if not isinstance(args, dict):
        return {"name": name, "invalid": True}
    if call.get("id") in rejected:
        info["rejected"] = True
    if name == "match_product_name":
        product_name = args.get("product_name")
        if not isinstance(product_name, str) or not product_name.strip():
            return {"name": name, "invalid": True}
        info["product_name"] = product_name
        info["product_id"], info["match_status"] = matches.get(call.get("id"), (None, None))
    elif name == "query_product_clause":
        info["product_id"] = args.get("product_id")
        info["rejected"] = call.get("id") in rejected
        query = args.get("query")
        info["query"] = query
        info["k"] = args.get("k")
        info["valid_query"] = (
            isinstance(query, str) and bool(query.strip())
            and type(args.get("k")) is int and args["k"] > 0
        )
    elif name == "query_candidate_products":
        categories = args.get("categories")
        if not isinstance(categories, list) or not categories or not all(
            isinstance(category, str) and category.strip() for category in categories
        ):
            return {"name": name, "invalid": True}
        info["categories"] = categories
        info["premium_min"] = args.get("premium_min")
        info["limit_per_category"] = args.get("limit_per_category", 5)
        info["candidate_ids"] = candidates.get(call.get("id"), [])
    elif name == "save_insurance_plan":
        plan = args.get("plan")
        items = plan.get("items") if isinstance(plan, dict) else None
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            return {"name": name, "invalid": True}
        info["product_ids"] = [item.get("product_id") for item in items]
    return info


def extract_trace(messages, interrupts):
    #保存ai的操作
    calls = [] #工具调用
    products = [] #工具返回的保险产品名称
    products_by_category = {}
    sources = {} #rag返回的引用来源
    ambiguous = set() #存在歧义的引用编号
    completed = set() #成功执行的工具调用 ID
    matches = {} #工具调用 ID 与真实产品 ID、匹配结果的映射
    candidates = {}  # 每次候选查询实际返回的产品 ID
    rejected = set() #执行失败的工具调用 ID
    for message in messages:
        if isinstance(message, AIMessage):
            calls.extend(message.tool_calls)
            calls.extend(message.invalid_tool_calls)
        elif isinstance(message, ToolMessage):
            if message.status != "success":
                rejected.add(message.tool_call_id)
                continue
            completed.add(message.tool_call_id)
            if message.name not in {"query_product_clause", "query_candidate_products", "match_product_name"}:
                continue
            try:
                payload = json.loads(message.text)
            except ValueError:
                if message.name == "match_product_name":
                    matches[message.tool_call_id] = (message.artifact, None)
                continue
            if message.name == "match_product_name":
                status = payload.get("status") if isinstance(payload, dict) else None
                matches[message.tool_call_id] = (message.artifact, status)
                continue
            if message.name == "query_candidate_products" and isinstance(payload, list):
                candidates[message.tool_call_id] = [
                    p["id"] for p in payload
                    if isinstance(p, dict) and type(p.get("id")) is int
                ]
                for p in payload:
                    if isinstance(p, dict) and isinstance(p.get("name"), str):
                        products.append(p["name"])
                        if isinstance(p.get("category"), str):
                            products_by_category.setdefault(p["category"], []).append(p["name"])
            if message.name == "query_product_clause" and isinstance(payload, dict):
                for key, doc in payload.items():
                    if not isinstance(doc, dict) or not isinstance(doc.get("content"), str):
                        continue
                    if key in sources and sources[key] != doc:
                        ambiguous.add(key)
                    sources[key] = doc
    # 一个编号指向不同条款时，将其标为有歧义。
    for key in ambiguous:
        del sources[key]
    last = messages[-1]
    return {
        "answer": last.text if isinstance(last, AIMessage) and not last.tool_calls else "",
        "calls": [summarize_call(call, matches, rejected, candidates) for call in calls],
        "advisor_stop_reason": last.response_metadata.get("advisor_stop_reason"),
        "tools_succeeded": all(call.get("id") in completed for call in calls),
        "products": products,
        "products_by_category": products_by_category,
        "sources": sources,
        "ambiguous_refs": sorted(ambiguous),
        "interrupted": bool(interrupts),
        "pending_ids": [
            item["product_id"] for interrupt in interrupts
            for item in interrupt.value.get("plan", {}).get("items", [])
        ],
    }


async def run_task(graph, thread_id, query, timeout=None):
    messages = [HumanMessage(content=query)]
    interrupts = ()
    try:
        async with asyncio.timeout(timeout):
            async for event in graph.astream(
                {"messages": messages},
                config={"configurable": {"thread_id": thread_id}, "recursion_limit": 20},
                context=InsuranceAgentContext(user_id=0),
                stream_mode="values", subgraphs=True, version="v2",
            ):
                # 子图等待用户确认时，父图还没收到子图的工具调用消息。
                current = event["data"].get("messages", [])
                if len(current) >= len(messages):
                    messages = current
                if event.get("interrupts"):
                    interrupts = event["interrupts"]
    except Exception as exc:
        # 保留异常发生前的调用轨迹。中间回复不能作为完成的回答参与评审。
        return {**extract_trace(messages, interrupts), "error": type(exc).__name__, "answer": ""}
    return extract_trace(messages, interrupts)


async def tasks(cases, timeout, judge):
    from app.agents.orchestrator import init_insurance_orchestrator

    saver = InMemorySaver()
    graph = init_insurance_orchestrator(saver)
    for case in cases:
        row = {"case": case}
        thread_id = str(uuid4())
        try:
            row.update(await run_task(graph, thread_id, case["query"], timeout))
            row["correct_tool"], row["task_completed"] = agent_outcome(row)
            if "product_id" in case and row["answer"]:
                row["review"] = None
                if judge:
                    await judge(row, timeout)
        except Exception as exc:
            row["error"] = type(exc).__name__
            row["correct_tool"] = False
            row["task_completed"] = False
        finally:
            await saver.adelete_thread(thread_id)
        yield row

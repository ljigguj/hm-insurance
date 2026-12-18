"""通过用户实际使用的 HTTP SSE 接口测首段文字、完成延迟和吞吐。"""
import asyncio
from getpass import getpass
import json
import os
from time import perf_counter
from uuid import UUID

import httpx
from httpx_sse import aconnect_sse


def decode_data(data):
    try:
        return json.loads(data)
    except ValueError:
        return data


async def request_chat(client, thread_id, prompt, timeout):
    body = {"thread_id": thread_id, "message": prompt}
    start = perf_counter()
    first = None
    try:
        async with asyncio.timeout(timeout):
            async with aconnect_sse(client, "POST", "chat", json=body) as stream:
                stream.response.raise_for_status()
                async for event in stream.aiter_sse():
                    data = decode_data(event.data)
                    if event.event == "message" and isinstance(data, str) and data.strip():
                        if first is None:
                            first = perf_counter()
                    elif event.event == "done" and data == "[DONE]":
                        if first is None:
                            return {"error": "EmptyResponse"}
                        return {
                            "ttft_ms": (first - start) * 1000,
                            "duration_ms": (perf_counter() - start) * 1000,
                        }
                    elif event.event in {"error", "interrupt"}:
                        return {"error": event.event}
        return {"error": "MissingDone"}
    except httpx.HTTPStatusError as exc:
        return {"error": f"HTTP_{exc.response.status_code}"}
    except Exception as exc:
        return {"error": type(exc).__name__}


async def benchmark(args):
    token = os.getenv("EVAL_ACCESS_TOKEN") or getpass("评测账号的 access_token（输入隐藏）: ")
    if not token.strip():
        raise ValueError("请提供评测账号的 access_token")
    ids = []
    cleanup_failed = []
    async with httpx.AsyncClient(
        base_url=args.base_url.rstrip("/") + "/api/v1/",
        headers={"Authorization": f"Bearer {token.strip()}"},
        timeout=args.timeout,
        limits=httpx.Limits(max_connections=args.concurrency),
    ) as client:
        try:
            # 每次请求使用独立会话。预创建和清理均在计时窗口外。
            for _ in range(args.requests + args.warmup):
                response = await client.post("chat-threads", json={"title": "SSE 性能评测"})
                response.raise_for_status()
                ids.append(str(UUID(response.json()["id"])))
            for thread_id in ids[:args.warmup]:
                result = await request_chat(client, thread_id, args.prompt, args.timeout)
                if "error" in result:
                    raise ValueError(f"预热失败：{result['error']}")

            workers = asyncio.Semaphore(args.concurrency)

            async def measure(thread_id):
                async with workers:
                    return await request_chat(client, thread_id, args.prompt, args.timeout)

            start = perf_counter()
            rows = await asyncio.gather(*(measure(key) for key in ids[args.warmup:]))
            elapsed = perf_counter() - start
        finally:
            for thread_id in ids:
                try:
                    response = await client.delete(f"chat-threads/{thread_id}")
                    response.raise_for_status()
                except httpx.HTTPError:
                    cleanup_failed.append(thread_id)
            if cleanup_failed:
                print("以下评测会话清理失败", cleanup_failed)
    return {
        "rows": rows, "elapsed": elapsed, "concurrency": args.concurrency,
        "warmup": args.warmup, "prompt": args.prompt, "cleanup_failed": cleanup_failed,
    }

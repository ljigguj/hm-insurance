"""对同一份 Milvus 索引做检索消融，按 PostgreSQL 父块计分。"""
import asyncio

from pymilvus import AnnSearchRequest, RRFRanker
from sqlalchemy import select

from .metrics import K, MODES, normalized


async def load_labels(product_ids):
    from app.infra.database import AsyncSessionFactory
    from app.rag.models import ParentChunk

    stmt = select(ParentChunk.product_id, ParentChunk.id, ParentChunk.content).where(
        ParentChunk.product_id.in_(product_ids)
    )
    documents = {pid: {} for pid in product_ids}
    async with AsyncSessionFactory() as session:
        for pid, parent_id, content in await session.execute(stmt):
            documents[pid][str(parent_id)] = normalized(content)
    return documents


def resolve_gold(case, documents):
    # 切分时 UUID 会重新生成，原文片段必须能唯一定位到当前产品下的一个父块。
    matches = []
    for snippet in case["evidence"]:
        anchor = normalized(snippet)
        ids = [key for key, text in documents.items() if anchor and anchor in text]
        if len(ids) != 1:
            return [], f"证据 {len(matches) + 1} 匹配到 {len(ids)} 个父块"
        matches.append(ids[0])
    return sorted(set(matches)), None


async def search(mode, query, product_id, retriever):
    if mode == "rerank":
        parents = await retriever.retrieve(query, k=K, product_id=product_id)
        return [str(p.id) for p in parents]

    store = retriever.vector_store
    vector = await store.embeddings.aembed_query(query)
    expr = f"product_id == {product_id}"
    params = store.search_params
    common = dict(collection_name=store.collection_name, limit=K, output_fields=["parent_id"])
    if mode == "dense":
        hits = await store.aclient.search(
            **common, data=[vector], anns_field="dense", filter=expr, search_params=params[0],
        )
    else:
        # 与线上检索器相同，每路取 10 个子块。对照组只做倒数排名融合。
        requests = [
            AnnSearchRequest(data=[vector], anns_field="dense", param=params[0], limit=10, expr=expr),
            AnnSearchRequest(data=[query], anns_field="sparse", param=params[1], limit=10, expr=expr),
        ]
        hits = await store.aclient.hybrid_search(**common, reqs=requests, ranker=RRFRanker(k=60))
    return list(dict.fromkeys(hit["entity"]["parent_id"] for hit in hits[0]))


async def collect(cases, timeout):
    from app.rag import retriever

    documents = await load_labels({case["product_id"] for case in cases})
    for case in cases:
        product_id = case["product_id"]
        parents = documents[product_id]
        gold, reason = resolve_gold(case, parents)
        row = {**case, "gold_ids": gold, "rankings": {}, "errors": {}}
        if reason:
            row["label_error"] = reason
        else:
            for mode in MODES:
                try:
                    async with asyncio.timeout(timeout):
                        ranked = await search(mode, case["query"], product_id, retriever)
                    if any(key not in parents for key in ranked):
                        row["errors"][mode] = "Milvus 与 PostgreSQL 父块不一致"
                    else:
                        row["rankings"][mode] = ranked
                except Exception as exc:
                    row["errors"][mode] = type(exc).__name__
        yield row

"""条款问答回归测试。模型、目录和检索结果均使用本地替身。"""
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.advisor_guard import CLAUSE_INSTRUCTION
from app.agents.clause_answers import duration_answer
from app.agents.insurance_advisor import init_insurance_agent
from app.agents.schemas import InsuranceAgentContext, InsuranceAgentState
from app.agents.tools import query_product_clause
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService
from evals.agent import extract_trace
from evals.judge import review_input
from tests.test_memory import RecordingModel

NAME = "测试甲号"
FILE = "条款乙.pdf"
QUESTION = f"{NAME}的等待期是多久？"
DEFINITION = "除另有约定外，自合同生效日或最后复效日（以较迟者为准）起 23 日为等待期。"
EXCEPTION = "保险期间内，因意外导致约定事故的，无等待期。"
TEXT = DEFINITION + "等待期内另有其他处理规则。" + EXCEPTION


def calls():
    return [
        {"name": "match_product_name", "id": "m", "args": {"product_name": NAME}},
        {"name": "query_product_clause", "id": "q", "args": {"product_id": 42, "query": "等待期", "k": 5}},
    ]


def source(**changes):
    return dict(product_id=42, product_name=NAME, clause_name=FILE, section_path=["1.2 等待期"],
                content=TEXT) | changes


def results(docs):
    return [
        ToolMessage(name="match_product_name", tool_call_id="m", artifact=42, content=json.dumps({
            "product_id": 42, "product_name": NAME, "clause_name": FILE, "status": "matched",
        })),
        ToolMessage(name="query_product_clause", tool_call_id="q", content=json.dumps(docs)),
    ]


class ClauseAnswers(unittest.IsolatedAsyncioTestCase):
    def test_complete_definitions_and_fallbacks(self):
        other = "自签收之日起，您有 7 日的犹豫期。"
        docs = {"ref-007": source(), "ref-002": source(section_path=["犹豫期"], content=other)}
        answer = duration_answer(f"{NAME}的等待期和犹豫期分别多长？", calls(), results(docs))
        self.assertEqual(answer, f"{DEFINITION}[ref-007]\n\n{EXCEPTION}[ref-007]\n\n{other}[ref-002]")
        for query in ("意外事故的等待期是多久？", "等待期多长，如何申请理赔？",
                      "等待期多久？请保存方案。", "等待期和宽限期分别多久？"):
            self.assertIsNone(duration_answer(query, calls(), results(docs)))
        for sources in [
            {"ref-001": source(product_id=41)}, {"ref-001": source(), "ref-002": source()},
            {"ref-001": source(content=DEFINITION + "另一种情况的等待期为 33 日。")},
            {"ref-001": source(content=DEFINITION + "特殊情况为 35 日。")},
            {"ref-001": source(content=DEFINITION + "特殊情况还需")},
            {"ref-001": source(section_path=["特定疾病的等待期"])},
            {"ref-001": source(section_path=[None])},
            {"ref-001": source(content="第 23 日。")}, {},
        ]:
            self.assertIsNone(duration_answer(QUESTION, calls(), results(sources)))

    async def test_tool_rejects_stale_or_unmatched_documents(self):
        match = results({})[0]
        runtime = MagicMock(state={"messages": [HumanMessage(QUESTION), match]}, tool_call_id="q")
        retriever = AsyncMock()
        retriever.retrieve.return_value = [SimpleNamespace(**s) for s in (
            source(product_id=41), source(clause_name="其他版本.pdf"), source(),
        )]
        with patch.dict(sys.modules, {"app.rag": SimpleNamespace(retriever=retriever)}):
            response = await query_product_clause.coroutine("等待期", 5, 42, runtime)
            self.assertEqual(json.loads(response), {"ref-001": source()})
            runtime.stream_writer.assert_called_once()
            for invalid in [HumanMessage("又问了一次"), match.model_copy(update={"artifact": 9}),
                            match.model_copy(update={"artifact": None}), match.model_copy(update={"status": "error"})]:
                runtime.state["messages"] = [match, invalid]
                failure = await query_product_clause.coroutine("等待期", 5, 42, runtime)
                self.assertEqual(failure.status, "error")
            retriever.retrieve.assert_awaited_once()

    async def test_real_graph_stream_and_history_use_same_answer(self):
        from langgraph.graph import END, START, StateGraph

        model = RecordingModel()
        with patch("app.agents.insurance_advisor.create_chat_model", return_value=model):
            builder = StateGraph(InsuranceAgentState, context_schema=InsuranceAgentContext)
            builder.add_node("advisor", init_insurance_agent())
            builder.add_edge(START, "advisor")
            builder.add_edge("advisor", END)
            graph = builder.compile(checkpointer=InMemorySaver())
        service = ChatService(MagicMock(), graph)
        product = SimpleNamespace(id=42, name=NAME, clause_name=FILE, category="medical")
        retriever = AsyncMock()
        retriever.retrieve.return_value = [SimpleNamespace(**source())]
        with patch("app.agents.tools.AsyncSessionFactory"), patch(
            "app.agents.tools.ProductService.match_product_name", return_value=[product]
        ), patch.dict(sys.modules, {"app.rag": SimpleNamespace(retriever=retriever)}):
            for question, direct in [(QUESTION, True), ("等待期内出险怎么处理？", False)]:
                model.answers = [AIMessage("", tool_calls=[call]) for call in calls()]
                if not direct:
                    model.answers.append(AIMessage("按具体条件核实。[ref-001]"))
                context = InsuranceAgentContext(user_id=1)
                request = ChatRequest(thread_id=uuid4(), message=question)
                events = [event async for event in service._stream_reply(context, request)]
                state = await graph.aget_state({"configurable": {"thread_id": str(request.thread_id)}})
                messages = state.values["messages"]
                expected = f"{DEFINITION}[ref-001]\n\n{EXCEPTION}[ref-001]" if direct else "按具体条件核实。[ref-001]"
                self.assertEqual(messages[-1].text, expected)
                self.assertEqual(state.values["additional_info"][messages[-1].id], {"ref-001": source()})
                self.assertEqual([m.data for m in events if m.event == "message"], [expected])
                self.assertEqual([m.data for m in events if m.event == "additional_info"], [{"ref-001": source()}])
                row = dict(extract_trace(messages, ()), case={"query": question, "product_id": 42})
                doc = review_input(row)["sources"]["ref-001"]
                self.assertEqual((doc["product_name"], doc["clause_name"]), (NAME, FILE))
                self.assertEqual(doc["matched_names"], [NAME])
                if direct:
                    self.assertEqual(len(model.calls), 2)
                else:
                    self.assertIn(CLAUSE_INSTRUCTION, model.calls[-1][0].text)

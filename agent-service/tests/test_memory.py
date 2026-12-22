"""离线测试。使用真实 LangGraph 和可记录模型输入的本地替身。"""
import unittest
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, ValidationError

from app.agents.intent_router import intent_router
from app.agents.memory_context import model_history, summarize_turns
from app.agents.orchestrator import init_insurance_orchestrator
from app.agents.schemas import InsuranceAgentContext, RouteResult
from app.agents.tools import query_user_plans
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.memory.extraction import Extraction, build_suggestions, suggest_profiles
from app.modules.memory.schemas import ConfirmProfile, SavedProfile, Suggestion


def profile(subject="本人", **fields):
    return SavedProfile(
        subject=subject, fields=fields, revision=uuid4(), updated_at=datetime.now(timezone.utc)
    )


class TestExtraction(unittest.IsolatedAsyncioTestCase):
    def test_only_confirmed_allowed_fields(self):
        data = dict(subject="本人", fields={"age": 30}, confirmed=True)
        self.assertEqual(ConfirmProfile(**data).fields.age, 30)
        for update in [
            {"confirmed": False}, {"confirmed": 1}, {"user_id": 1}, {"subject": "姓名"},
            {"fields": {"health": "敏感信息"}}, {"fields": {"age": 121}}, {"fields": {}},
        ]:
            with self.assertRaises(ValidationError):
                ConfirmProfile(**(data | update))
        with self.assertRaises(ValidationError):
            ChatRequest(thread_id=uuid4(), message="保存", decision={"action": "approve"})

    def test_ignore_invented_fields(self):
        msg = "我32岁，年预算1.5万，关注意外险。"
        extracted = Extraction(profiles=[{
            "subject": "本人",
            "evidence": msg,
            "fields": {"age": 2, "occupation": "教师", "has_social_security": True,
                       "annual_budget": 15000, "preferences": ["medical", "accident"]},
        }])
        self.assertEqual(build_suggestions(msg, extracted, ())[0].fields.values_for_storage(),
                         {"annual_budget": 15000, "preferences": ["accident"]})

    async def test_suggestion_is_partial_per_person(self):
        father = profile("父亲", age=59, annual_budget=5000, has_social_security=True)
        msg = "父亲60岁，没有社保。我30岁。"
        extracted = Extraction(profiles=[
            {"subject": "父亲", "fields": {"age": 60, "has_social_security": False},
             "evidence": "父亲60岁，没有社保"},
            {"subject": "本人", "fields": {"age": 30}, "evidence": "我30岁"},
            {"subject": "母亲", "fields": {"age": 55}, "evidence": "母亲55岁"},
        ])
        with patch("app.modules.memory.extraction._extractor") as model:
            model.return_value.ainvoke = AsyncMock(return_value=extracted)
            self.assertEqual(await suggest_profiles("不要记住，我30岁", ()), [])
            self.assertEqual(await suggest_profiles("查一下我的方案", ()), [])
            model.assert_not_called()
            drafts = await suggest_profiles(msg, (father,))
            self.assertEqual([d.subject for d in drafts], ["父亲", "本人"])
            self.assertEqual(drafts[0].revision, father.revision)
            self.assertEqual(drafts[0].fields.values_for_storage(),
                             {"age": 60, "annual_budget": 5000, "has_social_security": False})
            self.assertEqual(drafts[1].fields.values_for_storage(), {"age": 30})
            self.assertEqual(father.fields.age, 59)
            saved = tuple(profile(d.subject, **d.fields.values_for_storage()) for d in drafts)
            self.assertFalse(build_suggestions(msg, extracted, saved))
            model.return_value.ainvoke.side_effect = TimeoutError()
            self.assertFalse(await suggest_profiles(msg, saved))

    def test_summary_preserves_pairs_and_history(self):
        messages = []
        for i in range(15):
            messages.extend([
                HumanMessage(f"问题{i}", id=f"u{i}"),
                AIMessage("", id=f"a{i}", tool_calls=[{"name": "t", "args": {}, "id": str(i)}]),
                ToolMessage("工具原文", id=f"t{i}", tool_call_id=str(i)),
                AIMessage(f"回答{i}", id=f"r{i}"),
            ])
        first = summarize_turns(messages[:36], None)
        second = summarize_turns(messages, first)
        brief, view = model_history({"messages": messages, "dialog_summary": second})
        self.assertNotIn("工具原文", brief)
        self.assertIn("问题0", brief)
        self.assertIn("问题10", brief)
        self.assertEqual(view, messages[44:])
        self.assertIsInstance(view[0], HumanMessage)
        self.assertEqual(len(messages), 60)
        self.assertIsNone(summarize_turns(messages, second))
        self.assertEqual(model_history({"messages": view, "dialog_summary": first}), ("", view))

    async def test_plan_tool_gets_owner_only_from_runtime(self):
        self.assertEqual(set(query_user_plans.tool_call_schema.model_json_schema()["properties"]), {"offset"})
        runtime = MagicMock(context=InsuranceAgentContext(user_id=88))
        with patch("app.agents.tools.AsyncSessionFactory"), patch(
            "app.agents.tools.InsurancePlanService.list_for_advisor", return_value={"plans": []}
        ) as query:
            result = await query_user_plans.coroutine(runtime, 5)
            query.assert_awaited_once_with(88, 5)
            self.assertEqual(result["plans"], [])


class RecordingModel(BaseChatModel):
    calls: list = Field(default_factory=list)
    answers: list = Field(default_factory=list)

    @property
    def _llm_type(self):
        return "local-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        answer = self.answers.pop(0) if self.answers else AIMessage("模拟顾问回复")
        return ChatResult(generations=[ChatGeneration(message=answer)])


class TestMemoryGraph(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = RecordingModel()
        with patch("app.agents.insurance_advisor.create_chat_model", return_value=self.model), \
             patch("app.agents.chitchat.create_chat_model", return_value=self.model):
            self.graph = init_insurance_orchestrator(InMemorySaver())
        self.enterContext(patch.object(intent_router, "route", return_value=RouteResult(
            intent="recommendation_plan", reason="测试"
        )))
        self.chat = ChatService(MagicMock(), self.graph)
        self.chat.repository.find_owned = AsyncMock(return_value=object())
        self.chat.profiles.list_owned = AsyncMock(return_value=[profile(annual_budget=7777)])
        self.chat.plans.count_owned = AsyncMock(return_value=2)

    async def send(self, request, user=1):
        return [event async for event in self.chat.stream_chat(user, request)]

    async def test_cross_thread_context_and_stream(self):
        draft = Suggestion(subject="本人", fields={"age": 31})
        thread = uuid4()
        with patch("app.modules.chat.service.suggest_profiles", return_value=[draft]):
            events = await self.send(ChatRequest(thread_id=thread, message="我31岁"))
        self.assertEqual([e.event for e in events], ["message", "memory_suggestion", "done"])
        self.assertEqual(events[0].data, "模拟顾问回复")
        self.assertEqual(events[1].data[0]["fields"]["age"], 31)
        await self.send(ChatRequest(thread_id=uuid4(), message="之前的资料？"))
        for request in self.model.calls:
            self.assertIsInstance(request[0], SystemMessage)
            self.assertIn("7777", request[0].text)
            self.assertIn("已保存方案数为 2", request[0].text)
        self.assertEqual(len(self.model.calls[1]), 2)
        snapshot = await self.graph.aget_state({"configurable": {"thread_id": str(thread)}})
        self.assertNotIn("7777", str(snapshot.values))
        self.chat.profiles.list_owned.return_value = []
        await self.send(ChatRequest(thread_id=uuid4(), message="查资料"), user=2)
        self.assertNotIn("7777", self.model.calls[-1][0].text)
        self.chat.repository.find_owned.return_value = None
        with self.assertRaises(ChatThreadNotFoundError):
            await self.send(ChatRequest(thread_id=thread, message="查资料"), user=2)

    async def test_parent_summary_visible_to_advisor(self):
        config = {"configurable": {"thread_id": "rolling"}}
        context = InsuranceAgentContext(user_id=8)
        for i in range(10):
            await self.graph.ainvoke(
                {"messages": [HumanMessage(f"第{i}轮")]}, config, context=context
            )
        snapshot = await self.graph.aget_state(config)
        self.assertEqual(len(snapshot.values["messages"]), 20)
        self.assertIn("第0轮", snapshot.values["dialog_summary"]["text"])
        self.assertIn("第0轮", self.model.calls[-1][0].text)
        self.assertEqual(self.model.calls[-1][1].text, "第5轮")
        self.assertEqual(len(self.model.calls[-1]), 10)

    async def test_plan_approval_stays_separate(self):
        self.model.answers.append(AIMessage("", tool_calls=[{
            "name": "save_insurance_plan", "id": "approval",
            "args": {"plan": {"plan_name": "测试方案", "items": [
                {"product_id": 1, "product_name": "测试产品", "category": "medical"}
            ]}},
        }]))
        thread = uuid4()
        with patch("app.agents.tools.InsurancePlanService.create_plan") as create:
            events = await self.send(ChatRequest(thread_id=thread, message="保存方案"))
            self.assertIn("interrupt", [event.event for event in events])
            create.assert_not_awaited()
            with patch("app.modules.chat.service.suggest_profiles") as suggest:
                events = await self.send(ChatRequest(thread_id=thread, decision={"action": "reject"}))
                suggest.assert_not_called()
            self.assertEqual(events[-1].event, "done")
            create.assert_not_awaited()

    async def test_saved_plan_query_reaches_advisor_only(self):
        self.model.answers.append(AIMessage("", tool_calls=[{
            "name": "query_user_plans", "id": "plan-query", "args": {},
        }]))
        with patch("app.agents.tools.AsyncSessionFactory"), patch(
            "app.agents.tools.InsurancePlanService.list_for_advisor",
            return_value={"plans": [{"plan_name": "已存方案甲"}], "next_offset": None}
        ) as query:
            events = await self.send(ChatRequest(thread_id=uuid4(), message="我保存了哪些方案？"), 5)
            query.assert_awaited_once_with(5, 0)
        self.assertIn("已存方案甲", self.model.calls[-1][-1].text)
        self.assertEqual([event.event for event in events], ["message", "done"])
        self.assertEqual(events[0].data, "模拟顾问回复")

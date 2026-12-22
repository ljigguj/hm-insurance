"""本地验证评审、复评和题集，不访问模型服务或业务数据库。"""

import json
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, ToolMessage

from evals import __main__ as cli
from evals.agent import extract_trace
from evals.judge import (
    FixedReview, InvalidReview, Review, checked_review, prepare_facts, review_input, select_rows,
)
from evals.metrics import agent_outcome, quality_scores


def sample():
    return {
        "case": {"id": "q08", "query": "在哪一条？", "product_id": 6, "evidence": ["受益人"]},
        "answer": "第五条 [ref-001]。文中还规定固定金额 [ref-001]。",
        "sources": {
            "ref-001": {"product_id": 6, "clause_name": "产品条款",
                        "section_path": ["第一部分 总则", "第五条 受益人"], "content": "受益人为本人。"},
            "ref-002": {"product_id": 3, "content": "另一产品"},
            "ref-003": {"product_id": 6, "content": "歧义来源"},
        },
        "ambiguous_refs": ["ref-003"], "interrupted": False, "tools_succeeded": True,
        "calls": [{"name": "query_product_clause", "product_id": 6, "valid_query": True}],
        "review": {"method": "model:old", "claims": [], "citations": [True, True]},
    }


def verdict():
    return Review.model_validate({
        "claims": [
            {"text": "第五条", "supported": True, "reason": "章节标题明确标注",
             "evidence": [{"source_id": "ref-001", "quote": "第五条受益人"}]},
            {"text": "固定金额", "supported": False, "reason": "原文没有金额", "evidence": []},
        ],
        "citations": [
            {"position": 1, "source_id": "ref-001", "supported": True,
             "reason": "章节吻合", "quote": "第五条 受益人"},
            {"position": 2, "source_id": "ref-001", "supported": False,
             "reason": "仅说明身份", "quote": "受益人为本人"},
        ],
    })


class EvalTests(unittest.TestCase):
    def test_catalog_and_legacy_names_have_distinct_provenance(self):
        row = sample()
        lookup = {"name": "match_product_name", "product_id": 6, "product_name": "销售简称"}
        row["calls"] = [lookup, lookup] + [
            dict(lookup, product_name="不应出现", **update)
            for update in ({"product_id": 8}, {"invalid": True}, {"rejected": True},
                           {"match_status": "ambiguous"}, {"match_status": "not_found"})
        ]
        source = review_input(row)["sources"]["ref-001"]
        self.assertEqual(source["matched_names"], ["销售简称"])
        self.assertEqual(source["product_id"], 6)
        self.assertEqual(source["product_name"], "")
        row["sources"]["ref-001"]["product_name"] = "产品正式销售名"
        source = review_input(row)["sources"]["ref-001"]
        self.assertEqual(source["product_name"], "产品正式销售名")
        self.assertEqual(source["clause_name"], "产品条款")
        result = verdict()
        result.claims[0].evidence[0].quote = "产品正式销售名"
        with self.assertRaises(InvalidReview):
            checked_review(result, review_input(row), "fake")

    def test_frozen_claims_preserve_order_and_do_not_leak_verdict(self):
        row = sample()
        row["review"]["claims"] = [{"text": "原事实甲", "supported": False, "reason": "旧理由"},
                                    {"text": "原事实乙", "supported": True}]
        prepare_facts(row)
        texts = row["fact_set"]["texts"]
        self.assertEqual(texts, ["原事实甲", "原事实乙"])
        data = dict(review_input(row), fact_texts=texts)
        self.assertNotIn("旧理由", str(data))
        payload = verdict().model_dump()
        for i, c in enumerate(payload["claims"], 1):
            c.pop("text")
            c["position"] = i
        response = FixedReview.model_validate(payload)
        result = checked_review(response, data, "fake")
        self.assertEqual([c["text"] for c in result["claims"]], texts)
        self.assertTrue(result["claims"][0]["supported"])
        self.assertEqual(result["fact_mode"], "fixed")
        response.claims.reverse()
        with self.assertRaises(InvalidReview):
            checked_review(response, data, "fake")
        response.claims.pop()
        with self.assertRaises(InvalidReview):
            checked_review(response, data, "fake")
        row["review"] = None
        prepare_facts(row)
        self.assertEqual(row["fact_set"]["texts"], texts)
        prepare_facts(row, resplit=True)
        self.assertNotIn("fact_set", row)
        row.update(review=result, answer="已经修改的新回答")
        prepare_facts(row)
        self.assertNotIn("fact_set", row)

    def test_only_target_sources_and_ordered_citations(self):
        row = sample()
        self.assertEqual(quality_scores([row])["citation_accuracy"], 1)
        data = review_input(row)
        self.assertEqual(list(data["sources"]), ["ref-001"])
        self.assertNotIn("review", data)
        self.assertEqual(data["sources"]["ref-001"]["clause_name"], "产品条款")
        row["review"] = checked_review(verdict(), data, "fake")
        scores = quality_scores([row])
        self.assertEqual(scores["citation_accuracy"], 0.5)
        self.assertEqual(scores["faithfulness"], 0.5)

    def test_invalid_quote_or_order(self):
        data = review_input(sample())
        for change in ("invented", "position", "other_product", "empty"):
            with self.subTest(change):
                result = verdict()
                if change == "invented":
                    result.citations[0].quote = "凭空编造"
                elif change == "position":
                    result.citations.reverse()
                elif change == "other_product":
                    result.claims[0].evidence[0].source_id = "ref-002"
                else:
                    result.claims[0].evidence = []
                with self.assertRaises(InvalidReview):
                    checked_review(result, data, "fake")

    def test_skip_manual_empty_and_completed(self):
        done = sample()
        manual = deepcopy(done)
        manual["review"]["method"] = "human"
        pending = dict(done, review=None)
        run = {"kind": "agent", "rows": [done, manual, pending, dict(done, answer="")]}
        self.assertEqual(select_rows(run), [done, pending])
        self.assertEqual(select_rows(run, only_missing=True), [pending])
        with self.assertRaises(ValueError):
            select_rows(run, ["unknown"])

    def test_cli_rejudge_keeps_source_and_clears_stale_verdict(self):
        with TemporaryDirectory() as tmp, patch.object(cli, "ROOT", Path(tmp)), \
                patch("app.core.llm.create_chat_model") as factory, redirect_stdout(StringIO()):
            row = sample()
            prior_failed = dict(row, case=dict(row["case"], id="q09"), review=None, judge_error="TimeoutError")
            original = {"kind": "agent", "rows": [row, prior_failed], "model": "business",
                        "dataset_sha256": "hash", "created_at": "2026-01-01"}
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            args = ["evals", "rejudge", str(path), "--case-id", "q08", "--judge-model", "fake"]
            with patch.object(sys, "argv", [*args, "--dry-run"]):
                cli.main()
            factory.assert_not_called()
            invoke = AsyncMock(side_effect=[verdict(), TimeoutError()])
            factory.return_value.with_structured_output.return_value.ainvoke = invoke
            with patch.object(sys, "argv", args):
                cli.main()
                first = next((Path(tmp) / "reports").iterdir())
                self.assertIn("章节吻合", (first / "reviews.md").read_text("utf-8"))
                scores = json.loads((first / "summary.json").read_text("utf-8"))
                self.assertEqual(scores["rejudged_quality"]["citation_accuracy"], 0.5)
                self.assertEqual(scores["rejudged_quality"]["judge_errors"], 0)
                self.assertEqual(scores["quality"]["judge_errors"], 1)
                saved = json.loads((first / "run.json").read_text("utf-8"))
                self.assertEqual(saved["rows"][1]["judge_error"], "TimeoutError")
                self.assertEqual(invoke.await_count, 1)
                with self.assertRaises(SystemExit):
                    cli.main()
            second = next(p for p in (Path(tmp) / "reports").iterdir() if p != first)
            failed = json.loads((second / "run.json").read_text("utf-8"))["rows"][0]
            self.assertIsNone(failed["review"])
            self.assertEqual(failed["judge_error"], "TimeoutError")
            self.assertEqual(json.loads(path.read_text("utf-8")), original)

    def test_suites_and_clarification(self):
        for command, count in [("agent --baseline", 28), ("retrieval --baseline", 20),
                               ("retrieval", 100), ("agent", 120)]:
            with patch.object(sys, "argv", ["evals", *command.split()]):
                cases = cli.read_cases(cli.parse_args())
                self.assertEqual(len(cases), count)
                self.assertEqual(len({c["query"] for c in cases}), count)
        row = extract_trace([
            AIMessage("", tool_calls=[{"id": "lookup", "name": "match_product_name",
                                      "args": {"product_name": "星相守2号"}}]),
            ToolMessage(name="match_product_name", tool_call_id="lookup", content='{"status":"ambiguous"}'),
            AIMessage("请确认是个人版还是转保版？"),
        ], ())
        row["case"] = next(c for c in cases if c["id"] == "a09")
        self.assertEqual(agent_outcome(row), (True, True))
        row["calls"].append({"name": "query_product_clause"})
        self.assertEqual(agent_outcome(row), (False, False))

    def test_recommendations_require_both_categories(self):
        case = {"categories": ["medical", "accident"]}
        row = extract_trace([
            AIMessage("", tool_calls=[{"id": "candidates", "name": "query_candidate_products", "args": case}]),
            ToolMessage(name="query_candidate_products", tool_call_id="candidates", content=json.dumps([
                {"id": 1, "name": "甲产品", "category": "medical"},
                {"id": 2, "name": "乙产品", "category": "accident"},
            ])),
            AIMessage("建议甲产品。"),
        ], ())
        row["case"] = case
        self.assertEqual(agent_outcome(row), (True, False))
        row["answer"] = "建议甲产品和乙产品。"
        self.assertEqual(agent_outcome(row), (True, True))

    def test_decimal_and_percentage_answers(self):
        with patch.object(sys, "argv", ["evals", "agent", "--case-id", "q80", "q92"]):
            cases = cli.read_cases(cli.parse_args())
        for case, answers in zip(cases, [
            {"1.4": True, "１４０％": True, "14": False, "1.4%": False, "1.42": False},
            {"一天、35%": True, "一天、35元": False, "一天、3.35%": False},
        ], strict=True):
            row = sample()
            row["case"] = case
            row["calls"][0]["product_id"] = case["product_id"]
            row["sources"]["ref-001"].update(product_id=case["product_id"], content="".join(case["evidence"]))
            for text, expected in answers.items():
                with self.subTest(text=text):
                    row["answer"] = f"{text} [ref-001]"
                    self.assertEqual(agent_outcome(row), (True, expected))

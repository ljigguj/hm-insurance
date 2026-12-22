import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from post_training.prepare import EXAMPLES, export_pairs, held_out_questions


class TrainingDataTests(unittest.TestCase):
    def test_sft_and_preferences_use_the_same_prompt(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            n = export_pairs(EXAMPLES, out)
            self.assertEqual(n, 8)
            sft, dpo, bailian = [
                [json.loads(line) for line in (out / name).read_text("utf-8").splitlines()]
                for name in ("sft.jsonl", "dpo.jsonl", "dpo_bailian.jsonl")
            ]
            for sample, pair, cloud in zip(sft, dpo, bailian, strict=True):
                self.assertEqual(sample["messages"], pair["prompt"] + pair["chosen"])
                self.assertEqual(cloud, {"messages": pair["prompt"], "chosen": pair["chosen"][0],
                                         "rejected": pair["rejected"][0]})
                self.assertNotEqual(pair["chosen"], pair["rejected"])
                self.assertEqual(set(json.loads(pair["prompt"][1]["content"])), {"query", "sources"})
            with self.assertRaises(FileExistsError):
                export_pairs(EXAMPLES, out)

    def test_no_export_on_leak_or_invalid_citation(self):
        example = json.loads(EXAMPLES.read_text("utf-8").splitlines()[0])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            out = Path(tmp) / "result"
            for change in [
                {"query": next(iter(held_out_questions())) + "？"},
                {"chosen": "缺少来源"}, {"chosen": "无效来源[ref-999]"},
                {"rejected": example["chosen"]},
            ]:
                path.write_text(json.dumps(example | change), encoding="utf-8")
                with self.assertRaises(ValueError):
                    export_pairs(path, out)
                self.assertFalse(out.exists())

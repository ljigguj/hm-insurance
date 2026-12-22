"""离线生成条款回答的对话式 SFT 和 DPO 数据。无需数据库、API Key 或训练框架。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from evals.metrics import citation_ids, normalized

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = Path(__file__).with_name("examples.jsonl")
SYSTEM = (
    "只根据本轮检索资料回答用户所问。保留适用条件、例外、范围和起算点。"
    "事实后紧跟对应的 [ref-编号]。证据不足时说明缺少什么，禁止推测或补充无关建议。"
)


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1)
    sources: dict[str, str] = Field(min_length=1)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    abstain: StrictBool = False


def held_out_questions():
    return {
        normalized(json.loads(line)["query"])
        for path in (ROOT / "evals" / "data").glob("*.jsonl")
        for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    }


def read_pairs(path: Path):
    held_out = held_out_questions()
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        location = f"{path.name} 第 {number} 行"
        try:
            pair = Pair.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{location} 字段不符合数据格式") from exc
        key = normalized(pair.query)
        if key in held_out:
            raise ValueError(f"{location} 与现有评测题重复")
        if not key or key in seen or pair.chosen == pair.rejected:
            raise ValueError(f"{location} 问题为空、重复或偏好对相同")
        seen.add(key)
        if any(not re.fullmatch(r"ref-\d+", k) or not v.strip() for k, v in pair.sources.items()):
            raise ValueError(f"{location} 来源名称或正文无效")
        refs = citation_ids(pair.chosen)
        if (not refs and not pair.abstain) or set(refs).difference(pair.sources):
            raise ValueError(f"{location} 优选回答缺少引用或引用了不存在的来源")
        yield pair


def export_pairs(path: Path, output: Path):
    sft, dpo, bailian = [], [], []
    for pair in read_pairs(path):
        sources = {key: {"content": value} for key, value in pair.sources.items()}
        payload = json.dumps({"query": pair.query, "sources": sources}, ensure_ascii=False)
        prompt = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": payload}]
        chosen = {"role": "assistant", "content": pair.chosen}
        rejected = {"role": "assistant", "content": pair.rejected}
        sft.append({"messages": [*prompt, chosen]})
        dpo.append({"prompt": prompt, "chosen": [chosen], "rejected": [rejected]})
        bailian.append({"messages": prompt, "chosen": chosen, "rejected": rejected})
    if not sft:
        raise ValueError("没有可导出的偏好对")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("sft", sft), ("dpo", dpo), ("dpo_bailian", bailian)):
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(sft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXAMPLES, help="默认使用虚构示例，正式数据请另行人工复核")
    parser.add_argument("--output", type=Path, help="新的输出目录，默认写入 data/post_training 下的时间目录")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "data" / "post_training" / stamp
    try:
        count = export_pairs(args.input, output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"已导出 {count} 条 SFT 样本和 {count} 对 DPO 样本到 {output}")
    if args.input.resolve() == EXAMPLES.resolve():
        print("本次仅使用虚构示例验证格式，未进行训练。")


if __name__ == "__main__":
    main()

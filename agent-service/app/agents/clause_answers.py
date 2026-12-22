"""对明确询问期限长度的问题直接摘录条款。无法唯一定位或有其他诉求时交回顾问。"""
import json
import re
from unicodedata import normalize

from langchain_core.messages import ToolCall, ToolMessage


_TERM = r"(?:等待期|犹豫期|宽限期)"
_LENGTH = r"(?:多久|多长(?:时间)?|(?:几|多少)(?:天|日))"
_QUESTION = re.compile(
    r"(?:请问|请告诉我|我想知道)?(?:这款(?:产品)?|该产品)?的?"
    rf"(?:{_TERM}(?:[和与及、]{_TERM})*(?:分别|各)?(?:为|是|有)?{_LENGTH}|有?{_LENGTH}的{_TERM})"
    r"(?:呢|啊)?[?。]?"
)
_DAYS = re.compile(r"[0-9一二三四五六七八九十百]+\s*[日天]")
_HEADING = re.compile(r"(?:第[0-9一二三四五六七八九十百]+条|[\d.]+)?(" + _TERM + r")")


def _compact(text: str) -> str:
    return "".join(normalize("NFKC", text).casefold().split())


def _definition(term: str, doc: dict) -> list[str] | None:
    """只取对应章节开头的完整定义，不拼接不同段落中的数字或起算条件。"""
    heading = _HEADING.fullmatch(_compact(doc["section_path"][-1]))
    if not heading or heading[1] != term:
        return None
    content = doc["content"].strip()
    if not content.endswith("。"):
        return None
    sentences = re.findall(r"[^。]+。", content)
    if not sentences:
        return None
    first = sentences[0].strip()
    if term not in first or "起" not in first or not _DAYS.search(first):
        return None
    selected = [first]
    for sentence in sentences[1:]:
        # 同一章节还规定了其他时长或起算办法时，不能仅凭首句确定答案。
        if _DAYS.search(sentence) or (term in sentence and re.search(r"另行约定|重新计算|另行计算", sentence)):
            return None
        if term in sentence and re.search(r"无等待期|不受等待期|不适用|不设|免除等待期", sentence):
            selected.append(sentence.strip())
        elif term in sentence and re.search(r"除外|例外|另有约定", sentence):
            return None
    if any(len(s) > 160 or re.search(r"[<>|\[\]；;]", s) for s in selected):
        return None
    return selected


def duration_answer(question: str, calls: list[ToolCall], results: list[ToolMessage]) -> str | None:
    """仅处理单产品且只问期限的完整轮次。所有来源均来自本轮工具，不读取测评标注。"""
    names = ["match_product_name", "query_product_clause"]
    if [c["name"] for c in calls] != names or [m.name for m in results] != names:
        return None
    if any(m.status != "success" or m.tool_call_id != c["id"] for c, m in zip(calls, results)):
        return None
    pid = results[0].artifact
    if type(pid) is not int or calls[1]["args"].get("product_id") != pid:
        return None
    try:
        sources = json.loads(results[1].text)
    except ValueError:
        return None
    if not isinstance(sources, dict) or not sources:
        return None
    for key, doc in sources.items():
        if (
            not re.fullmatch(r"ref-\d+", key) or not isinstance(doc, dict)
            or type(doc.get("product_id")) is not int or doc["product_id"] != pid
            or not isinstance(doc.get("content"), str)
            or not isinstance(doc.get("section_path"), list)
            or not all(isinstance(title, str) for title in doc["section_path"])
        ):
            return None
    query = _compact(question)
    name = calls[0]["args"].get("product_name")
    if isinstance(name, str) and name.strip():
        query = query.replace(_compact(name), "", 1)
    if not _QUESTION.fullmatch(query):
        return None

    lines = []
    for term in dict.fromkeys(re.findall(_TERM, query)):
        sections = [(key, doc) for key, doc in sources.items()
                    if doc.get("section_path") and term in doc["section_path"][-1]]
        if len(sections) != 1:
            return None
        key, doc = sections[0]
        sentences = _definition(term, doc)
        if not sentences:
            return None
        lines.extend(f"{s}[{key}]" for s in sentences)
    return "\n\n".join(lines)

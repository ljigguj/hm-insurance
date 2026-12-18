"""仅用在售目录中的名称和条款文件名识别产品。"""

import re
import unicodedata
from collections.abc import Sequence

from app.modules.product.models import Product


_CATEGORY = re.compile(r"重疾险|长期医疗险|百万医疗险|医疗险|意外险|终身寿险|寿险|学平险")
_VERSION = re.compile(r"\d+(?:号|版|年)?|个人版|转保版|玫瑰版|优享版|悦享版|pro")
_GENERIC = {"保险", "条款", "保险条款", "重疾", "医疗", "百万医疗", "长期医疗", "意外", "综合意外"}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold() #normalize() 用于字符标准化，NFKC 是其中一种标准化方式，可以将全角字符转换为对应的半角字符等。用于统一字符大小写，作用类似于 lower()，但对 Unicode 字符的大小写处理更加全面。
    compact = "".join(char for char in text if char.isalnum()) #char.isalnum() 判断字符是否属于字母或数字，中文汉字也会返回 True。 利用这个方法，可以过滤掉空格、括号、标点符号等字符。
    return compact.replace("重大疾病保险", "重疾险").replace("综合意外险", "意外险")


def find_product_matches(product_name: str, products: Sequence[Product]) -> list[Product]:
    """按优先级返回同一档的所有匹配项，不在多个版本间猜选。"""
    name = _normalize(product_name)
    # 仅给出险种、编号或版本时，没有足够信息确定产品。
    identity = _VERSION.sub("", _CATEGORY.sub("", name))
    if len(identity) < 2 or identity in _GENERIC:
        return []

    titles = [(p, _normalize(p.name)) for p in products]
    exact = [p for p, title in titles if title == name]
    if exact:
        return exact

    # 保留数字边界，防止将“达尔文1”当成“达尔文12号”。
    prefix = r"(?<!\d)" if name[0].isdigit() else "" #(?<!\d)	当前位置的前一个字符不能是数字
    suffix = r"(?!\d)" if name[-1].isdigit() else "" #(?!\d)	当前位置的后续字符不能以数字开头
    pattern = re.compile(prefix + re.escape(name) + suffix)
    partial = [p for p, title in titles if pattern.search(title)]
    # 在售目录里某公司即使只有一款产品，单独的公司名也不能确认产品。
    if len(partial) == 1 and name in _normalize(partial[0].insurer):
        return []
    if partial:
        return partial

    # 允许省略险种，例如“星相守2号个人版”仍然保留版本信息。
    short = [p for p, title in titles if pattern.search(_CATEGORY.sub("", title))]
    if short:
        return short

    # 多个版本可能共用同一份 PDF，必须保留全部候选。
    return [p for p in products if pattern.search(_normalize(p.clause_name))]

"""文献证据工具：为成分 / 靶点 / 疾病 / 药材构造检索同义词，并统计标题摘要共现。

共现计数采用 Europe PMC 的 ``TITLE_ABS`` 字段检索（覆盖 PubMed 全部摘要），
只统计标题/摘要而非全文，以减少网络药理学论文中长表格带来的虚假共现。
"""
from __future__ import annotations

import json
import re

from .apis import cooccurrence

_STEREO = re.compile(r"^(\([^)]{1,12}\)-|[LD]-|\d+[RS]?-?\(?[EZ]?\)?-)")


def ingredient_terms(ing: dict) -> list[str]:
    en = str(ing.get("en") or "").replace("_qt", "").strip()
    terms = [en]
    stripped = _STEREO.sub("", en)
    if stripped and stripped != en and len(stripped) > 4:
        terms.append(stripped)
    if "beta-" in en.lower():
        terms.append(re.sub("(?i)beta-", "β-", en))
    if "alpha-" in en.lower():
        terms.append(re.sub("(?i)alpha-", "α-", en))
    return [t for t in terms if t]


def ingredient_searchable(ing: dict) -> bool:
    """IUPAC 长系统名、编号式名称在摘要中几乎不会出现，跳过以节省请求。"""
    n = str(ing.get("en") or "").replace("_qt", "")
    if not n or ing.get("nonspecific"):
        return False
    return len(n) <= 40 and len(re.findall(r"\d", n)) <= 4 and n.count("(") + n.count("[") <= 1


def target_terms(t: dict) -> list[str]:
    terms = []
    if t.get("symbol"):
        terms.append(t["symbol"])
    try:
        shorts = json.loads(t.get("protein_short") or "[]")
    except (TypeError, ValueError):
        shorts = []
    terms += [s for s in shorts if s and len(s) >= 3][:2]
    if not terms:
        terms.append(t.get("name"))
    return terms


_QUALIFIER = re.compile(r",?\s*\b(unspecific|unspecified|nonspecific|not specified|NOS|general)\b\.?", re.I)


def disease_terms(d: dict) -> list[str]:
    en = _QUALIFIER.sub("", str(d.get("en") or "")).strip(" ,")
    terms = []
    m = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", en)
    if m:
        main, abbr = m.group(1).strip(), m.group(2).strip()
        terms.append(main)
        # 仅保留真正的缩写：≥3 个字母、首字母与全称一致、不是常见英文单词（如 ALL）
        if 3 <= len(abbr) <= 8 and abbr[0].upper() == main[:1].upper() and abbr.upper() not in {"ALL", "AND", "THE", "FOR"}:
            terms.append(abbr)
    else:
        terms.append(en)
    if "," in terms[0]:  # “Leukemia, acute myelogenous” → “acute myelogenous leukemia”
        a, b = terms[0].split(",", 1)
        terms.append(f"{b.strip()} {a.strip()}")
    return [t for t in terms if t]


def herb_terms(h: dict) -> list[str]:
    terms = []
    en = str(h.get("en") or "")
    if en:
        terms.append(re.sub(r"\s+[A-Z]\.\s*[A-Z]?\.?.*$", "", en).strip())  # 去掉命名人
    if h.get("pinyin"):
        terms.append(h["pinyin"])
    return terms


def pair_support(terms_a: list[str], terms_b: list[str]) -> dict:
    """返回 {hits, papers, query}；hits 为标题/摘要共现文献数。"""
    return cooccurrence(terms_a, terms_b, page_size=2)


def entity_record_terms(kg, etype: str, eid) -> list[str]:
    """按图谱实体 ID 构造检索同义词（智能体内部使用，避免按名称二次链接的歧义）。"""
    if etype == "ingredient":
        return ingredient_terms(kg.ingredients[eid])
    if etype == "target":
        return target_terms(kg.targets[int(eid)])
    if etype == "disease":
        return disease_terms(kg.diseases[int(eid)])
    return herb_terms(kg.herbs[eid])

"""实体链接：把自然语言中的药名 / 成分名 / 靶点名 / 疾病名映射到图谱节点。

匹配顺序（命中即停）：
1. 规范化后精确匹配（中文名、拼音、拉丁名/英文名、基因符号及别名）；
2. 别名表（data/resources/herb_aliases.json），如 藿香→广藿香、紫苏叶→紫苏；
3. 去除炮制前缀（炒/炙/制/姜/蜜…）与剂型后缀（油/浸膏/提取物…）后精确匹配；
4. 子串包含匹配（按长度比打分）；
5. 英文名的 difflib 模糊匹配。
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from collections import defaultdict

from ..config import RESOURCES_DIR
from .graph import TCMKG, KGView

_PREFIX = re.compile(r"^(炒|炙|制|蜜|酒|醋|盐|姜|生|煅|焦|法|清|熟|净|鲜|麸炒|土炒)")
_SUFFIX = re.compile(r"(油|浸膏|流浸膏|提取物|总提取物|粉|饮片|颗粒|总皂苷|总黄酮|姜制|蜜炙|麸炒|醋炙|酒炙|盐炙|醋制|酒制|制|炒|炙|煅|炭|生)$")  # 含“半夏（制）”“白术（炒）”这类后缀写法
_PUNCT = re.compile(r"[\s\-_·•,，、()（）\[\]【】'\"“”‘’]+")
TYPE_PRIORITY = {"formula": 0, "herb": 1, "ingredient": 2, "target": 3, "disease": 4}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    return _PUNCT.sub("", s)


class _Index:
    """名称索引，在 TCMKG 上构建一次后复用。"""

    def __init__(self, kg: TCMKG):
        self.exact: dict[str, list[tuple[str, object]]] = defaultdict(list)
        self.by_type: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

        def add(etype, eid, *names):
            for n in names:
                if isinstance(n, str) and n.strip():
                    k = norm(n)
                    if k and (etype, eid) not in self.exact[k]:
                        self.exact[k].append((etype, eid))
                        self.by_type[etype][k].append(eid)

        for fid, f in kg.formulas.items():
            add("formula", fid, f["cn"], f["pinyin"], f["en"])
        for hid, h in kg.herbs.items():
            latin = re.sub(r"\s+(\(?[A-Z][a-z]*\.\)?\s*)+.*$", "", str(h["en"]))  # 去掉命名人，如 C. A. Mey.
            add("herb", hid, h["cn"], h["pinyin"], h["en"], latin)
        for mid, r in kg.ingredients.items():
            add("ingredient", mid, r["en"], r["cn"], r.get("cn_raw"))
        for tid, r in kg.targets.items():
            if not r.get("is_human"):
                continue
            syn = []
            try:
                syn = json.loads(r.get("gene_synonyms") or "[]")
            except (TypeError, ValueError):
                pass
            add("target", tid, r.get("symbol"), r["name"], r["cn"], *syn)
        for did, r in kg.diseases.items():
            add("disease", did, r["en"], r["cn"], r.get("cn_raw"))
        aliases = json.loads((RESOURCES_DIR / "herb_aliases.json").read_text(encoding="utf-8"))
        cn2hid = {h["cn"]: hid for hid, h in kg.herbs.items()}
        self.alias = {norm(a): cn2hid[t] for a, t in aliases.items() if not a.startswith("_") and t in cn2hid}
        self.names = {t: list(d.keys()) for t, d in self.by_type.items()}


class EntityLinker:
    def __init__(self, view: KGView):
        self.view = view
        kg = view.kg
        if not hasattr(kg, "_link_index"):
            kg._link_index = _Index(kg)
        self.idx: _Index = kg._link_index

    def _visible(self, etype: str, eid) -> bool:
        if etype == "herb":
            return eid not in self.view.masked
        if etype == "ingredient":
            return self.view.ingredient_visible(eid)
        return True

    def _entry(self, etype: str, eid, score: float, how: str) -> dict:
        return {"type": etype, "id": eid, "name": self.view.kg.name(etype, eid), "score": round(score, 3), "match": how}

    def search(self, query: str, types: tuple | list | None = None, k: int = 5) -> list[dict]:
        types = tuple(types or TYPE_PRIORITY)
        q = norm(query)
        if not q:
            return []
        out: dict[tuple, dict] = {}

        def put(etype, eid, score, how):
            if etype in types and self._visible(etype, eid):
                key = (etype, eid)
                if key not in out or out[key]["score"] < score:
                    out[key] = self._entry(etype, eid, score, how)

        for etype, eid in self.idx.exact.get(q, []):
            put(etype, eid, 1.0, "exact")
        if "herb" in types:
            if q in self.idx.alias:
                put("herb", self.idx.alias[q], 0.92, "alias")
            stripped = _SUFFIX.sub("", _PREFIX.sub("", q))
            if stripped != q:
                for etype, eid in self.idx.exact.get(stripped, []):
                    put(etype, eid, 0.88, "processing-stripped")
                if stripped in self.idx.alias:
                    put("herb", self.idx.alias[stripped], 0.85, "alias")
        if len(out) < k:
            is_ascii = q.isascii()
            for etype in types:
                names = self.idx.names.get(etype, [])
                if not is_ascii:  # 中文：子串包含
                    for n in names:
                        if len(n) >= 2 and (q in n or n in q) and n != q:
                            score = 0.55 + 0.35 * min(len(n), len(q)) / max(len(n), len(q))
                            for eid in self.idx.by_type[etype][n]:
                                put(etype, eid, score, "substring")
                elif len(q) >= 4:
                    for n in difflib.get_close_matches(q, names, n=3, cutoff=0.86):
                        r = difflib.SequenceMatcher(None, q, n).ratio()
                        for eid in self.idx.by_type[etype][n]:
                            put(etype, eid, 0.9 * r, "fuzzy")
        ranked = sorted(out.values(), key=lambda e: (-e["score"], TYPE_PRIORITY[e["type"]]))
        return ranked[:k]

    def link(self, query: str, types: tuple | list | None = None, min_score: float = 0.75) -> dict | None:
        res = self.search(query, types, k=1)
        return res[0] if res and res[0]["score"] >= min_score else None

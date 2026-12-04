"""文献检索工具（Literature 类）。"""
from __future__ import annotations

from .apis import pubmed_search as _pubmed_search
from .base import RunContext, register
from .literature import disease_terms, herb_terms, ingredient_terms, pair_support, target_terms


def entity_terms(ctx: RunContext, name: str) -> tuple[list[str], dict | None]:
    """把实体名映射为文献检索同义词（能链接到图谱时使用标准英文名/基因符号，否则用原文）。"""
    hit = ctx.linker.link(name, min_score=0.85)
    if not hit:
        return [name], None
    kg = ctx.kg
    if hit["type"] == "ingredient":
        return ingredient_terms(kg.ingredients[hit["id"]]), hit
    if hit["type"] == "target":
        return target_terms(kg.targets[hit["id"]]), hit
    if hit["type"] == "disease":
        return disease_terms(kg.diseases[hit["id"]]), hit
    if hit["type"] == "herb":
        return herb_terms(kg.herbs[hit["id"]]), hit
    return [kg.formulas[hit["id"]]["en"]], hit


@register("literature_cooccurrence", "literature", "文献共现检索",
          "在 Europe PMC（覆盖 PubMed 摘要）中统计两个实体在标题/摘要中共同出现的文献数，并返回代表性文献，"
          "用于评估“成分-靶点”“靶点-疾病”等关联的文献支持度。",
          {"type": "object", "properties": {"entity_a": {"type": "string"}, "entity_b": {"type": "string"}},
           "required": ["entity_a", "entity_b"]})
def literature_cooccurrence(ctx: RunContext, entity_a: str, entity_b: str) -> dict:
    ta, _ = entity_terms(ctx, entity_a)
    tb, _ = entity_terms(ctx, entity_b)
    res = pair_support(ta, tb)
    return {"entity_a": entity_a, "entity_b": entity_b, "hits": res["hits"], "papers": res["papers"],
            "summary": {"hits": res["hits"], "top": [p.get("title") for p in res["papers"][:1]]}}


@register("pubmed_search", "literature", "PubMed检索",
          "PubMed 文献检索（NCBI E-utilities），返回命中数与代表性文献标题、期刊、年份。",
          {"type": "object", "properties": {"query": {"type": "string", "description": "PubMed 检索式（英文）"},
                                            "retmax": {"type": "integer", "default": 5}}, "required": ["query"]})
def pubmed_search(ctx: RunContext, query: str, retmax: int = 5) -> dict:
    res = _pubmed_search(query, retmax=retmax)
    return {"query": query, **res, "summary": {"count": res["count"]}}

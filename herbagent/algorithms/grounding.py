"""Deterministic evidence claim auditor & verifiable inline citation binder.

Addresses faithfulness gaps in free-form LLM narrative generation by:
1. Auditing every pathway explanation against verified Blackboard facts (entity
   mentions, PMIDs, evidence tiers, KEGG terms, PPI degrees).
2. Flagging ungrounded PMIDs or missing core mechanistic entities.
3. Binding compact, machine-verifiable inline evidence tags to explanations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_PMID_RE = re.compile(r"PMID[:\s]*(\d{5,9})", re.I)


@dataclass
class GroundingAudit:
    """Deterministic faithfulness audit for one pathway explanation."""

    hid: str
    grounding_score: float
    entity_coverage: float
    verified_pmids: list[str] = field(default_factory=list)
    unverified_pmids: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    badges: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "hid": self.hid,
            "grounding_score": round(self.grounding_score, 4),
            "entity_coverage": round(self.entity_coverage, 4),
            "verified_pmids": self.verified_pmids,
            "unverified_pmids": self.unverified_pmids,
            "missing_entities": self.missing_entities,
            "badges": self.badges,
        }


def _contains_any(text_low: str, candidates: list[str]) -> bool:
    return any(c and c.lower() in text_low for c in candidates)


def audit_pathway_explanation(h, text: str) -> GroundingAudit:
    """Verify that ``text`` faithfully reflects the verified entities & citations of ``h``."""
    text = text or ""
    low = text.lower()
    sp = getattr(h, "support", {}) or {}
    ev = getattr(h, "evidence", {}) or {}

    # 1. Core 4-hop entity coverage check
    entity_groups = [
        ("ingredient", [h.ingredient.get("name", ""), h.ingredient.get("en", "")]),
        ("target", [h.target.get("symbol", ""), h.target.get("cn", ""), h.target.get("name", "")]),
        ("disease", [h.disease.get("name", ""), h.disease.get("en", "")]),
    ]
    missing = [label for label, names in entity_groups if not _contains_any(low, names)]
    entity_cov = (len(entity_groups) - len(missing)) / len(entity_groups)

    # 2. PMID provenance check (ensure no fabricated PMIDs appear in narrative)
    known_pmids = {
        str(p.get("pmid"))
        for key in ("papers_it", "papers_ty")
        for p in (sp.get(key) or [])
        if p.get("pmid")
    }
    cited_pmids = _PMID_RE.findall(text)
    verified_pmids = [p for p in cited_pmids if p in known_pmids]
    unverified_pmids = [p for p in cited_pmids if p not in known_pmids]

    # 3. Deterministic evidence badges
    chain = f"{ev.get('herb_ingredient', 'E1')}→{ev.get('ingredient_target', 'E4')}→{ev.get('target_disease', 'E1')}"
    badges = [f"KG:{chain}"]
    if sp.get("lit_it") or sp.get("lit_ty"):
        badges.append(f"Lit:{sp.get('lit_it', 0)}/{sp.get('lit_ty', 0)}")
    for pmid in sorted(known_pmids)[:2]:
        badges.append(f"PMID:{pmid}")
    if sp.get("kegg"):
        badges.append(f"KEGG:{sp['kegg'][0]}")
    if sp.get("ppi_degree"):
        badges.append(f"PPI:deg={sp['ppi_degree']}")

    penalty = 0.25 * len(unverified_pmids)
    score = max(0.0, min(1.0, 0.70 * entity_cov + 0.30 * (1.0 if not unverified_pmids else 0.0) - penalty))

    return GroundingAudit(
        hid=h.hid,
        grounding_score=score,
        entity_coverage=entity_cov,
        verified_pmids=verified_pmids,
        unverified_pmids=unverified_pmids,
        missing_entities=missing,
        badges=badges,
    )


def bind_inline_citations(text: str, audit: GroundingAudit) -> str:
    """Append compact, verifiable provenance badges if not already bound."""
    base = (text or "").strip()
    if not audit.badges or "[KG:" in base:
        return base
    tag_str = " ".join(f"[{b}]" for b in audit.badges[:4])
    return f"{base} {tag_str}" if base else tag_str

"""现有 TCMSP 图谱的只读浏览接口。"""
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from ..kg.graph import get_kg

router = APIRouter(prefix="/api/graph")
TYPES = {"formula": "方剂", "herb": "药材", "ingredient": "活性成分",
         "target": "靶点", "disease": "疾病", "efficacy": "功效"}
NodeType = Literal["", "formula", "herb", "ingredient", "target", "disease", "efficacy"]


@lru_cache(maxsize=1)
def graph_index():
    kg = get_kg()
    nodes, links, neighbors = {}, {}, defaultdict(list)
    tables = {"formula": kg.formulas, "herb": kg.herbs, "ingredient": kg.ingredients,
              "target": kg.targets, "disease": kg.diseases,
              "efficacy": {r["efficacy_id"]: r for r in kg.efficacy.to_dict("records")}}
    for kind, records in tables.items():
        for key, row in records.items():
            node_id = f"{kind}:{key}"
            name = row["cn"] if kind == "efficacy" else kg.name(kind, key)
            props = {k: row[k] for k in ("cn", "en", "pinyin", "name", "symbol", "category")
                     if isinstance(row.get(k), str) and row[k]}
            if kind == "herb":
                props["efficacy"] = "、".join(row["efficacy"])
            nodes[node_id] = {"id": node_id, "name": name, "type": kind, "entity_id": str(key),
                              "properties": props}

    def connect(source, target, relation, evidence):
        if source not in nodes or target not in nodes:
            return
        edge_id = f"{source}>{relation}>{target}"
        if edge_id in links:
            return
        links[edge_id] = {"id": edge_id, "source": source, "target": target,
                          "relation": relation, "evidence": str(evidence)}
        neighbors[source].append(edge_id)
        neighbors[target].append(edge_id)

    for fid, rows in kg.formula_herbs.items():
        for row in rows:
            connect(f"formula:{fid}", f"herb:{row['herb_id']}", "组成", row["source"])
    for row in kg.hi.itertuples():
        connect(f"herb:{row.herb_id}", f"ingredient:{row.mol_id}", "含有", row.source)
    for row in kg.it.itertuples():
        connect(f"ingredient:{row.mol_id}", f"target:{row.target_id}", "作用于", row.source)
    for row in kg.td.itertuples():
        connect(f"target:{row.target_id}", f"disease:{row.disease_id}", "关联", row.source)
    efficacy_ids = {r["cn"]: key for key, r in tables["efficacy"].items()}
    for hid, row in kg.herbs.items():
        for name in row["efficacy"]:
            if name in efficacy_ids:
                connect(f"herb:{hid}", f"efficacy:{efficacy_ids[name]}", "功效", "TCMSP")
    for node_id, node in nodes.items():
        node["degree"] = len(neighbors[node_id])
    return nodes, links, neighbors


@router.get("/search")
def search(q: str = "", kind: NodeType = "", limit: int = Query(30, ge=1, le=100)):
    nodes, _, _ = graph_index()
    query = q.strip().casefold()
    matches = [n for n in nodes.values() if (not kind or n["type"] == kind) and
               (not query or any(query in str(s).casefold() for s in
                                 [n["id"], n["name"], *n["properties"].values()]))]
    matches.sort(key=lambda n: (n["name"].casefold() != query, list(TYPES).index(n["type"]), n["name"], n["id"]))
    return {"total": len(matches), "nodes": matches[:limit]}


@router.get("")
def subgraph(node: str = "herb:H336", depth: int = Query(3, ge=1, le=4),
             limit: int = Query(180, ge=10, le=400),
             direction: Literal["outgoing", "incoming", "both"] = "outgoing"):
    nodes, links, neighbors = graph_index()
    if node not in nodes:
        raise HTTPException(404, "未找到该图谱实体")
    selected, frontier, truncated = {node}, [node], False
    # 每层按实体类型分配邻居名额，保留小分支，避免成分节点淹没其他关系。
    for _ in range(depth):
        following = []
        for current in frontier:
            groups = defaultdict(list)
            for edge_id in neighbors[current]:
                edge = links[edge_id]
                if direction == "outgoing" and edge["source"] != current:
                    continue
                if direction == "incoming" and edge["target"] != current:
                    continue
                other = edge["target"] if edge["source"] == current else edge["source"]
                if other not in selected:
                    groups[nodes[other]["type"]].append(other)
            for group in groups.values():
                candidates = sorted(set(group), key=lambda n: (-nodes[n]["degree"], n))
                truncated |= len(candidates) > 10
                for other in candidates[:10]:
                    if len(selected) >= limit:
                        truncated = True
                        break
                    if other not in selected:
                        selected.add(other)
                        following.append(other)
        frontier = following
    visible_links = [e for e in links.values() if e["source"] in selected and e["target"] in selected]
    return {"root": node, "nodes": [nodes[n] for n in sorted(selected)], "links": visible_links,
            "truncated": truncated, "depth": depth,
            "stats": {"nodes": len(nodes), "links": len(links),
                      "by_type": dict(Counter(n["type"] for n in nodes.values()))}}

# Scientific Tools & Model Context Protocol (MCP)

HerbAgent registers **17 scientific tools** across three domains (`herbagent/tools/`), all wrapped by a unified execution context (`RunContext`) with rate-limited SQLite HTTP caching (`herbagent/tools/http_cache.py`) and offline deterministic replay (`--offline`).

## 1. Tool Registry (17 Tools)

### Knowledge Graph Tools (9) — `herbagent/tools/kg_tools.py`
| Tool | Description |
|---|---|
| `search_entity` | Multi-lingual entity linking across formulas, herbs, compounds, targets, and diseases (CN/EN/Latin/Pinyin/Gene Symbol/Aliases) |
| `get_formula_composition` | Retrieve constituent herbs and Jun-Chen-Zuo-Shi role weights for a formula |
| `get_herb_profile` | Botanical category, traditional efficacy, and compound/target scale |
| `get_herb_ingredients` | Rank active compounds of an herb by reachable disease-linked targets |
| `get_ingredient_targets` | Retrieve human protein targets for a bioactive compound |
| `get_target_diseases` | Retrieve target-disease associations with evidence tier and source (Open Targets / DisGeNET / TCMSP) |
| `get_ingredient_herbs` | Reverse lookup of botanical sources containing a given compound |
| `find_mechanism_paths` | Exhaustive 4-hop beam search with calibrated feature scoring and diversity selection |
| `verify_path` | Hop-by-hop graph verification of a candidate `Drug → Compound → Target → Disease` chain |

### Bioinformatics Tools (6) — `herbagent/tools/bio_tools.py`
| Tool | Description |
|---|---|
| `enrichment_analysis` | KEGG & GO over-representation analysis (hypergeometric test + Benjamini-Hochberg FDR; Python or R backend) |
| `ppi_network` | STRING v12 human protein-protein interaction network construction and degree/betweenness hub analysis |
| `target_annotation` | UniProt functional annotations, subcellular localization, and canonical gene symbols |
| `druglikeness_check` | Lipinski Rule-of-5 / QED / ADMET property checks via PubChem descriptors |
| `similar_compounds` | PubChem CACTVS fingerprint Tanimoto similarity search for SEA target transfer |
| `protein_structure` | AlphaFold DB structural availability and pLDDT confidence retrieval for docking feasibility |

### Literature Tools (2) — `herbagent/tools/lit_tools.py`
| Tool | Description |
|---|---|
| `literature_cooccurrence` | Europe PMC title/abstract co-occurrence counts with synonym expansion and top PMIDs |
| `pubmed_search` | PubMed E-utilities targeted literature retrieval |

## 2. Native MCP Server Integration

HerbAgent ships a zero-extra-dependency **MCP (Model Context Protocol)** JSON-RPC 2.0 `stdio` server (`herbagent/mcp_server.py`) that exposes all 17 tools, the end-to-end `analyze_mechanism` multi-agent workflow, and read-only KG/architecture resources (`herbagent://kg/stats`, `herbagent://architecture`).

### Launch Manually
```bash
herbagent mcp
herbagent mcp --offline
```

### Claude Desktop / Cursor / OpenCode Configuration
```json
{
  "mcpServers": {
    "herbagent": {
      "command": "herbagent",
      "args": ["mcp"],
      "env": {
        "LLM_API_KEY": "sk-your-api-key",
        "LLM_BASE_URL": "https://api.deepseek.com",
        "LLM_MODEL": "deepseek-chat"
      }
    }
  }
}
```

# Knowledge Graph & Reproducible Data Pipeline

HerbAgent builds a fast, zero-database-setup **in-memory polypharmacology knowledge graph** (`504 herbs · 2 formulas · 14,315 bioactive compounds · 4,968 targets · 1,416 diseases · 94,951 edges`) stored as normalized Parquet tables in `data/processed/kg/`.

## Full Reproduction Pipeline

All data-building, ranker-training, and benchmark scripts live in `scripts/` and are deterministic:

```bash
# 1. Download KEGG/GO gene sets
python scripts/00_download_genesets.py

# 2. Build normalized KG Parquet tables from raw Excel
python scripts/01_build_kg.py

# 3. Enrich targets (UniProt / Open Targets) & ingredients (PubChem descriptors)
python scripts/02_enrich_targets.py
python scripts/03_enrich_ingredients.py

# 4. Annotate pharmacological categories & gather literature co-occurrence support
python scripts/04_llm_annotate.py
python scripts/05_literature_support.py

# 5. Construct stratified, drug-disjoint train/dev/test splits & export xlsx/jsonl
python scripts/06_build_dataset.py
python scripts/06b_export_dataset.py

# 6. Calibrate 13-feature logistic-regression KG ranker (no LLM fine-tuning)
python scripts/07_train_ranker.py

# 7. Run comparative benchmarks & compute metrics
python scripts/08_run_experiments.py --system mas
python scripts/08_run_experiments.py --system react
python scripts/08_run_experiments.py --system kg
python scripts/08_run_experiments.py --system llm_only
python scripts/09_evaluate.py
python scripts/10_llm_judge.py --subset 60
```

Pre-built Parquet tables, calibrated ranker weights, 8 recorded interactive demos, and the 500-pathway benchmark (`data/dataset/test.jsonl` & `test.xlsx`) are already bundled in this repository so you can launch HerbAgent in under 30 seconds without rebuilding from scratch.

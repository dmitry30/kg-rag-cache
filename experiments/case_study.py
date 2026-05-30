"""Multi-hop case study: warmup 1-hop questions, then ask 2-hop questions.

Demonstrates that triples promoted during warmup let the system answer
2-hop questions from L1 KG, whereas Pure RAG (Config D) cannot chain.

Usage:
  python case_study.py --llm claude
  python case_study.py --llm claude --config D   # Pure RAG baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.rubq_loader import RuBQSample, hits_at_1, load_rubq
from src.knowledge_graph import KnowledgeGraph
from src.llm_client import build_llm_client
from src.pipeline import Pipeline, _UNKNOWN
from src.triple_extractor import TripleExtractor
from src.vector_store import VectorStore

# ── Question plan ──────────────────────────────────────────────────────────
# Each entry: (question_id, role, note)
# role: 'warmup' or 'multihop'
PLAN = [
    # Chain 1: Зимний дворец → Растрелли → стиль (барокко)
    # Q[8] warmup introduces Растрелли into KG via L2
    # Q[206] multihop: 2-hop via KG: Зимний дворец→Растрелли→стиль
    ("8",    "warmup",   "Зимний дворец — вводит Растрелли в KG"),
    ("206",  "enrich",   "Обогащение: архитектурный стиль Растрелли (L2 → KG)"),
    ("206",  "multihop", "2-hop: Зимний дворец → Растрелли → стиль"),

    # Chain 2: Ромео и Джульетта → Шекспир → пьеса в Эльсиноре (Гамлет)
    ("2",    "warmup",   "Ромео и Джульетта — вводит Шекспира в KG"),
    ("2047", "enrich",   "Обогащение: пьеса Шекспира в Эльсиноре (L2 → KG)"),
    ("2047", "multihop", "2-hop: Шекспир → пьеса в Эльсиноре"),

    # Chain 3: Семипалатинск → Казахстан → столица (Нур-Султан)
    ("33",   "warmup",   "Семипалатинск — вводит Казахстан в KG"),
    ("6552", "enrich",   "Обогащение: столица Казахстана (L2 → KG)"),
    ("6552", "multihop", "2-hop: Семипалатинск → Казахстан → столица"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="claude", choices=["claude", "local"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--config", default="B", choices=["B", "D"])
    parser.add_argument("--output", default="results/case_study")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all needed questions
    all_samples = load_rubq(split="test", limit=None)
    by_id = {s.question_id: s for s in all_samples}

    plan_samples: list[tuple[RuBQSample, str, str]] = []
    for qid, role, note in PLAN:
        s = by_id.get(qid)
        if s is None:
            print(f"WARNING: question {qid} not found")
            continue
        plan_samples.append((s, role, note))

    # Build vector store from all paragraphs in the plan
    run_id = f"cs_{args.config}_{args.llm}"
    db_dir = out_dir / f"chroma_{run_id}"
    kg = KnowledgeGraph()
    vs = VectorStore(persist_dir=db_dir, collection=f"cs_{run_id}")
    paragraphs = list({p for s, _, _ in plan_samples for p in s.paragraphs if p})
    added = vs.add_documents(paragraphs)
    print(f"Vector store: {vs.count()} docs ({added} new)")

    llm = build_llm_client(
        args.llm, model=args.model,
        log_path=out_dir / f"llm_log_{run_id}.jsonl",
    )
    extractor = TripleExtractor(llm)
    pipeline = Pipeline(
        kg=kg, vector_store=vs, llm=llm, extractor=extractor,
        config=args.config, anon_mode="hard" if args.config == "B" else "none",
        top_k_docs=3, traversal_depth=2,
    )

    results = []
    print(f"\nConfig {args.config} / {args.llm.upper()}  — {len(plan_samples)} questions\n{'─'*60}")

    for sample, role, note in plan_samples:
        kg_before = kg.stats()
        t0 = time.monotonic()
        result = pipeline.query(sample.question)
        elapsed = time.monotonic() - t0
        kg_after = kg.stats()

        is_hit = hits_at_1(result.answer, sample.answers) if result.answer != _UNKNOWN else False
        status = "✓" if is_hit else ("?" if result.answer == _UNKNOWN else "✗")
        tag = f"[{role.upper()[:7]}]"

        print(f"{tag:<10} {status} {note}")
        print(f"           Q: {sample.question}")
        print(f"           Gold: {sample.answers[0]!r}  →  Got: {result.answer!r}")
        print(f"           Level: {result.level}  elapsed: {elapsed:.1f}s")
        print(f"           KG: {kg_before['nodes']}→{kg_after['nodes']} nodes, "
              f"{kg_before['provisional_edges']}→{kg_after['provisional_edges']} edges")
        print()

        results.append({
            "question_id": sample.question_id,
            "question": sample.question,
            "gold": sample.answers[0],
            "answer": result.answer,
            "is_hit": is_hit,
            "level": result.level,
            "elapsed_s": round(elapsed, 2),
            "role": role,
            "note": note,
            "kg_before": kg_before,
            "kg_after": kg_after,
        })

    # Summary
    warmup  = [r for r in results if r["role"] == "warmup"]
    multihop = [r for r in results if r["role"] == "multihop"]
    mh_hits = sum(1 for r in multihop if r["is_hit"])
    mh_l1   = sum(1 for r in multihop if r["level"] == "L1_KG")

    print("="*60)
    print(f"Multi-hop results: {mh_hits}/{len(multihop)} correct")
    print(f"Answered from L1 KG: {mh_l1}/{len(multihop)}")
    final_kg = kg.stats()
    print(f"Final KG: {final_kg['nodes']} nodes, {final_kg['provisional_edges']} edges")

    out_file = out_dir / f"results_{run_id}.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResults saved → {out_file}")


if __name__ == "__main__":
    main()

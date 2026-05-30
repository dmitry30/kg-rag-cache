"""Evaluation runner for v2 pipeline on RuBQ 2.0.

Usage examples:
  # Quick check: 10 questions, Config B
  python run_eval.py --llm local --model qwen2.5-7b --config B --limit 10

  # Two-pass: warm up KG on 30 questions, then re-run same questions from L1
  python run_eval.py --llm local --model qwen2.5-7b --config B --limit 30 --two-pass

  # 1-hop questions only (easier, better L2 performance)
  python run_eval.py --llm local --model qwen2.5-7b --config B --limit 30 --tags 1-hop

  # Compare configs (run separately, results accumulate)
  python run_eval.py --llm local --model qwen2.5-7b --config D --limit 30
  python run_eval.py --llm local --model qwen2.5-7b --config A --limit 30

  # Resume interrupted run
  python run_eval.py --llm local --model qwen2.5-7b --config B --limit 50 --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.knowledge_graph import KnowledgeGraph
from src.llm_client import build_llm_client
from src.pipeline import Pipeline, _UNKNOWN
from src.triple_extractor import TripleExtractor
from src.vector_store import VectorStore
from experiments.rubq_loader import RuBQSample, hits_at_1, load_rubq


@dataclass
class PassStats:
    hits: int = 0
    total: int = 0
    false_miss: int = 0
    wrong_answers: int = 0
    coverage_snapshots: list[dict] = field(default_factory=list)
    timing_agg: dict[str, list[float]] = field(default_factory=dict)


def config_hash(args: argparse.Namespace) -> str:
    key = f"{args.llm}|{args.model}|{args.config}|{args.anon}|{args.ner}|{args.traversal}|{args.seed}"
    return hashlib.md5(key.encode()).hexdigest()[:8]


def load_existing(output_file: Path) -> set[str]:
    done: set[str] = set()
    if not output_file.exists():
        return done
    with output_file.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                done.add(str(rec["question_id"]))
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def build_pipeline(args: argparse.Namespace, kg: KnowledgeGraph, vs: VectorStore) -> Pipeline:
    log_path = Path(args.output) / f"llm_log_{args.config}_{config_hash(args)}.jsonl"
    llm = build_llm_client(args.llm, model=args.model, base_url=args.base_url, log_path=log_path)
    extractor = TripleExtractor(llm)
    return Pipeline(
        kg=kg,
        vector_store=vs,
        llm=llm,
        extractor=extractor,
        config=args.config,
        anon_mode=args.anon,
        ner_backend=args.ner,
        confidence_threshold=args.confidence,
        top_k_docs=args.top_k,
        traversal=args.traversal,
        traversal_depth=args.traversal_depth,
    )


def fhr_approx(config: str, anon: str) -> float | str:
    """Approximate FHR based on config and anonymization mode.

    Config A (no context): every correct answer comes from parametric memory → FHR = Hits@1.
    Config B/D/E with anon=hard: entities replaced by ENT_X → model cannot use
      entity-specific parametric knowledge → FHR ≈ 0.
    Otherwise: cannot determine automatically.

    Returns a float [0.0, 1.0] if deterministic, or "hits_at_1" / "n/a" as a string tag.
    """
    if config == "A":
        return "hits_at_1"   # FHR equals Hits@1: all correct answers = parametric memory
    if anon == "hard":
        return 0.0            # anonymization blocks parametric memory
    return "n/a"


def _aggregate_timing(output_file: Path) -> dict:
    timing_agg: dict[str, list[float]] = {}
    if not output_file.exists():
        return {}
    with output_file.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                for stage, t in (rec.get("timing") or {}).items():
                    timing_agg.setdefault(stage, []).append(t)
            except (json.JSONDecodeError, AttributeError):
                pass
    return {
        stage: {
            "mean_s": round(sum(vals) / len(vals), 3),
            "min_s": round(min(vals), 3),
            "max_s": round(max(vals), 3),
            "n": len(vals),
        }
        for stage, vals in timing_agg.items()
    }


def run_pass(
    samples: list[RuBQSample],
    pipeline: Pipeline,
    kg: KnowledgeGraph,
    done_ids: set[str],
    output_file: Path,
    args: argparse.Namespace,
    pass_label: str = "",
    kg_checkpoint: Path | None = None,
) -> PassStats:
    """Run one evaluation pass. Writes results to output_file."""
    stats = PassStats()
    prefix = f"[{pass_label}] " if pass_label else ""

    with output_file.open("a", encoding="utf-8") as out_f:
        for i, sample in enumerate(samples):
            if sample.question_id in done_ids:
                continue

            t0 = time.monotonic()
            result = pipeline.query(sample.question)
            elapsed = time.monotonic() - t0

            is_hit = hits_at_1(result.answer, sample.answers) if result.answer != _UNKNOWN else False
            is_unknown = result.answer == _UNKNOWN

            stats.hits += int(is_hit)
            stats.total += 1
            if is_unknown:
                stats.false_miss += 1
            elif not is_hit:
                stats.wrong_answers += 1

            for stage, t in (result.timing or {}).items():
                stats.timing_agg.setdefault(stage, []).append(t)

            record = {
                "question_id": sample.question_id,
                "question": sample.question,
                "gold_answers": sample.answers,
                "answer": result.answer,
                "level": result.level,
                "hit": is_hit,
                "elapsed_s": round(elapsed, 2),
                "timing": result.timing,
                "kg_before": result.kg_stats_before,
                "kg_after": result.kg_stats_after,
                "config": args.config,
                "pass": pass_label,
                "context_docs": result.context_docs,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            # Save KG checkpoint after each record so we can resume on crash
            if kg_checkpoint is not None:
                kg.save(kg_checkpoint)

            if stats.total % 10 == 0:
                cov = pipeline.coverage_stats()
                cov["after_k"] = stats.total
                cov["kg_nodes"] = kg.stats()["nodes"]
                cov["kg_provisional"] = kg.stats()["provisional_edges"]
                stats.coverage_snapshots.append(cov)

            status = "✓" if is_hit else ("?" if is_unknown else "✗")
            print(
                f"{prefix}[{i+1}/{len(samples)}] {status} "
                f"Q: {sample.question[:55]!r} "
                f"→ {result.answer[:35]!r} [{result.level}] {elapsed:.1f}s"
            )

    return stats


def _pass_summary(stats: PassStats, kg: KnowledgeGraph, pipeline: Pipeline) -> dict:
    n = max(1, stats.total)
    timing = {
        stage: {
            "mean_s": round(sum(vals) / len(vals), 3),
            "min_s": round(min(vals), 3),
            "max_s": round(max(vals), 3),
        }
        for stage, vals in stats.timing_agg.items()
    }
    return {
        "total": stats.total,
        "hits": stats.hits,
        "hits_at_1": round(stats.hits / n, 3),
        "false_miss_rate": round(stats.false_miss / n, 3),
        "wrong_answer_rate": round(stats.wrong_answers / n, 3),
        "coverage_by_level": dict(pipeline.coverage_stats()["by_level"]),
        "coverage_snapshots": stats.coverage_snapshots,
        "kg_stats": kg.stats(),
        "timing": timing,
    }


def load_pass_summary(results_file: Path, kg: KnowledgeGraph) -> dict:
    """Reconstruct pass summary from saved JSONL results (used when pass1 already complete on resume)."""
    hits = total = false_miss = wrong_answers = 0
    level_counts: dict[str, int] = {}
    timing_agg: dict[str, list[float]] = {}
    with results_file.open(encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                total += 1
                if rec.get("hit"):
                    hits += 1
                answer = rec.get("answer", "")
                if answer == _UNKNOWN:
                    false_miss += 1
                elif not rec.get("hit"):
                    wrong_answers += 1
                lvl = rec.get("level", "MISS")
                level_counts[lvl] = level_counts.get(lvl, 0) + 1
                for stage, t in (rec.get("timing") or {}).items():
                    timing_agg.setdefault(stage, []).append(t)
            except (json.JSONDecodeError, KeyError):
                pass
    n = max(1, total)
    timing = {
        stage: {
            "mean_s": round(sum(v) / len(v), 3),
            "min_s": round(min(v), 3),
            "max_s": round(max(v), 3),
        }
        for stage, v in timing_agg.items()
    }
    return {
        "total": total,
        "hits": hits,
        "hits_at_1": round(hits / n, 3),
        "false_miss_rate": round(false_miss / n, 3),
        "wrong_answer_rate": round(wrong_answers / n, 3),
        "coverage_by_level": level_counts,
        "coverage_snapshots": [],
        "kg_stats": kg.stats(),
        "timing": timing,
    }


def print_pass_summary(label: str, summary: dict, fhr: float | str) -> None:
    print(f"\n{'='*55}")
    print(f"  {label}")
    print(f"  Hits@1:  {summary['hits']}/{summary['total']} = {summary['hits_at_1']:.1%}")
    print(f"  WAR:     {summary['wrong_answer_rate']:.1%}")
    print(f"  FMR:     {summary['false_miss_rate']:.1%}")
    fhr_str = f"{fhr:.1%}" if isinstance(fhr, float) else f"≈ Hits@1 = {summary['hits_at_1']:.1%}" if fhr == "hits_at_1" else fhr
    print(f"  FHR:     {fhr_str}")
    cov = summary["coverage_by_level"]
    print(f"  L1/L2/MISS: {cov.get('L1_KG',0)}/{cov.get('L2_VECTOR',0)}/{cov.get('MISS',0)}")
    print(f"  KG:      {summary['kg_stats']}")
    timing = summary.get("timing", {})
    if timing:
        parts = [f"{k}={v['mean_s']:.1f}s" for k, v in timing.items()]
        print(f"  Timing:  {', '.join(parts)}")


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{args.config}_{config_hash(args)}"
    print(f"Run ID: {run_id}")
    print(f"Config: {args.config} | LLM: {args.llm} ({args.model}) | "
          f"Anon: {args.anon} | NER: {args.ner} | Traversal: {args.traversal}")
    if args.two_pass:
        print("Mode: TWO-PASS (pass1=warm-up, pass2=recall from L1)")

    # Load dataset
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None
    if args.questions_file:
        import json as _json
        raw = _json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
        samples = [
            RuBQSample(
                question_id=r["question_id"],
                question=r["question"],
                answers=r["answers"],
                paragraphs=r["paragraphs"],
                tags=r.get("tags", []),
            )
            for r in raw
        ]
        print(f"Loaded {len(samples)} questions from {args.questions_file}.")
    else:
        print(f"Loading RuBQ 2.0{f' (tags: {tags})' if tags else ''}...")
        samples = load_rubq(split="test", limit=args.limit, seed=args.seed, tags_include=tags)

    if args.question_id is not None:
        samples = [s for s in samples if s.question_id == str(args.question_id)]
        if not samples:
            print(f"Question ID {args.question_id} not found.")
            return

    print(f"Loaded {len(samples)} questions.")

    # Build KG and vector store (shared between passes)
    db_dir = out_dir / f"chroma_{run_id}"
    kg = KnowledgeGraph()
    vs = VectorStore(persist_dir=db_dir, collection=f"rubq_{run_id}")

    print("Indexing paragraphs into vector store...")
    paragraphs = [p for s in samples for p in s.paragraphs if p]
    added = vs.add_documents(paragraphs)
    print(f"Vector store: {vs.count()} docs ({added} new).")

    pipeline = build_pipeline(args, kg, vs)
    fhr = fhr_approx(args.config, args.anon)

    # ── File paths ────────────────────────────────────────────────────
    if args.two_pass:
        p1_file = out_dir / f"results_{run_id}_p1.jsonl"
        p2_file = out_dir / f"results_{run_id}_p2.jsonl"
        summary_file = out_dir / f"summary_{run_id}_two_pass.json"
    else:
        p1_file = out_dir / f"results_{run_id}.jsonl"
        summary_file = out_dir / f"summary_{run_id}.json"

    kg_checkpoint = out_dir / f"kg_checkpoint_{run_id}_p1.json"

    # ── Resume logic ─────────────────────────────────────────────────
    done_ids_p1: set[str] = set()
    done_ids_p2: set[str] = set()
    p1_already_complete = False

    if args.resume:
        if args.two_pass:
            p1_existing = load_existing(p1_file)
            all_qids = {s.question_id for s in samples}
            if p1_existing >= all_qids:
                # pass1 finished — skip it, resume pass2
                p1_already_complete = True
                done_ids_p2 = load_existing(p2_file)
                print(f"Pass 1 complete ({len(p1_existing)} questions). Resuming pass 2: {len(done_ids_p2)} done.")
                if kg_checkpoint.exists():
                    kg.load(kg_checkpoint)
                    print(f"KG restored from checkpoint: {kg.stats()}")
                else:
                    print("WARNING: no KG checkpoint found — pass 2 will use empty KG.")
            else:
                done_ids_p1 = p1_existing
                print(f"Resuming pass 1: {len(done_ids_p1)} done.")
                if kg_checkpoint.exists():
                    kg.load(kg_checkpoint)
                    print(f"KG restored from checkpoint: {kg.stats()}")
        else:
            done_ids_p1 = load_existing(p1_file)
            print(f"Resuming: {len(done_ids_p1)} already done.")

    # ── PASS 1 ────────────────────────────────────────────────────────
    pass1_label = "PASS1" if args.two_pass else ""
    print(f"\n{'-'*55}")

    if p1_already_complete:
        p1_summary = load_pass_summary(p1_file, kg)
        print_pass_summary("PASS 1 — warm-up (loaded from file)", p1_summary, fhr)
    else:
        if args.two_pass:
            print("PASS 1: warming up KG (L1 will be cold)...")
        stats1 = run_pass(
            samples, pipeline, kg, done_ids_p1, p1_file, args,
            pass_label=pass1_label,
            kg_checkpoint=kg_checkpoint if args.two_pass else None,
        )
        p1_summary = _pass_summary(stats1, kg, pipeline)
        print_pass_summary("PASS 1 — warm-up" if args.two_pass else "Results", p1_summary, fhr)

    if not args.two_pass:
        timing_summary = _aggregate_timing(p1_file)
        summary = {
            "run_id": run_id,
            "config": args.config,
            "llm": args.llm,
            "model": args.model,
            "anon": args.anon,
            "ner": args.ner,
            "seed": args.seed,
            "tags": tags,
            "traversal": args.traversal,
            "traversal_depth": args.traversal_depth,
            "top_k": args.top_k,
            "fhr_approx": fhr if isinstance(fhr, float) else f"~{p1_summary['hits_at_1']}",
            **p1_summary,
            "timing": timing_summary,
        }
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSummary: {summary_file}")
        return

    # ── PASS 2 (two-pass only) ────────────────────────────────────────
    print(f"\n{'-'*55}")
    print(f"PASS 2: KG has {kg.stats()['nodes']} nodes, {kg.stats()['provisional_edges']} provisional edges.")
    print("Re-running same questions — L1 should fire for known entities...")
    if done_ids_p2:
        print(f"Resuming pass 2: {len(done_ids_p2)} already done.")

    # Reset coverage tracking but KEEP KG and promoter cache (docs already extracted)
    pipeline._coverage = {"L1_KG": 0, "L2_VECTOR": 0, "L3_WEB": 0, "MISS": 0}
    pipeline._total_queries = 0

    stats2 = run_pass(samples, pipeline, kg, done_ids_p2, p2_file, args, pass_label="PASS2")
    p2_summary = _pass_summary(stats2, kg, pipeline)
    print_pass_summary("PASS 2 — recall from KG", p2_summary, fhr)

    # Compute improvement metrics
    l1_p1 = p1_summary["coverage_by_level"].get("L1_KG", 0)
    l1_p2 = p2_summary["coverage_by_level"].get("L1_KG", 0)
    hits_improvement = p2_summary["hits_at_1"] - p1_summary["hits_at_1"]

    t_l1_p2 = p2_summary["timing"].get("l1_lookup", {}).get("mean_s", 0)
    t_llm_p1 = p1_summary["timing"].get("llm", {}).get("mean_s", 0)
    t_llm_p2 = p2_summary["timing"].get("llm", {}).get("mean_s", 0)

    print(f"\n{'='*55}")
    print(f"  TWO-PASS COMPARISON")
    print(f"  L1 hits: {l1_p1} → {l1_p2} (+{l1_p2 - l1_p1})")
    print(f"  Hits@1:  {p1_summary['hits_at_1']:.1%} → {p2_summary['hits_at_1']:.1%} ({hits_improvement:+.1%})")
    print(f"  FMR:     {p1_summary['false_miss_rate']:.1%} → {p2_summary['false_miss_rate']:.1%}")
    if t_l1_p2 > 0:
        print(f"  L1 speed (pass2): {t_l1_p2:.3f}s vs L2 LLM (pass1): {t_llm_p1:.2f}s")

    summary = {
        "run_id": run_id,
        "config": args.config,
        "llm": args.llm,
        "model": args.model,
        "anon": args.anon,
        "ner": args.ner,
        "seed": args.seed,
        "tags": tags,
        "traversal": args.traversal,
        "traversal_depth": args.traversal_depth,
        "top_k": args.top_k,
        "two_pass": True,
        "fhr_approx": fhr if isinstance(fhr, float) else f"~{p1_summary['hits_at_1']}",
        "pass1": p1_summary,
        "pass2": p2_summary,
        "delta": {
            "l1_hits": l1_p2 - l1_p1,
            "hits_at_1": round(hits_improvement, 3),
            "fmr": round(p2_summary["false_miss_rate"] - p1_summary["false_miss_rate"], 3),
        },
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Summary: {summary_file}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate v2 pipeline on RuBQ 2.0")
    p.add_argument("--llm", choices=["local", "claude"], default="local")
    p.add_argument("--model", default=None, help="LMStudio model name (required for --llm local)")
    p.add_argument("--base-url", default="http://localhost:1234/v1",
                   help="LM Studio base URL (default: http://localhost:1234/v1). "
                        "Use e.g. http://192.168.1.50:1234/v1 for remote machine.")
    p.add_argument("--config", choices=["A", "B", "C", "D", "E", "B'"], default="B")
    p.add_argument("--anon", choices=["hard", "soft", "none"], default="hard")
    p.add_argument("--ner", choices=["none", "natasha", "spacy"], default="none")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--questions-file", default=None,
                   help="Path to pre-made JSON dataset (e.g. experiments/rubq_100.json). "
                        "Overrides --limit / --seed / --tags.")
    p.add_argument("--question-id", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--confidence", type=float, default=0.6)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--traversal", choices=["none", "bfs", "llm"], default="bfs")
    p.add_argument("--traversal-depth", type=int, default=2)
    p.add_argument("--output", default="experiments/results")
    p.add_argument("--resume", action="store_true",
                   help="Skip already-saved questions. Works with --two-pass: resumes pass1 from KG checkpoint, "
                        "or skips to pass2 if pass1 is complete.")
    p.add_argument("--two-pass", action="store_true",
                   help="Pass 1: warm up KG. Pass 2: same questions from L1.")
    p.add_argument("--tags", default=None,
                   help="Filter questions by tag, e.g. '1-hop' or '2-hop' (comma-separated)")

    args = p.parse_args()

    if args.llm == "local" and not args.model:
        p.error("--model is required when --llm local")

    run(args)


if __name__ == "__main__":
    main()

"""Quick inspection of the most recent experiment run.

Usage:
  python experiments/check_last.py                    # latest run
  python experiments/check_last.py --pass 1           # pass1 results only
  python experiments/check_last.py --questions        # all Q&A detail
  python experiments/check_last.py --kg               # what's in the KG log
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def latest_files(results_dir: Path) -> tuple[Path | None, Path | None]:
    """Return most recently modified (summary, jsonl) pair."""
    summaries = sorted(results_dir.glob("summary_*.json"), key=lambda p: p.stat().st_mtime)
    jsonls = sorted(results_dir.glob("results_*.jsonl"), key=lambda p: p.stat().st_mtime)
    return (summaries[-1] if summaries else None,
            jsonls[-1] if jsonls else None)


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    # Deduplicate by question_id, keep last
    seen: dict[str, dict] = {}
    for r in records:
        seen[str(r["question_id"])] = r
    return list(seen.values())


def print_summary(summary: dict) -> None:
    two_pass = summary.get("two_pass", False)
    print(f"\nRun: {summary['run_id']}")
    print(f"Config: {summary['config']} | anon={summary['anon']} | "
          f"traversal={summary.get('traversal','?')} | top-k={summary.get('top_k','?')}")
    tags = summary.get("tags") or []
    if tags:
        print(f"Tags: {', '.join(tags)}")

    if two_pass:
        p1 = summary.get("pass1", {})
        p2 = summary.get("pass2", {})
        d = summary.get("delta", {})
        print(f"\n{'─'*50}")
        print(f"  PASS 1 (warm-up)")
        print(f"  Hits@1:  {p1.get('hits_at_1', 0):.1%}  ({p1.get('hits',0)}/{p1.get('total',0)})")
        print(f"  FMR:     {p1.get('false_miss_rate', 0):.1%}")
        c1 = p1.get("coverage_by_level", {})
        print(f"  L1/L2/MISS: {c1.get('L1_KG',0)}/{c1.get('L2_VECTOR',0)}/{c1.get('MISS',0)}")
        kg = p1.get("kg_stats", {})
        print(f"  KG after pass1: {kg.get('nodes',0)} nodes, {kg.get('provisional_edges',0)} edges")
        t = p1.get("timing", {})
        if t:
            parts = [f"{k}={v['mean_s']:.1f}s" for k, v in t.items()]
            print(f"  Timing:  {', '.join(parts)}")

        print(f"\n{'─'*50}")
        print(f"  PASS 2 (recall from KG)")
        print(f"  Hits@1:  {p2.get('hits_at_1', 0):.1%}  ({p2.get('hits',0)}/{p2.get('total',0)})")
        print(f"  FMR:     {p2.get('false_miss_rate', 0):.1%}")
        c2 = p2.get("coverage_by_level", {})
        print(f"  L1/L2/MISS: {c2.get('L1_KG',0)}/{c2.get('L2_VECTOR',0)}/{c2.get('MISS',0)}")
        t2 = p2.get("timing", {})
        if t2:
            parts2 = [f"{k}={v['mean_s']:.1f}s" for k, v in t2.items()]
            print(f"  Timing:  {', '.join(parts2)}")

        print(f"\n{'='*50}")
        l1_delta = d.get('l1_hits', 0)
        h_delta = d.get('hits_at_1', 0)
        print(f"  L1 hits gained:   {l1_delta:+d}")
        print(f"  Hits@1 change:    {h_delta:+.1%}")
        fhr = summary.get("fhr_approx", "?")
        print(f"  FHR:              {fhr}")
    else:
        hits = summary.get("hits_at_1", 0)
        fmr = summary.get("false_miss_rate", 0)
        cov = summary.get("coverage_by_level", {})
        print(f"\n  Hits@1:  {hits:.1%}  ({summary.get('hits',0)}/{summary.get('total',0)})")
        print(f"  FMR:     {fmr:.1%}")
        print(f"  L1/L2/MISS: {cov.get('L1_KG',0)}/{cov.get('L2_VECTOR',0)}/{cov.get('MISS',0)}")
        fhr = summary.get("fhr_approx", "?")
        print(f"  FHR:     {fhr}")


def print_questions(records: list[dict], pass_filter: str | None = None) -> None:
    if pass_filter:
        records = [r for r in records if r.get("pass", "") == pass_filter]
    records = sorted(records, key=lambda r: str(r.get("question_id", "")))

    for r in records:
        status = "✓" if r.get("hit") else ("?" if r.get("answer") == "UNKNOWN" else "✗")
        level = r.get("level", "?")
        elapsed = r.get("elapsed_s", 0)
        p = r.get("pass", "")
        prefix = f"[{p}] " if p else ""
        print(f"\n{prefix}{status} [{level:10s}] {elapsed:5.1f}s  ID={r.get('question_id')}")
        print(f"   Q: {r.get('question','')[:70]}")
        print(f"   ans:  {r.get('answer','')[:60]}")
        print(f"   gold: {', '.join(r.get('gold_answers',[])[:3])[:60]}")
        t = r.get("timing") or {}
        if t:
            parts = [f"{k}={v:.2f}s" for k, v in t.items()]
            print(f"   timing: {', '.join(parts)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Quick check of last experiment results")
    p.add_argument("--dir", default="experiments/results", help="Results directory")
    p.add_argument("--pass", dest="pass_filter", choices=["PASS1", "PASS2"],
                   help="Filter to one pass (for two-pass runs)")
    p.add_argument("--questions", action="store_true", help="Show per-question detail")
    p.add_argument("--no-summary", action="store_true", help="Skip summary, show questions only")
    args = p.parse_args()

    results_dir = Path(args.dir)
    if not results_dir.exists():
        print(f"No results directory: {results_dir}")
        sys.exit(1)

    summary_path, jsonl_path = latest_files(results_dir)

    if not summary_path:
        print("No summary files found.")
        sys.exit(1)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if not args.no_summary:
        print_summary(summary)

    if args.questions or args.pass_filter:
        # For two-pass, look for pass-specific files
        run_id = summary["run_id"]
        if summary.get("two_pass"):
            if args.pass_filter == "PASS2" or args.pass_filter is None:
                p2_file = results_dir / f"results_{run_id}_p2.jsonl"
                if p2_file.exists():
                    if args.pass_filter:
                        print(f"\n─── {args.pass_filter} per-question ───")
                        print_questions(load_jsonl(p2_file), pass_filter=args.pass_filter)
                    else:
                        print("\n─── PASS 2 per-question ───")
                        print_questions(load_jsonl(p2_file))
            if args.pass_filter == "PASS1" or args.pass_filter is None:
                p1_file = results_dir / f"results_{run_id}_p1.jsonl"
                if p1_file.exists():
                    print("\n─── PASS 1 per-question ───")
                    print_questions(load_jsonl(p1_file), pass_filter=args.pass_filter)
        else:
            if jsonl_path:
                print_questions(load_jsonl(jsonl_path), pass_filter=args.pass_filter)


if __name__ == "__main__":
    main()

"""Compare multiple experiment runs and print summary tables.

Usage:
  python experiments/analyze_results.py experiments/results/

  # Compare specific run IDs:
  python experiments/analyze_results.py experiments/results/ --runs B_eb09f862 D_abc12345

  # Show per-question breakdown for one run:
  python experiments/analyze_results.py experiments/results/ --detail B_eb09f862
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_summary(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return records


def fmt_pct(v: float) -> str:
    return f"{v:.1%}"


def fmt_time(t: dict | None) -> str:
    if not t:
        return "—"
    return f"{t['mean_s']:.1f}s"


def print_comparison(summaries: list[dict]) -> None:
    if not summaries:
        print("No summaries found.")
        return

    cols = ["run_id", "config", "model", "anon", "n", "Hits@1", "FMR", "L1", "L2", "MISS",
            "t_l1", "t_promo", "t_llm", "kg_nodes", "kg_prov"]
    col_w = [14, 6, 22, 6, 5, 7, 6, 5, 5, 5, 6, 7, 6, 8, 8]

    header = "  ".join(c.ljust(w) for c, w in zip(cols, col_w))
    print(header)
    print("-" * len(header))

    for s in summaries:
        cov = s.get("coverage_by_level", {})
        timing = s.get("timing", {})
        kg = s.get("kg_final", {})
        n = s.get("total", 0)
        row = [
            s.get("run_id", "?")[:14],
            s.get("config", "?"),
            (s.get("model") or "claude")[:22],
            s.get("anon", "?")[:6],
            str(n),
            fmt_pct(s.get("hits_at_1", 0)),
            fmt_pct(s.get("false_miss_rate", 0)),
            str(cov.get("L1_KG", 0)),
            str(cov.get("L2_VECTOR", 0)),
            str(cov.get("MISS", 0)),
            fmt_time(timing.get("l1_lookup")),
            fmt_time(timing.get("promotion")),
            fmt_time(timing.get("llm")),
            str(kg.get("nodes", 0)),
            str(kg.get("provisional_edges", 0)),
        ]
        print("  ".join(str(v).ljust(w) for v, w in zip(row, col_w)))


def print_detail(records: list[dict]) -> None:
    if not records:
        print("No records found.")
        return

    # Deduplicate by question_id (keep last)
    seen: dict[str, dict] = {}
    for r in records:
        seen[str(r["question_id"])] = r
    records = list(seen.values())

    hits = sum(1 for r in records if r.get("hit"))
    unknowns = sum(1 for r in records if r.get("answer") == "UNKNOWN")
    total = len(records)

    print(f"\nTotal: {total}  Hits@1: {hits}/{total} = {hits/max(1,total):.1%}  "
          f"FMR: {unknowns}/{total} = {unknowns/max(1,total):.1%}\n")

    for r in records:
        status = "✓" if r.get("hit") else ("?" if r.get("answer") == "UNKNOWN" else "✗")
        level = r.get("level", "?")
        q = r.get("question", "")[:60]
        ans = r.get("answer", "")[:40]
        gold = ", ".join(r.get("gold_answers", [])[:3])[:40]
        elapsed = r.get("elapsed_s", 0)
        print(f"{status} [{level:10s}] {elapsed:5.1f}s  Q: {q}")
        print(f"   ans: {ans}")
        print(f"   gold: {gold}")
        print()


def print_coverage_growth(summaries: list[dict]) -> None:
    """Print Coverage@k snapshots to show KG warm-up effect."""
    for s in summaries:
        snaps = s.get("coverage_snapshots", [])
        if not snaps:
            continue
        print(f"\nCoverage@k for {s['run_id']}:")
        print(f"  {'k':>6}  {'L1_KG':>6}  {'L2_VEC':>6}  {'MISS':>6}  {'KG_conf':>7}")
        for snap in snaps:
            bl = snap.get("by_level", {})
            print(f"  {snap['after_k']:>6}  {bl.get('L1_KG',0):>6}  "
                  f"{bl.get('L2_VECTOR',0):>6}  {bl.get('MISS',0):>6}  "
                  f"{snap.get('kg_confirmed',0):>7}")


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze v2 experiment results")
    p.add_argument("results_dir", help="Directory with summary_*.json and results_*.jsonl files")
    p.add_argument("--runs", nargs="*", help="Filter to specific run IDs")
    p.add_argument("--detail", help="Show per-question breakdown for this run ID")
    p.add_argument("--coverage", action="store_true", help="Show Coverage@k growth tables")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"Directory not found: {results_dir}")
        sys.exit(1)

    summary_files = sorted(results_dir.glob("summary_*.json"))
    if args.runs:
        summary_files = [f for f in summary_files if any(r in f.name for r in args.runs)]

    summaries = [load_summary(f) for f in summary_files]

    if args.detail:
        jsonl = results_dir / f"results_{args.detail}.jsonl"
        if not jsonl.exists():
            print(f"File not found: {jsonl}")
            sys.exit(1)
        records = load_records(jsonl)
        print_detail(records)
        return

    print(f"\nFound {len(summaries)} run(s) in {results_dir}\n")
    print_comparison(summaries)

    if args.coverage:
        print_coverage_growth(summaries)


if __name__ == "__main__":
    main()

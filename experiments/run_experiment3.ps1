# ============================================================
# Experiment 3 — RuBQ 2.0, 100 questions (30 original + 70)
# Run from:  practical/v2/
# Python:    C:\Users\4ert\AppData\Local\Programs\Python\Python312\python.exe
# ============================================================
#
# Run each block separately — they are independent.
# Config A is cheapest (no KG). Config B two-pass is slowest (~50 min per model).
# Results go to:  experiments/results/
#
# Usage:
#   cd "c:\Users\4ert\Desktop\учеба\DIPLOMA\practical\v2"
#   .\experiments\run_experiment3.ps1
# Or run individual commands below one by one.

$PYTHON = "C:\Users\4ert\AppData\Local\Programs\Python\Python312\python.exe"
$QFILE  = "experiments/rubq_100.json"

# ── Config A: LLM-only baseline ───────────────────────────────────────────────
# --resume: пропускает уже готовые question_id, прогоняет только новые 70

Write-Host "`n[1/5] Config A — Claude (baseline, resume 30→100, ~10 min)" -ForegroundColor Cyan
& $PYTHON experiments/run_eval.py `
    --llm claude --config A --anon hard `
    --questions-file $QFILE --resume

Write-Host "`n[2/5] Config A — Qwen3-8b (baseline, resume, ~60 min local)" -ForegroundColor Cyan
& $PYTHON experiments/run_eval.py `
    --llm local --model qwen3-8b --config A --anon none `
    --questions-file $QFILE --resume

# ── Config D: Pure RAG (single-pass) ──────────────────────────────────────────

Write-Host "`n[3/5] Config D — Claude (Pure RAG, resume 30→100, ~10 min)" -ForegroundColor Cyan
& $PYTHON experiments/run_eval.py `
    --llm claude --config D --anon hard `
    --questions-file $QFILE --resume

Write-Host "`n[4/5] Config D — Qwen3-8b (Pure RAG, resume, ~45 min local)" -ForegroundColor Cyan
& $PYTHON experiments/run_eval.py `
    --llm local --model qwen3-8b --config D --anon hard `
    --questions-file $QFILE --resume

# ── Config B: KG+Vector two-pass ──────────────────────────────────────────────
# ВНИМАНИЕ: two-pass не поддерживает --resume. Прогоняет все 100 с нуля.
# KG строится на pass1 целиком — нельзя разбить на части.

Write-Host "`n[5/5] Config B — Claude two-pass (anon=hard, все 100, ~50 min)" -ForegroundColor Cyan
& $PYTHON experiments/run_eval.py `
    --llm claude --config B --anon hard --two-pass --resume `
    --questions-file $QFILE

# Config B Qwen (~4 h local) — раскомментировать когда есть время:
# Write-Host "`n[6/6] Config B — Qwen3-8b two-pass (anon=hard, ~4h local)" -ForegroundColor Yellow
# & $PYTHON experiments/run_eval.py `
#     --llm local --model qwen3-8b --config B --anon hard --two-pass --resume `
#     --questions-file $QFILE

Write-Host "`nAll done. Results in experiments/results/" -ForegroundColor Green
Write-Host "Run analyze:  $PYTHON experiments/analyze_results.py experiments/results/"

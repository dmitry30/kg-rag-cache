"""
Evaluation correction script for GraphRAG experiment results.
Applies fuzzy matching to fix false negatives caused by inflection, date formats, etc.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


FILES: list[tuple[str, str]] = [
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_A_cee20aca.jsonl",
        "Config A Claude",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_A_51881707.jsonl",
        "Config A Qwen",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_D_ad903550.jsonl",
        "Config D Claude",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_D_3da2f814.jsonl",
        "Config D Qwen",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_B_92c740d9_p1.jsonl",
        "Config B Claude pass1",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/practical/v2/experiments/results/results_B_92c740d9_p2.jsonl",
        "Config B Claude pass2",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/frompc/test2/results/results_B_815fb58f_p1.jsonl",
        "Config B Qwen pass1",
    ),
    (
        "C:/Users/4ert/Desktop/учеба/DIPLOMA/frompc/test2/results/results_B_815fb58f_p2.jsonl",
        "Config B Qwen pass2",
    ),
]


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFC", text)
    # collapse markdown bold/italic markers
    text = re.sub(r"\*+", "", text)
    # collapse multiple spaces
    text = re.sub(r"\s+", " ", text)
    return text


def extract_numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text)


def extract_year(text: str) -> str | None:
    m = re.search(r"\b(1\d{3}|20\d{2})\b", text)
    return m.group(1) if m else None


def fuzzy_match(answer: str, gold_answers: list[str]) -> bool:
    """
    Returns True if answer fuzzy-matches any gold answer according to rules:
    1. Exact match after normalization
    2. Substring containment (len > 3 for both directions)
    3. Number extraction match ("8 серий" vs "8")
    4. Year extraction match ("1943 год" vs "1943")
    5. Prefix match first 4 chars (inflection: "Оби" vs "Обь")
    Skips gold answers with len < 2.
    """
    ans_norm = normalize(answer)
    if not ans_norm:
        return False

    # Take the first "sentence" of a long answer for cleaner matching.
    # Many answers are paragraphs; the actual value is usually in the first sentence.
    ans_first_sentence = re.split(r"[.\n]", ans_norm)[0].strip()

    ans_numbers = extract_numbers(ans_norm)
    ans_year = extract_year(ans_norm)

    for gold in gold_answers:
        g = normalize(gold)
        if len(g) < 2:
            continue

        # 1. Exact match
        if ans_norm == g or ans_first_sentence == g:
            return True

        # 2. Substring containment (len > 3)
        if len(g) > 3 and (g in ans_norm or g in ans_first_sentence):
            return True
        if len(ans_norm) > 3 and ans_norm in g:
            return True
        if len(ans_first_sentence) > 3 and ans_first_sentence in g:
            return True

        # 3. Number extraction: "8 серий" vs "8"; "4 сезона" vs "4"
        gold_numbers = extract_numbers(g)
        if (
            len(gold_numbers) == 1
            and len(g) <= 6  # short gold like "8" or "4"
            and gold_numbers[0] in ans_numbers
        ):
            return True

        # 4. Year extraction: "в 1897 году" vs "1897-01-01t00:00:00z".
        # Only fire when gold encodes just a year (bare year or ISO date with Jan-1,
        # which signals year-level granularity in the dataset).
        # Do NOT fire when gold encodes a specific day/month.
        gold_year = extract_year(g)
        if gold_year and ans_year and gold_year == ans_year:
            month_words = (
                "январ", "феврал", "март", "апрел", "май", "мая", "июн",
                "июл", "август", "сентябр", "октябр", "ноябр", "декабр",
            )
            gold_has_specific_month = any(m in g for m in month_words)
            gold_has_day = bool(re.search(r"\b([12]?\d)\s+\w+\s+\d{4}", g))
            # ISO timestamp with non-Jan-1 date encodes a specific day (e.g. 1943-05-15)
            iso_specific = bool(re.search(r"\d{4}-(?!01-01)\d{2}-\d{2}", g))
            if not gold_has_specific_month and not gold_has_day and not iso_specific:
                return True

        # 5. Prefix match for inflection cases like "Вирджинии Вулф" / "Вирджиния Вулф".
        # For gold >= 4 chars use first 4 chars; only fire when answer is short (≤ 2 tokens).
        prefix_len = max(3, min(4, len(g)))
        if len(g) >= 4 and len(ans_norm) >= prefix_len and g[:prefix_len] == ans_norm[:prefix_len]:
            if len(ans_norm.split()) <= 2:
                return True
        if len(g) >= 4 and len(ans_first_sentence) >= prefix_len and g[:prefix_len] == ans_first_sentence[:prefix_len]:
            if len(ans_first_sentence.split()) <= 2:
                return True

        # 6. Stem match for short Russian words: drop last character and compare.
        # Handles "Оби" → "Обь", "еврейский" → "евреи" etc.
        g_tokens = g.split()
        ans_tokens = ans_norm.split()
        ans_first_tokens = ans_first_sentence.split()
        # Single-token gold ≤ 5 chars (e.g. "Обь")
        if len(g_tokens) == 1 and 3 <= len(g) <= 5:
            g_stem = g[:-1]
            for candidate_tokens in (ans_tokens, ans_first_tokens):
                if len(candidate_tokens) == 1:
                    a_tok = candidate_tokens[0]
                    if len(a_tok) >= 2 and a_tok[:-1] == g_stem:
                        return True

    return False


def process_file(path: str, label: str) -> None:
    src = Path(path)
    if not src.exists():
        print(f"  [FILE NOT FOUND] {path}\n")
        return

    records: list[dict] = []
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    total = len(records)
    original_hits = sum(1 for r in records if r.get("hit"))
    corrected_records: list[dict] = []
    corrections: list[dict] = []

    for r in records:
        rec = dict(r)
        if not r.get("hit") and r.get("answer", "UNKNOWN") != "UNKNOWN":
            if fuzzy_match(r["answer"], r.get("gold_answers", [])):
                rec["hit"] = True
                rec["hit_corrected"] = True
                corrections.append(
                    {
                        "question_id": r.get("question_id"),
                        "question": r.get("question"),
                        "answer": r["answer"],
                        "gold_answers": r.get("gold_answers"),
                    }
                )
        corrected_records.append(rec)

    corrected_hits = sum(1 for r in corrected_records if r.get("hit"))

    print(f"--- {label} ---")
    print(f"  File       : {src.name}")
    print(f"  Total Q    : {total}")
    print(f"  Original   : {original_hits}/{total} = {original_hits/total*100:.1f}%")
    print(f"  Corrected  : {corrected_hits}/{total} = {corrected_hits/total*100:.1f}%")
    print(f"  Fixed      : +{len(corrections)}")
    if corrections:
        print("  Corrections:")
        for c in corrections:
            print(f"    Q{c['question_id']}: {c['question'][:60]}")
            print(f"      answer : {c['answer'][:80]}")
            print(f"      gold   : {c['gold_answers']}")
    print()

    # Save corrected file
    out_path = src.with_name(src.stem + "_corrected.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(corrected_records, fh, ensure_ascii=False, indent=2)
    print(f"  Saved -> {out_path.name}\n")


def main() -> None:
    print("=" * 70)
    print("EVALUATION CORRECTION REPORT")
    print("=" * 70)
    print()
    for path, label in FILES:
        process_file(path, label)


if __name__ == "__main__":
    main()

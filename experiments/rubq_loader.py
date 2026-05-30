from __future__ import annotations

import os
from dataclasses import dataclass, field

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@dataclass
class RuBQSample:
    question_id: str
    question: str
    answers: list[str]              # gold answer strings (lowercase)
    paragraphs: list[str]           # linked Wikipedia paragraphs (corpus docs)
    tags: list[str] = field(default_factory=list)   # e.g. ['1-hop'], ['2-hop']


def load_rubq(
    split: str = "test",
    limit: int | None = None,
    seed: int = 42,
    max_paragraphs_per_question: int = 3,
    skip_no_answer: bool = True,
    tags_include: list[str] | None = None,
) -> list[RuBQSample]:
    """Load RuBQ 2.0 questions + linked Wikipedia paragraphs.

    Datasets used:
      d0rj/RuBQ_2.0              — questions, splits: test (2330) / dev (580)
      d0rj/RuBQ_2.0-paragraphs  — Wikipedia paragraphs, split: paragraphs (56952)

    Questions are joined with paragraphs via paragraphs_uids['all_related'].
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    print("Loading RuBQ 2.0 questions...")
    q_ds = load_dataset("d0rj/RuBQ_2.0", split=split)

    print("Loading RuBQ 2.0 paragraphs...")
    p_ds = load_dataset("d0rj/RuBQ_2.0-paragraphs", split="paragraphs")

    # Build uid → paragraph text lookup
    uid_to_text: dict[int, str] = {row["uid"]: row["text"] for row in p_ds}

    samples: list[RuBQSample] = []
    for row in q_ds:
        question = row.get("question_text", "")
        if not question:
            continue

        # Gold answers from answer_text (primary) and answers list (fallback)
        answer_text = row.get("answer_text", "")
        answers_list = row.get("answers", []) or []
        gold: list[str] = []
        if answer_text:
            gold.append(answer_text.strip().lower())
        for a in answers_list:
            if isinstance(a, dict):
                label = a.get("label", "")
                if label and label.lower() not in gold:
                    gold.append(label.strip().lower())

        if not gold:
            continue

        # Linked paragraphs
        para_uids_raw = row.get("paragraphs_uids", {}) or {}
        all_related: list[int] = para_uids_raw.get("all_related", []) or []
        paragraphs = [
            uid_to_text[uid]
            for uid in all_related[:max_paragraphs_per_question]
            if uid in uid_to_text
        ]

        tags = row.get("tags", []) or []
        if skip_no_answer and "no-answer" in tags:
            continue
        if skip_no_answer and not paragraphs:
            continue
        if tags_include and not any(t in tags for t in tags_include):
            continue

        samples.append(RuBQSample(
            question_id=str(row.get("uid", "")),
            question=question,
            answers=gold,
            paragraphs=paragraphs,
            tags=tags,
        ))

    if limit is not None and limit < len(samples):
        import random
        rng = random.Random(seed)
        samples = rng.sample(samples, limit)

    return samples


def hits_at_1(answer: str, gold_answers: list[str]) -> bool:
    """Bidirectional substring match (case-insensitive).

    Matches if:
    - any gold answer is a substring of the model answer, OR
    - the model answer is a substring of any gold answer (handles short answers / morphology)

    Excludes trivial matches: single chars or 'unknown'.
    """
    if not answer or answer.upper() == "UNKNOWN":
        return False
    answer_l = answer.lower().strip()
    for g in gold_answers:
        g_l = g.lower().strip()
        if not g_l or len(g_l) < 2:
            continue
        if g_l in answer_l or answer_l in g_l:
            return True
    return False

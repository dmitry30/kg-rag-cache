from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .anonymizer import Anonymizer
from .knowledge_graph import KnowledgeGraph
from .knowledge_promoter import KnowledgePromoter
from .llm_client import BaseLLMClient
from .models import Triple
from .traversal import get_traversal_triples
from .triple_extractor import TripleExtractor
from .vector_store import VectorStore

_ANSWER_PROMPT = """\
Факты:
{context}

Вопрос: {query}

Найди ответ на вопрос среди фактов выше. Используй ТОЛЬКО эти факты.
Если ни один факт не содержит ответа — выведи ровно одно слово: UNKNOWN
Отвечай на русском языке одной короткой фразой.
Ответ:"""

_UNKNOWN = "UNKNOWN"


@dataclass
class QueryResult:
    question: str
    answer: str
    level: str          # "L1_KG", "L2_VECTOR", "L3_WEB", "MISS"
    context_triples: list[Triple] = field(default_factory=list)
    context_docs: list[str] = field(default_factory=list)
    kg_stats_before: dict = field(default_factory=dict)
    kg_stats_after: dict = field(default_factory=dict)
    anon_mapping: dict = field(default_factory=dict)
    # Per-stage timing in seconds
    timing: dict[str, float] = field(default_factory=dict)


class Pipeline:
    """L1 → L2 cascade with knowledge promotion.

    Configs:
      A — LLM only (no KG, no vector store)
      B — L1 (KG) + L2 (vector store)
      C — L1 + L2 + L3 (web, not implemented yet — placeholder)
      D — L2 only (pure RAG, no KG) — baseline for comparison
      E — L1 only (KG only, no L2 fallback)
      B'— B without anonymization (diagnostic)
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        vector_store: VectorStore,
        llm: BaseLLMClient,
        extractor: TripleExtractor,
        config: str = "B",
        anon_mode: str = "hard",
        ner_backend: str = "none",
        confidence_threshold: float = 0.6,
        top_k_docs: int = 3,
        traversal: str = "bfs",
        traversal_depth: int = 2,
    ) -> None:
        self._kg = kg
        self._vs = vector_store
        self._llm = llm
        self._promoter = KnowledgePromoter(kg, extractor, confidence_threshold)
        self._top_k_docs = top_k_docs
        self._traversal = traversal
        self._traversal_depth = traversal_depth
        self._confidence_threshold = confidence_threshold
        self._config = config
        self._anon_mode = anon_mode if config != "B'" else "none"
        self._ner_backend = ner_backend

        # Coverage tracking: how many questions each level answered
        self._coverage: dict[str, int] = {"L1_KG": 0, "L2_VECTOR": 0, "L3_WEB": 0, "MISS": 0}
        self._total_queries = 0

    def query(self, question: str) -> QueryResult:
        self._total_queries += 1
        kg_before = self._kg.stats()
        timing: dict[str, float] = {}

        # Config A: LLM only
        if self._config == "A":
            t0 = time.monotonic()
            answer = self._llm.complete(question)
            timing["llm"] = round(time.monotonic() - t0, 3)
            self._coverage["L1_KG"] += 1
            return QueryResult(question=question, answer=answer, level="L1_KG",
                               kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
                               timing=timing)

        # Config D: pure RAG (no KG)
        if self._config == "D":
            return self._query_l2_only(question, kg_before)

        # Configs B, B', C, E: KG is primary
        use_l2 = self._config not in ("E",)
        return self._query_cascade(question, kg_before, use_l2=use_l2)

    def _has_unknown_entity_in_query(self, question: str) -> bool:
        """Returns True if question contains quoted named entities absent from KG.

        When the question asks about «Сила судьбы» and that entity is not yet in
        the KG, BFS will answer via the nearest known chain (e.g. Верди→Травиата→
        Ла Фениче) which is semantically wrong.  Skipping L1 in this case forces
        L2 retrieval, which may bring in the missing entity.
        """
        quoted = re.findall(r'«([^»]+)»|"([^"]+)"', question)
        quoted_texts = [t for group in quoted for t in group if t.strip()]
        if not quoted_texts:
            return False
        known = {e.lower() for e in self._kg.entities()}
        for text in quoted_texts:
            text_l = text.strip().lower()
            if text_l and not any(text_l in k or k in text_l for k in known):
                return True
        return False

    def _query_cascade(
        self, question: str, kg_before: dict, use_l2: bool
    ) -> QueryResult:
        timing: dict[str, float] = {}

        # ── L1: KG lookup via traversal strategy ─────────────────────
        t0 = time.monotonic()
        kg_triples = get_traversal_triples(
            self._kg, question,
            strategy=self._traversal,
            llm=self._llm if self._traversal == "llm" else None,
            depth=self._traversal_depth,
            confidence_threshold=self._confidence_threshold,
        )
        timing["l1_lookup"] = round(time.monotonic() - t0, 3)

        # Skip L1 answer if the question mentions a quoted entity not yet in KG:
        # BFS would otherwise follow the nearest chain for a known entity, giving
        # a semantically plausible but factually wrong answer.
        l1_blocked = self._has_unknown_entity_in_query(question)

        if kg_triples and not l1_blocked:
            t0 = time.monotonic()
            answer, anon_map = self._answer_with_context(
                question, triples=kg_triples, docs=[]
            )
            timing["llm"] = round(time.monotonic() - t0, 3)
            if answer != _UNKNOWN:
                self._coverage["L1_KG"] += 1
                return QueryResult(
                    question=question, answer=answer, level="L1_KG",
                    context_triples=kg_triples, anon_mapping=anon_map,
                    kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
                    timing=timing,
                )

        if not use_l2:
            self._coverage["MISS"] += 1
            return QueryResult(question=question, answer=_UNKNOWN, level="MISS",
                               kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
                               timing=timing)

        # ── L2: vector store ─────────────────────────────────────────
        return self._query_l2(question, kg_before, initial_triples=kg_triples, timing=timing)

    def _query_l2(
        self,
        question: str,
        kg_before: dict,
        initial_triples: list[Triple],
        timing: dict[str, float] | None = None,
    ) -> QueryResult:
        timing = timing or {}

        t0 = time.monotonic()
        docs = self._vs.search(question, n_results=self._top_k_docs)
        timing["l2_search"] = round(time.monotonic() - t0, 3)

        if not docs:
            self._coverage["MISS"] += 1
            return QueryResult(question=question, answer=_UNKNOWN, level="MISS",
                               kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
                               timing=timing)

        t0 = time.monotonic()
        self._promoter.promote(docs, source="l2_vector")
        self._promoter.promote_for_question(docs, question, source="l2_qa")
        timing["promotion"] = round(time.monotonic() - t0, 3)

        kg_triples = self._kg.triples_for_query(question)
        all_triples = list({t for t in (initial_triples + kg_triples)})

        t0 = time.monotonic()
        answer, anon_map = self._answer_with_context(question, triples=all_triples, docs=docs)
        timing["llm"] = round(time.monotonic() - t0, 3)

        level = "L2_VECTOR" if answer != _UNKNOWN else "MISS"
        self._coverage[level] += 1

        # Store Q&A as KG triple so L1 can answer the same question next time
        if answer != _UNKNOWN:
            t0 = time.monotonic()
            self._promoter.promote_from_qa(question, answer, source="qa_pair")
            timing["qa_promote"] = round(time.monotonic() - t0, 3)

        return QueryResult(
            question=question, answer=answer, level=level,
            context_triples=all_triples, context_docs=docs,
            anon_mapping=anon_map,
            kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
            timing=timing,
        )

    def _query_l2_only(self, question: str, kg_before: dict) -> QueryResult:
        """Config D: pure RAG — vector store only, no KG."""
        timing: dict[str, float] = {}

        t0 = time.monotonic()
        docs = self._vs.search(question, n_results=self._top_k_docs)
        timing["l2_search"] = round(time.monotonic() - t0, 3)

        if not docs:
            self._coverage["MISS"] += 1
            return QueryResult(question=question, answer=_UNKNOWN, level="MISS",
                               kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
                               timing=timing)

        t0 = time.monotonic()
        answer, anon_map = self._answer_with_context(question, triples=[], docs=docs)
        timing["llm"] = round(time.monotonic() - t0, 3)

        level = "L2_VECTOR" if answer != _UNKNOWN else "MISS"
        self._coverage[level] += 1

        if answer != _UNKNOWN:
            t0 = time.monotonic()
            self._promoter.promote_from_qa(question, answer, source="qa_pair")
            timing["qa_promote"] = round(time.monotonic() - t0, 3)

        return QueryResult(
            question=question, answer=answer, level=level,
            context_docs=docs, anon_mapping=anon_map,
            kg_stats_before=kg_before, kg_stats_after=self._kg.stats(),
            timing=timing,
        )

    def _answer_with_context(
        self,
        question: str,
        triples: list[Triple],
        docs: list[str],
    ) -> tuple[str, dict]:
        entity_labels = self._kg.entity_labels()
        anon = Anonymizer(entity_labels, mode=self._anon_mode, ner_backend=self._ner_backend)

        # Build context lines
        context_parts: list[str] = []
        for t in triples:
            line = f"{t.subject} — {t.relation} — {t.object}"
            context_parts.append(anon.anonymize(line))
        for doc in docs:
            context_parts.append(anon.anonymize_text(doc))

        if not context_parts:
            return _UNKNOWN, {}

        context = "\n".join(context_parts)
        anon_question = anon.anonymize(question)
        prompt = _ANSWER_PROMPT.format(context=context, query=anon_question)

        raw = self._llm.complete(prompt)
        # Strip common answer prefixes added by some models (e.g. "Ответ: X")
        stripped = raw.strip()
        for prefix in ("Ответ:", "Answer:", "ответ:"):
            if stripped.lower().startswith(prefix.lower()):
                stripped = stripped[len(prefix):].strip()
                break
        answer = anon.deanonymize(stripped)

        if "UNKNOWN" in answer.upper() and len(answer.split()) <= 3:
            return _UNKNOWN, anon.mapping

        return answer, anon.mapping

    def coverage_stats(self) -> dict:
        return {
            "total": self._total_queries,
            "by_level": dict(self._coverage),
            "l1_rate": self._coverage["L1_KG"] / max(1, self._total_queries),
        }

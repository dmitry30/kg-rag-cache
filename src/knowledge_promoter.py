from __future__ import annotations

import hashlib

from .knowledge_graph import KnowledgeGraph
from .triple_extractor import TripleExtractor


class KnowledgePromoter:
    """Extracts triples from documents and promotes them to the KG.

    Skips documents already processed (MD5 cache).
    Applies confidence threshold: triples below threshold are discarded.
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        extractor: TripleExtractor,
        confidence_threshold: float = 0.6,
    ) -> None:
        self._kg = kg
        self._extractor = extractor
        self._confidence_threshold = confidence_threshold
        self._processed: set[str] = set()

    def promote(self, documents: list[str], source: str = "l2_vector") -> int:
        """Extract triples from documents and add to KG. Returns count of new triples."""
        added = 0
        for doc in documents:
            doc_hash = hashlib.md5(doc.encode()).hexdigest()
            if doc_hash in self._processed:
                continue
            self._processed.add(doc_hash)

            triples = self._extractor.extract(doc)
            for triple in triples:
                if triple.confidence >= self._confidence_threshold:
                    ok = self._kg.add_provisional(
                        triple,
                        source=source,
                        confidence_threshold=self._confidence_threshold,
                    )
                    if ok:
                        added += 1
        return added

    def promote_for_question(
        self,
        documents: list[str],
        question: str,
        source: str = "l2_vector_qa",
    ) -> int:
        """Question-aware extraction: focus on triples that answer the question.

        Uses a different cache key (includes question) so the same document
        can be re-processed with a different question focus.
        """
        added = 0
        for doc in documents:
            cache_key = hashlib.md5(f"{question}|||{doc}".encode()).hexdigest()
            if cache_key in self._processed:
                continue
            self._processed.add(cache_key)

            triples = self._extractor.extract_for_question(doc, question)
            for triple in triples:
                if triple.confidence >= self._confidence_threshold:
                    ok = self._kg.add_provisional(
                        triple,
                        source=source,
                        confidence_threshold=self._confidence_threshold,
                    )
                    if ok:
                        added += 1
        return added

    def promote_from_qa(self, question: str, answer: str, source: str = "qa_pair") -> int:
        """Create triples directly from a Q&A pair and add to KG.

        More reliable than paragraph extraction: the triple is guaranteed to be
        relevant to the question. Used after a successful L2 answer so that
        subsequent L1 lookups can find the same fact without re-running L2.
        """
        qa_hash = hashlib.md5(f"{question}|{answer}".encode()).hexdigest()
        if qa_hash in self._processed:
            return 0
        self._processed.add(qa_hash)

        triples = self._extractor.extract_from_qa(question, answer)
        added = 0
        for triple in triples:
            ok = self._kg.add_provisional(
                triple,
                source=source,
                confidence_threshold=self._confidence_threshold,
            )
            if ok:
                added += 1
        return added

    def reset_cache(self) -> None:
        self._processed.clear()

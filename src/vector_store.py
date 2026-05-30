from __future__ import annotations

import hashlib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

_EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"
_RRF_K = 60


class VectorStore:
    """ChromaDB + BM25 hybrid search with RRF fusion.

    Multilingual embedding model supports Russian and English.
    BM25 handles exact keyword matches; embeddings handle semantic similarity.
    RRF combines both rankings.
    """

    def __init__(
        self,
        persist_dir: str | Path = "./chroma_db",
        collection: str = "v2_store",
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=_EMBEDDING_MODEL
        )
        self._col = self._client.get_or_create_collection(collection, embedding_function=ef)

    def add_documents(
        self,
        documents: list[str],
        metadatas: list[dict] | None = None,
    ) -> int:
        """Add documents, skip duplicates. Returns count of newly added docs."""
        ids = [hashlib.md5(d.encode()).hexdigest() for d in documents]
        existing = set(self._col.get(ids=ids)["ids"])
        new = [
            (i, d, m)
            for i, d, m in zip(ids, documents, metadatas or [{}] * len(documents))
            if i not in existing
        ]
        if not new:
            return 0
        ids_, docs_, metas_ = zip(*new)
        metas_clean = [m if m else {"source": "unknown"} for m in metas_]
        self._col.add(ids=list(ids_), documents=list(docs_), metadatas=metas_clean)
        return len(new)

    def search(self, query: str, n_results: int = 5) -> list[str]:
        """Hybrid BM25 + embedding search with RRF fusion."""
        if self._col.count() == 0:
            return []

        total = self._col.count()
        n = min(n_results, total)

        stored = self._col.get(include=["documents"])
        all_ids: list[str] = stored["ids"]
        all_docs: list[str] = stored["documents"]

        tokenized = [doc.lower().split() for doc in all_docs]
        bm25 = BM25Okapi(tokenized)
        bm25_scores = bm25.get_scores(query.lower().split())
        bm25_order = sorted(range(total), key=lambda i: bm25_scores[i], reverse=True)
        bm25_rank: dict[str, int] = {all_ids[i]: pos for pos, i in enumerate(bm25_order)}

        embed_res = self._col.query(query_texts=[query], n_results=total)
        embed_ids: list[str] = embed_res["ids"][0]
        embed_rank: dict[str, int] = {doc_id: pos for pos, doc_id in enumerate(embed_ids)}

        rrf: dict[str, float] = {
            doc_id: (
                1.0 / (_RRF_K + bm25_rank.get(doc_id, total))
                + 1.0 / (_RRF_K + embed_rank.get(doc_id, total))
            )
            for doc_id in all_ids
        }

        top_ids = sorted(rrf, key=rrf.__getitem__, reverse=True)[:n]
        id_to_doc = dict(zip(all_ids, all_docs))
        return [id_to_doc[doc_id] for doc_id in top_ids]

    def count(self) -> int:
        return self._col.count()

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .models import Triple

if TYPE_CHECKING:
    from .knowledge_graph import KnowledgeGraph
    from .llm_client import BaseLLMClient

_LLM_NAV_PROMPT = """\
Вопрос: {question}

Уже известные факты:
{known_facts}

Кандидаты для дальнейшего исследования:
{candidates}

Какой из кандидатов наиболее полезен для ответа на вопрос?
Ответь ТОЛЬКО именем одного кандидата из списка, без объяснений.
Кандидат:"""


def find_seed_entities(kg: "KnowledgeGraph", query: str) -> list[str]:
    """Find KG entity names that appear in the query (case-insensitive)."""
    query_l = query.lower()
    seeds = []
    for node in kg.entities():
        if len(node) >= 2 and node in query_l:
            seeds.append(node)
    return seeds


def bfs(
    kg: "KnowledgeGraph",
    query: str,
    depth: int = 2,
    confidence_threshold: float = 0.0,
    max_triples: int = 30,
) -> list[Triple]:
    """Breadth-first expansion from query-matched seed entities.

    Visits all neighbors up to `depth` hops from seeds.
    Edges with confidence < confidence_threshold are skipped.

    Args:
        kg: KnowledgeGraph to traverse.
        query: The user question (used to find seed entities).
        depth: Maximum hops from seed entities.
        confidence_threshold: Skip edges below this confidence.
        max_triples: Safety cap on result size.

    Returns:
        List of triples collected along the traversal.
    """
    seeds = find_seed_entities(kg, query)
    if not seeds:
        return kg.triples_for_query(query)

    graph = kg._graph
    visited_nodes: set[str] = set(seeds)
    frontier: set[str] = set(seeds)
    collected: list[Triple] = []

    for _ in range(depth):
        next_frontier: set[str] = set()
        for node in frontier:
            # Outgoing edges
            for _, nbr, data in graph.out_edges(node, data=True):
                if data.get("confidence", 1.0) < confidence_threshold:
                    continue
                s_label = graph.nodes[node].get("label", node)
                o_label = graph.nodes[nbr].get("label", nbr)
                collected.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                    confidence=data.get("confidence", 1.0),
                ))
                if nbr not in visited_nodes:
                    next_frontier.add(nbr)
                    visited_nodes.add(nbr)
            # Incoming edges (bidirectional)
            for src, _, data in graph.in_edges(node, data=True):
                if data.get("confidence", 1.0) < confidence_threshold:
                    continue
                s_label = graph.nodes[src].get("label", src)
                o_label = graph.nodes[node].get("label", node)
                collected.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                    confidence=data.get("confidence", 1.0),
                ))
                if src not in visited_nodes:
                    next_frontier.add(src)
                    visited_nodes.add(src)

        frontier = next_frontier
        if len(collected) >= max_triples:
            break

    # Deduplicate while preserving order
    seen: set[tuple] = set()
    result: list[Triple] = []
    for t in collected:
        key = (t.subject.lower(), t.relation.lower(), t.object.lower())
        if key not in seen:
            seen.add(key)
            result.append(t)

    return result[:max_triples]


def llm_guided(
    kg: "KnowledgeGraph",
    query: str,
    llm: "BaseLLMClient",
    depth: int = 2,
    top_k_candidates: int = 5,
    confidence_threshold: float = 0.0,
    max_triples: int = 30,
) -> list[Triple]:
    """LLM-guided graph traversal (lightweight Think-on-Graph).

    At each hop the LLM picks ONE most relevant neighbor entity to explore.
    Cost: 1 LLM call per hop (depth LLM calls + 1 for the final answer).

    Compared to full ToG (13–19 LLM calls): much cheaper, suitable for 7B models.
    The trade-off is that we explore only the single most promising path instead
    of a beam, which may miss some multi-hop reasoning paths.

    Args:
        kg: KnowledgeGraph to traverse.
        query: The user question.
        llm: LLM client used to score candidates.
        depth: Maximum hops from seed entities.
        top_k_candidates: How many candidate entities to show the LLM per step.
        confidence_threshold: Skip edges below this confidence.
        max_triples: Safety cap on result size.

    Returns:
        List of triples collected along the traversal.
    """
    seeds = find_seed_entities(kg, query)
    if not seeds:
        # Fall back to BFS if no seeds found
        return bfs(kg, query, depth=depth, confidence_threshold=confidence_threshold,
                   max_triples=max_triples)

    graph = kg._graph
    frontier: set[str] = set(seeds)
    visited_nodes: set[str] = set(seeds)
    collected: list[Triple] = []

    for hop in range(depth):
        # Gather all candidate triples from current frontier
        candidates: list[Triple] = []
        for node in frontier:
            for _, nbr, data in graph.out_edges(node, data=True):
                if data.get("confidence", 1.0) < confidence_threshold:
                    continue
                s_label = graph.nodes[node].get("label", node)
                o_label = graph.nodes[nbr].get("label", nbr)
                candidates.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                    confidence=data.get("confidence", 1.0),
                ))

        if not candidates:
            break

        # Add all candidates to collected
        collected.extend(candidates)

        if hop == depth - 1:
            break  # Last hop: no need to ask LLM for next step

        # Ask LLM which entity to explore next
        unique_objects = list({t.object for t in candidates
                               if t.object.lower() not in visited_nodes})[:top_k_candidates]
        if not unique_objects:
            break

        known_facts_str = "\n".join(f"- {t}" for t in collected[:10])
        candidates_str = "\n".join(f"- {e}" for e in unique_objects)
        prompt = _LLM_NAV_PROMPT.format(
            question=query,
            known_facts=known_facts_str or "(нет)",
            candidates=candidates_str,
        )

        try:
            chosen_raw = llm.complete(prompt).strip()
            # Match chosen entity against candidates (flexible)
            chosen = _match_candidate(chosen_raw, unique_objects)
        except Exception:
            chosen = unique_objects[0]  # fallback: take first candidate

        if chosen:
            # Normalize to internal node name
            chosen_node = chosen.strip().lower()
            if chosen_node not in visited_nodes:
                frontier = {chosen_node}
                visited_nodes.add(chosen_node)
        else:
            break

    # Deduplicate
    seen: set[tuple] = set()
    result: list[Triple] = []
    for t in collected:
        key = (t.subject.lower(), t.relation.lower(), t.object.lower())
        if key not in seen:
            seen.add(key)
            result.append(t)

    return result[:max_triples]


def _match_candidate(raw: str, candidates: list[str]) -> str | None:
    """Find best matching candidate for LLM's free-text response."""
    raw_l = raw.lower().strip()
    # Exact match
    for c in candidates:
        if c.lower() == raw_l:
            return c
    # Substring match (LLM may add punctuation or extra words)
    for c in candidates:
        if c.lower() in raw_l or raw_l in c.lower():
            return c
    return None


def get_traversal_triples(
    kg: "KnowledgeGraph",
    query: str,
    strategy: str = "bfs",
    llm: "BaseLLMClient | None" = None,
    depth: int = 2,
    confidence_threshold: float = 0.0,
) -> list[Triple]:
    """Dispatch to the right traversal strategy.

    strategy options:
      'none'  — simple entity matching in query (original flat lookup)
      'bfs'   — breadth-first expansion to `depth` hops
      'llm'   — LLM-guided traversal (requires llm argument)
    """
    if strategy == "none":
        return kg.triples_for_query(query)
    if strategy == "bfs":
        return bfs(kg, query, depth=depth, confidence_threshold=confidence_threshold)
    if strategy == "llm":
        if llm is None:
            raise ValueError("llm argument required for strategy='llm'")
        return llm_guided(kg, query, llm=llm, depth=depth,
                          confidence_threshold=confidence_threshold)
    raise ValueError(f"Unknown traversal strategy: {strategy!r}. Use 'none', 'bfs', or 'llm'.")

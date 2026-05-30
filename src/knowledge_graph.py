from __future__ import annotations

import re
from datetime import datetime
from typing import Iterator

import networkx as nx

from .models import EdgeLayer, Triple


class KnowledgeGraph:
    """Three-level knowledge graph: confirmed and provisional edges.

    New in v2:
    - Conflict detection: if new triple conflicts with existing (same subject+relation,
      different object), it is NOT auto-promoted — stored as provisional instead.
    - Timestamp and source on every edge.
    - Confidence threshold for promotion.
    """

    def __init__(self) -> None:
        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()

    # ------------------------------------------------------------------
    # Node operations
    # ------------------------------------------------------------------

    def add_entity(self, name: str, **attrs: object) -> None:
        normalized = name.strip().lower()
        self._graph.add_node(normalized, label=name, **attrs)

    def has_entity(self, name: str) -> bool:
        return name.strip().lower() in self._graph

    def entities(self) -> list[str]:
        return list(self._graph.nodes())

    def entity_labels(self) -> list[str]:
        """Return display labels (original casing) for all entities."""
        return [
            self._graph.nodes[n].get("label", n)
            for n in self._graph.nodes()
        ]

    # ------------------------------------------------------------------
    # Entity resolution (coreference)
    # ------------------------------------------------------------------

    def resolve_entity(self, name: str) -> str:
        """Normalize name to a canonical entity already in the graph.

        "Сбербанк России" → "Сбербанк"
        "ПАО Ростелеком"  → "Ростелеком"
        """
        name_l = name.strip().lower()
        best_label: str | None = None
        best_len = 0
        for node in self._graph.nodes():
            if len(node) < 2 or node == name_l:
                continue
            pattern = r'(?:^|[^а-яёa-z\d])' + re.escape(node) + r'(?:$|[^а-яёa-z\d])'
            if re.search(pattern, name_l) and len(node) > best_len:
                best_label = self._graph.nodes[node].get("label", node)
                best_len = len(node)
        return best_label if best_label else name

    # ------------------------------------------------------------------
    # Edge operations
    # ------------------------------------------------------------------

    def add_confirmed(self, triple: Triple, source: str = "manual") -> None:
        """Add a confirmed (ground-truth) fact. Skips duplicates."""
        subj = self.resolve_entity(triple.subject)
        obj = self.resolve_entity(triple.object)
        s, r, o = subj.strip().lower(), triple.relation, obj.strip().lower()
        self._ensure_nodes(s, o, subj_label=subj, obj_label=obj)

        if self._find_edge(s, o, r, EdgeLayer.CONFIRMED):
            return

        self._graph.add_edge(s, o, **{
            "layer": EdgeLayer.CONFIRMED,
            "relation": r,
            "confidence": 1.0,
            "verification_count": 0,
            "conflict_count": 0,
            "created_at": datetime.now().isoformat(),
            "source": source,
        })

    def add_provisional(
        self,
        triple: Triple,
        source: str = "llm_extraction",
        confidence_threshold: float = 0.5,
    ) -> bool:
        """Add a provisional (extracted) fact.

        Returns True if added, False if skipped (low confidence or conflict).

        Conflict rule: if confirmed edge with same (subject, relation) but
        different object exists → do not promote, return False.
        """
        if triple.confidence < confidence_threshold:
            return False

        subj = self.resolve_entity(triple.subject)
        obj = self.resolve_entity(triple.object)
        s, r, o = subj.strip().lower(), triple.relation, obj.strip().lower()
        self._ensure_nodes(s, o, subj_label=subj, obj_label=obj)

        # Conflict check: confirmed edge with same (s, r) but different o
        for _, nbr, data in self._graph.out_edges(s, data=True):
            if (
                data.get("layer") == EdgeLayer.CONFIRMED
                and data.get("relation") == r
                and nbr != o
            ):
                return False  # conflict with confirmed fact

        # Dedup: update if provisional with same (s, r, o) exists
        existing = self._find_edge(s, o, r, EdgeLayer.PROVISIONAL)
        if existing is not None:
            existing["confidence"] = (existing["confidence"] + triple.confidence) / 2
            existing["verification_count"] = existing.get("verification_count", 0) + 1
            return True

        self._graph.add_edge(s, o, **{
            "layer": EdgeLayer.PROVISIONAL,
            "relation": r,
            "confidence": triple.confidence,
            "verification_count": 0,
            "conflict_count": 0,
            "created_at": datetime.now().isoformat(),
            "source": source,
        })
        return True

    def _find_edge(
        self, s: str, o: str, relation: str, layer: EdgeLayer
    ) -> dict | None:
        if not self._graph.has_edge(s, o):
            return None
        for data in self._graph[s][o].values():
            if data.get("layer") == layer and data.get("relation") == relation:
                return data
        return None

    def _ensure_nodes(
        self, s: str, o: str, subj_label: str = "", obj_label: str = ""
    ) -> None:
        if not self._graph.has_node(s):
            self._graph.add_node(s, label=subj_label or s)
        if not self._graph.has_node(o):
            self._graph.add_node(o, label=obj_label or o)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def triples_for_query(self, query: str, include_provisional: bool = True) -> list[Triple]:
        """Return triples where subject or object appears in query.

        include_provisional=True (default): returns confirmed + provisional triples.
        Confirmed triples are listed first.
        """
        query_l = query.lower()
        confirmed: list[Triple] = []
        provisional: list[Triple] = []

        for s, o, data in self._graph.edges(data=True):
            layer = data.get("layer")
            if layer == EdgeLayer.CONFIRMED:
                target = confirmed
            elif layer == EdgeLayer.PROVISIONAL and include_provisional:
                target = provisional
            else:
                continue

            s_label = self._graph.nodes[s].get("label", s)
            o_label = self._graph.nodes[o].get("label", o)
            if s.lower() in query_l or o.lower() in query_l:
                target.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                    confidence=data.get("confidence", 1.0),
                ))

        return confirmed + provisional

    def confirmed_triples(self) -> list[Triple]:
        result = []
        for s, o, data in self._graph.edges(data=True):
            if data.get("layer") == EdgeLayer.CONFIRMED:
                s_label = self._graph.nodes[s].get("label", s)
                o_label = self._graph.nodes[o].get("label", o)
                result.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                    confidence=data.get("confidence", 1.0),
                ))
        return result

    # ------------------------------------------------------------------
    # Graduation: provisional → confirmed
    # ------------------------------------------------------------------

    def graduate(self, theta: float = 0.8, n_min: int = 2) -> list[Triple]:
        """Promote provisional edges meeting criteria to confirmed."""
        promoted = []
        for s, o, data in list(self._graph.edges(data=True)):
            if (
                data.get("layer") == EdgeLayer.PROVISIONAL
                and data.get("confidence", 0) >= theta
                and data.get("verification_count", 0) >= n_min
            ):
                data["layer"] = EdgeLayer.CONFIRMED
                data["confidence"] = 1.0
                s_label = self._graph.nodes[s].get("label", s)
                o_label = self._graph.nodes[o].get("label", o)
                promoted.append(Triple(
                    subject=s_label,
                    relation=data["relation"],
                    object=o_label,
                ))
        return promoted

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        confirmed = sum(
            1 for _, _, d in self._graph.edges(data=True)
            if d.get("layer") == EdgeLayer.CONFIRMED
        )
        provisional = sum(
            1 for _, _, d in self._graph.edges(data=True)
            if d.get("layer") == EdgeLayer.PROVISIONAL
        )
        return {
            "nodes": self._graph.number_of_nodes(),
            "confirmed_edges": confirmed,
            "provisional_edges": provisional,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: "Path") -> None:
        import json
        from pathlib import Path as _Path
        data = nx.node_link_data(self._graph)
        for link in data.get("links", []):
            if "layer" in link and hasattr(link["layer"], "value"):
                link["layer"] = link["layer"].value
        _Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def load(self, path: "Path") -> None:
        import json
        from pathlib import Path as _Path
        data = json.loads(_Path(path).read_text(encoding="utf-8"))
        for link in data.get("links", []):
            if "layer" in link and isinstance(link["layer"], str):
                try:
                    link["layer"] = EdgeLayer(link["layer"])
                except ValueError:
                    pass
        self._graph = nx.node_link_graph(data, directed=True, multigraph=True)

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"KnowledgeGraph(nodes={s['nodes']}, "
            f"confirmed={s['confirmed_edges']}, "
            f"provisional={s['provisional_edges']})"
        )

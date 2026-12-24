from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


class NodeType(str, Enum):
    TASK = "task"
    REASON = "reason"
    MEMORY = "memory"


class EdgeType(str, Enum):
    DECOMPOSE = "e_decompose"
    TRIGGER = "e_trigger"
    DEPEND = "e_depend"
    RETRIEVE = "e_retrieve"
    GROUND = "e_ground"
    RELATE = "e_relate"


@dataclass
class GraphNode:
    node_id: str
    node_type: NodeType
    content: str
    embedding: np.ndarray
    layer: int
    agent_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "type": self.node_type.value,
            "layer": self.layer,
            "agent_id": self.agent_id,
            "content": self.content[:280],
            "metadata": {
                k: v
                for k, v in self.metadata.items()
                if isinstance(v, (str, int, float, bool, list, dict))
            },
        }


@dataclass
class GraphEdge:
    src: str
    dst: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "type": self.edge_type.value,
            "weight": round(float(self.weight), 4),
            "metadata": self.metadata,
        }


@dataclass
class HyperEdge:

    hyperedge_id: str
    member_ids: List[str]
    involved_objects: List[str]
    description: str
    embedding: np.ndarray
    provenance_agents: List[str] = field(default_factory=list)
    confidence: float = 1.0
    version: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.hyperedge_id,
            "member_ids": list(self.member_ids),
            "involved_objects": list(self.involved_objects),
            "description": self.description[:300],
            "provenance_agents": list(self.provenance_agents),
            "confidence": round(float(self.confidence), 4),
            "version": self.version,
        }


class HeterogeneousGraph:

    def __init__(self) -> None:
        self._nx = nx.MultiDiGraph()
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self.hyperedges: Dict[str, HyperEdge] = {}

    def add_node(self, node: GraphNode) -> str:
        self.nodes[node.node_id] = node
        self._nx.add_node(
            node.node_id,
            node_type=node.node_type.value,
            layer=node.layer,
            agent_id=node.agent_id,
        )
        return node.node_id

    def add_edge(
        self,
        src: str,
        dst: str,
        edge_type: EdgeType,
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphEdge:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"Cannot add edge ({src} -> {dst}): missing node(s).")
        edge = GraphEdge(
            src=src,
            dst=dst,
            edge_type=edge_type,
            weight=weight,
            metadata=metadata or {},
        )
        self.edges.append(edge)
        self._nx.add_edge(src, dst, key=edge_type.value, edge_type=edge_type.value, weight=weight)
        return edge

    def upsert_hyperedge(self, hyperedge: HyperEdge) -> str:
        self.hyperedges[hyperedge.hyperedge_id] = hyperedge
        return hyperedge.hyperedge_id

    def remove_hyperedge(self, hyperedge_id: str) -> None:
        self.hyperedges.pop(hyperedge_id, None)

    def get_nodes_by_type(self, node_type: NodeType) -> List[GraphNode]:
        return [n for n in self.nodes.values() if n.node_type == node_type]

    def get_incoming_edges(
        self, node_id: str, edge_types: Optional[Tuple[EdgeType, ...]] = None
    ) -> List[GraphEdge]:
        res = [e for e in self.edges if e.dst == node_id]
        if edge_types is not None:
            allowed = set(edge_types)
            res = [e for e in res if e.edge_type in allowed]
        return res

    def get_outgoing_edges(
        self, node_id: str, edge_types: Optional[Tuple[EdgeType, ...]] = None
    ) -> List[GraphEdge]:
        res = [e for e in self.edges if e.src == node_id]
        if edge_types is not None:
            allowed = set(edge_types)
            res = [e for e in res if e.edge_type in allowed]
        return res

    def get_incident_hyperedges(self, node_id: str) -> List[HyperEdge]:
        return [he for he in self.hyperedges.values() if node_id in he.member_ids]

    def stats(self) -> Dict[str, Any]:
        node_counts = {t.value: 0 for t in NodeType}
        for n in self.nodes.values():
            node_counts[n.node_type.value] += 1
        edge_counts = {e.value: 0 for e in EdgeType}
        for edge in self.edges:
            edge_counts[edge.edge_type.value] += 1
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "total_hyperedges": len(self.hyperedges),
            "nodes_by_type": node_counts,
            "edges_by_type": edge_counts,
        }

    def export_visualization(self) -> Dict[str, Any]:
        return {
            "stats": self.stats(),
            "nodes": [n.to_summary_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "hyperedges": [he.to_dict() for he in self.hyperedges.values()],
        }

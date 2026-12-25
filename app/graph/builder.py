import json
from typing import Dict, List, Optional
import networkx as nx
from app.db.redis_client import get_redis_client

GRAPH_TTL = 86400  # 24 hours


def build_graph(extracted: Dict) -> nx.DiGraph:
    """Create a directed graph from extracted entities and relationships."""
    G = nx.DiGraph()

    for entity in extracted.get("entities", []):
        G.add_node(
            entity["id"],
            name=entity.get("name", ""),
            type=entity.get("type", "topic"),
            description=entity.get("description", ""),
        )

    for rel in extracted.get("relationships", []):
        source = rel.get("source_id")
        target = rel.get("target_id")
        if source in G.nodes and target in G.nodes:
            G.add_edge(
                source,
                target,
                relation=rel.get("relation", "related_to"),
                weight=float(rel.get("weight", 0.5)),
            )

    return G


def get_central_entities(graph: nx.DiGraph, top_n: int = 5) -> List[Dict]:
    """Return top N entities by betweenness centrality."""
    if graph.number_of_nodes() == 0:
        return []

    centrality = nx.betweenness_centrality(graph)
    sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]

    result = []
    for node_id, score in sorted_nodes:
        node_data = graph.nodes[node_id]
        result.append({
            "id": node_id,
            "name": node_data.get("name", ""),
            "type": node_data.get("type", ""),
            "centrality_score": round(score, 4),
        })

    return result


def save_graph(simulation_id: str, graph: nx.DiGraph) -> None:
    """Serialize graph to JSON and store in Redis with 24hr TTL."""
    key = f"sim:{simulation_id}:graph"
    data = nx.node_link_data(graph)
    get_redis_client().set(key, json.dumps(data), ex=GRAPH_TTL)


def load_graph(simulation_id: str) -> Optional[nx.DiGraph]:
    """Load and deserialize graph from Redis."""
    key = f"sim:{simulation_id}:graph"
    raw = get_redis_client().get(key)
    if raw is None:
        return None
    data = json.loads(raw)
    return nx.node_link_graph(data)


def graph_summary(graph: nx.DiGraph) -> Dict:
    """Return summary statistics about the graph."""
    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "central_entities": get_central_entities(graph),
        "density": round(nx.density(graph), 4),
    }

import json
from typing import List, Dict, Optional
import networkx as nx
from app.config import settings
from app.simulation.interaction import get_influence_graph
from app.agents.memory import get_memory
from app.llm import call_llm_json

def get_influence_chains(simulation_id: str, top_n: int = 10) -> List[Dict]:
    """Find the longest influence chains in a simulation.
    
    Loads influence events, builds a directed graph, and uses DFS
    to find the top_n longest chains.
    
    Returns:
        List of chain dicts with chain_id, length, agents, rounds, summary.
    """
    events = get_influence_graph(simulation_id)
    if not events:
        return []

    # Build directed graph: nodes = agent_ids, edges = influence events
    G = nx.DiGraph()
    agent_names = {}  # Track names from events

    for event in events:
        src = event["influencer_id"]
        tgt = event["influenced_id"]
        round_num = event["round_num"]
        content = event.get("post_content", "")

        if src not in agent_names:
            agent_names[src] = src
        if tgt not in agent_names:
            agent_names[tgt] = tgt

        G.add_node(src)
        G.add_node(tgt)
        # Store edge data — if multiple events, keep the list
        if G.has_edge(src, tgt):
            G.edges[src, tgt]["events"].append({
                "round": round_num, "content": content
            })
        else:
            G.add_edge(src, tgt, events=[{
                "round": round_num, "content": content
            }])

    # Find longest paths via DFS from each node
    all_chains = []
    for source in G.nodes:
        for target in G.nodes:
            if source == target:
                continue
            try:
                for path in nx.all_simple_paths(G, source, target):
                    all_chains.append(path)
            except nx.NetworkXError:
                continue

    # Sort by length descending and take top_n
    all_chains.sort(key=len, reverse=True)
    top_chains = all_chains[:top_n]

    results = []
    for i, chain in enumerate(top_chains):
        # Collect rounds for each step in the chain
        rounds = []
        for j in range(len(chain) - 1):
            edge_data = G.edges[chain[j], chain[j + 1]]
            edge_events = edge_data.get("events", [])
            if edge_events:
                rounds.append(edge_events[0]["round"])

        # Build summary from first edge
        first_content = ""
        if len(chain) >= 2:
            first_edge = G.edges[chain[0], chain[1]]
            first_events = first_edge.get("events", [])
            if first_events:
                first_content = first_events[0].get("content", "")[:50]

        summary = (
            f"{agent_names.get(chain[0], chain[0])} influenced "
            f"{agent_names.get(chain[1], chain[1])} at round "
            f"{rounds[0] if rounds else '?'} via a post about [{first_content}]"
        )

        results.append({
            "chain_id": f"chain_{i + 1}",
            "length": len(chain),
            "agents": [agent_names.get(a, a) for a in chain],
            "rounds": rounds,
            "summary": summary,
        })

    return results


async def get_opinion_shift_report(simulation_id: str, agents: List[Dict]) -> Dict:
    """Compare each agent's initial_stance with last memory entry.
    
    Uses Claude API in a single batch call to classify opinion shifts.
    
    Returns:
        Dict with total_agents, shifted_count, shift_rate, biggest_shifters.
    """
    if not agents:
        return {
            "total_agents": 0,
            "shifted_count": 0,
            "shift_rate": 0.0,
            "biggest_shifters": [],
        }

    # Collect agent stances vs latest memory
    agent_comparisons = []
    for agent in agents:
        agent_id = str(agent.get("id", ""))
        initial = agent.get("initial_stance", "")
        
        # Get last memory entry
        memory = get_memory(agent_id)
        latest_content = memory[0]["content"] if memory else initial

        agent_comparisons.append({
            "agent_id": agent_id,
            "name": agent.get("name", "Unknown"),
            "initial_stance": initial,
            "latest_stance": latest_content,
        })

    # Build batch prompt for Claude
    comparisons_json = json.dumps(agent_comparisons, indent=2)
    prompt = (
        f"Analyze these agents' opinion shifts. For each agent, compare their "
        f"initial_stance with their latest_stance and determine if their opinion shifted.\n\n"
        f"Agents:\n{comparisons_json}\n\n"
        f"Return a JSON array with one object per agent:\n"
        f'[{{"agent_id": "string", "shifted": true/false, "direction": "left|right|none", '
        f'"magnitude": 0.0-1.0}}]\n\n'
        f"Return ONLY the JSON array."
    )

    try:
        shifts = await call_llm_json(
            system_prompt="You are an opinion analysis engine. Classify opinion shifts accurately. Return only valid JSON.",
            user_prompt=prompt,
            max_tokens=2048
        )
    except Exception as e:
        print(f"Opinion shift analysis failed: {e}")
        # Fallback: mark all as no shift
        shifts = [
            {"agent_id": a["agent_id"], "shifted": False, "direction": "none", "magnitude": 0.0}
            for a in agent_comparisons
        ]

    shifted_count = sum(1 for s in shifts if s.get("shifted", False))
    total = len(agents)

    # Top 5 biggest shifters by magnitude
    shifts_sorted = sorted(shifts, key=lambda s: s.get("magnitude", 0.0), reverse=True)
    biggest_shifters = shifts_sorted[:5]

    return {
        "total_agents": total,
        "shifted_count": shifted_count,
        "shift_rate": round(shifted_count / total, 2) if total > 0 else 0.0,
        "biggest_shifters": biggest_shifters,
    }


def get_narrative_dominance(simulation_id: str, narrative_clusters: Dict) -> Dict:
    """Analyze which narrative cluster dominated and grew fastest.
    
    Args:
        simulation_id: The simulation ID.
        narrative_clusters: Dict mapping round_num -> cluster data from SimulationArena.
        
    Returns:
        Dict with dominant_narrative, dominance_score, emerged_at_round, dissenting_rate.
    """
    if not narrative_clusters:
        return {
            "dominant_narrative": "none",
            "dominance_score": 0.0,
            "emerged_at_round": 0,
            "dissenting_rate": 1.0,
        }

    # Track growth rates for each cluster label
    cluster_labels = ["left", "center", "right"]
    growth = {label: [] for label in cluster_labels}

    sorted_rounds = sorted(narrative_clusters.keys(), key=lambda x: int(x))
    for round_num in sorted_rounds:
        cluster = narrative_clusters[round_num]
        for label in cluster_labels:
            count = cluster.get(label, {}).get("count", 0)
            growth[label].append(count)

    # Find which cluster grew the most (last - first)
    best_label = "center"
    best_growth = -999
    for label, counts in growth.items():
        if len(counts) >= 2:
            delta = counts[-1] - counts[0]
            if delta > best_growth:
                best_growth = delta
                best_label = label

    # Find when it became dominant (first round where pct > 0.5)
    emerged_at = 0
    for round_num in sorted_rounds:
        cluster = narrative_clusters[round_num]
        pct = cluster.get(best_label, {}).get("pct", 0.0)
        if pct > 0.5:
            emerged_at = int(round_num)
            break

    # Final dominance score = last round's percentage for the winning cluster
    last_round = sorted_rounds[-1] if sorted_rounds else 0
    last_cluster = narrative_clusters.get(last_round, {})
    dominance_score = last_cluster.get(best_label, {}).get("pct", 0.0)

    # Dissenting rate = 1 - dominance_score
    dissenting_rate = round(1.0 - dominance_score, 2)

    return {
        "dominant_narrative": best_label,
        "dominance_score": round(dominance_score, 2),
        "emerged_at_round": emerged_at,
        "dissenting_rate": dissenting_rate,
    }

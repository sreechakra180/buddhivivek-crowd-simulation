import asyncio
import json
import numpy as np
import redis as _redis
from typing import List, Dict, Optional
from uuid import uuid4
from app.config import settings
from app.agents.behavior import decide_action
from app.agents.memory import save_memory, get_memory
from app.llm import call_llm

# Domain imports
from app.simulation.domain.medical import inject_medical_context
from app.simulation.domain.education import inject_education_context
from app.simulation.domain.legal import inject_legal_context
from app.simulation.domain.media import inject_media_context
from app.simulation.domain.science import inject_science_context
from app.simulation.domain.finance import inject_finance_context
from app.simulation.domain.sports import inject_sports_context

class SimulationArena:
    """Main simulation loop — runs agents through social arena rounds."""

    def __init__(
        self,
        simulation_id: str,
        agents: List[Dict],
        topic: str,
        domain: str,
        rounds: int,
        graph_summary: Dict,
        router_analysis: Optional[Dict] = None,
    ):
        self.simulation_id = simulation_id
        self.agents = agents
        self.topic = topic
        self.domain = domain
        self.rounds = rounds
        self.graph_summary = graph_summary
        self.router_analysis = router_analysis or {}
        self.world_state: List[str] = []
        self.influence_log: List[Dict] = []
        self.narrative_clusters: Dict[int, Dict] = {}
        from app.db.redis_client import get_redis_client
        self.redis_client = get_redis_client()

        # Apply domain injections immediately
        self._apply_domain_injections()

    def _apply_domain_injections(self):
        """Apply domain-specific logic based on detected categories."""
        categories = self.router_analysis.get("primary_domains", [self.domain])
        
        for cat in categories:
            if cat == "medical":
                self.agents = inject_medical_context(self.agents, self.topic)
            elif cat == "education":
                self.agents = inject_education_context(self.agents, self.topic)
            elif cat == "legal":
                self.agents = inject_legal_context(self.agents, self.topic)
            elif cat == "media":
                self.agents = inject_media_context(self.agents, self.topic)
            elif cat == "science":
                self.agents = inject_science_context(self.agents, self.topic)
            elif cat == "finance":
                self.agents = inject_finance_context(self.agents, self.topic)
            elif cat == "sports":
                self.agents = inject_sports_context(self.agents, self.topic)

    async def run(self) -> Dict:
        """Execute the full simulation loop.
        
        Returns:
            Dict with simulation_id, rounds_completed, influence_log,
            narrative_clusters, and final_world_state.
        """
        for round_num in range(1, self.rounds + 1):
            # Generate world post for this round
            world_post = await self._generate_world_post(round_num)
            self.world_state.append(world_post)

            # Run all agents through this round
            actions = await self._run_agent_round(world_post, round_num)

            # Update narrative clusters
            self._update_narrative_clusters(actions, round_num)

            # Persist live state to Redis for real-time UI polling
            self._persist_live_state(round_num, actions)

            # Every 10 rounds: check diversity and inject disruption if needed
            if round_num % 10 == 0:
                self._check_and_disrupt(actions, round_num)

        return {
            "simulation_id": self.simulation_id,
            "rounds_completed": self.rounds,
            "influence_log": self.influence_log,
            "narrative_clusters": self.narrative_clusters,
            "final_world_state": self.world_state[-1] if self.world_state else "",
        }

    async def _generate_world_post(self, round_num: int) -> str:
        """Generate a world state summary for the current round."""
        # Build context from recent world state
        recent_state = self.world_state[-3:] if self.world_state else []
        recent_context = "\n".join(recent_state) if recent_state else "Simulation just started."

        # Central entities from graph
        central = self.graph_summary.get("central_entities", [])
        central_names = ", ".join([e.get("name", "") for e in central[:5]]) if central else "N/A"

        system_prompt = (
            "You are a social media timeline summarizer for a simulation engine. "
            "Generate a brief, realistic world state update."
        )

        user_prompt = (
            f"Topic: {self.topic}\n"
            f"Domain: {self.domain}\n"
            f"Key entities: {central_names}\n"
            f"Recent timeline:\n{recent_context}\n\n"
            f"Summarize the current state of the simulation world in 2-3 sentences "
            f"as a social media timeline summary. Round {round_num}."
        )

        try:
            response_text = await call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=200,
                expect_json=False
            )
            return response_text
        except Exception as e:
            # Fallback if API call fails
            return f"[Round {round_num}] Ongoing discussion about {self.topic} in {self.domain}."

    async def _run_agent_round(self, world_post: str, round_num: int) -> List[Dict]:
        """Run all agents through a single round in parallel."""
        # Load memories for all agents in parallel
        agent_ids = [str(a.get("id", a.get("name", ""))) for a in self.agents]
        memories = await asyncio.gather(
            *[asyncio.to_thread(get_memory, aid) for aid in agent_ids]
        )

        # Run all agent decisions in parallel
        tasks = [
            decide_action(agent, world_post, memory)
            for agent, memory in zip(self.agents, memories)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        actions = []
        for i, result in enumerate(results):
            agent = self.agents[i]
            agent_id = str(agent.get("id", agent.get("name", "")))

            if isinstance(result, Exception):
                action_data = {
                    "action": "ignore",
                    "content": "",
                    "confidence": 0.0,
                    "reasoning": f"Error: {str(result)}",
                }
            else:
                action_data = result

            # Build log entry
            log_entry = {
                "agent_id": agent_id,
                "agent_name": agent.get("name", "Unknown"),
                "round": round_num,
                "action": action_data.get("action", "ignore"),
                "content": action_data.get("content", ""),
                "confidence": action_data.get("confidence", 0.0),
                "reasoning": action_data.get("reasoning", ""),
            }
            self.influence_log.append(log_entry)
            actions.append(log_entry)

            # Save memory
            memory_entry = {
                "round": round_num,
                "action": action_data.get("action", "ignore"),
                "content": action_data.get("content", ""),
                "target_agent_id": None,
                "timestamp": f"round_{round_num}",
            }
            try:
                save_memory(agent_id, memory_entry)
            except Exception:
                pass  # Non-critical — don't break simulation for memory failures

        return actions

    def _update_narrative_clusters(self, actions: List[Dict], round_num: int) -> None:
        """Group agents into narrative clusters by political lean buckets."""
        left = []
        center = []
        right = []

        for action in actions:
            agent_id = action["agent_id"]
            # Find agent's political lean
            agent = next(
                (a for a in self.agents if str(a.get("id", "")) == agent_id),
                None,
            )
            if agent is None:
                center.append(agent_id)
                continue

            lean = agent.get("political_lean", 0.0)
            if lean < -0.3:
                left.append(agent_id)
            elif lean > 0.3:
                right.append(agent_id)
            else:
                center.append(agent_id)

        total = len(actions) if actions else 1
        cluster_data = {
            "left": {"count": len(left), "pct": round(len(left) / total, 2)},
            "center": {"count": len(center), "pct": round(len(center) / total, 2)},
            "right": {"count": len(right), "pct": round(len(right) / total, 2)},
            "dominant_narrative": None,
        }

        # Flag dominant narrative if any cluster > 60%
        for label, info in [("left", cluster_data["left"]), ("center", cluster_data["center"]), ("right", cluster_data["right"])]:
            if info["pct"] > 0.6:
                cluster_data["dominant_narrative"] = label

        self.narrative_clusters[round_num] = cluster_data

    def _check_and_disrupt(self, actions: List[Dict], round_num: int) -> None:
        """Inject a disruption event if agents are too homogeneous."""
        # Check action distribution
        action_types = [a["action"] for a in actions]
        unique_actions = set(action_types)

        if len(unique_actions) <= 1:
            # Too homogeneous — inject disruption as a world state update
            disruption = (
                f"[BREAKING NEWS — Round {round_num}] Unexpected development in {self.topic}! "
                f"New information challenges the prevailing narrative in {self.domain}."
            )
            self.world_state.append(disruption)
    def _persist_live_state(self, round_num: int, actions: List[Dict]) -> None:
        """Store current simulation state in Redis for real-time UI."""
        # Calculate entropy (simple diversity measure)
        leans = [a.get("political_lean", 0.0) for a in self.agents]
        std_dev = np.std(leans) if leans else 0.0
        
        live_state = {
            "current_round": round_num,
            "total_rounds": self.rounds,
            "active_agents_this_round": len([a for a in actions if a["action"] != "ignore"]),
            "latest_conversations": actions[-10:],
            "narrative_clusters_current": self.narrative_clusters.get(round_num, {}),
            "opinion_entropy": float(std_dev),
            "top_influencers_live": self.influence_log[-5:], # Simplified
            "world_post": self.world_state[-1] if self.world_state else ""
        }
        
        try:
            self.redis_client.set(
                f"sim:{self.simulation_id}:live_state",
                json.dumps(live_state, default=str),
                ex=3600
            )
        except Exception as e:
            # Fallback to local memory if Redis is unavailable
            from app.api.routes.simulate import _simulations
            if self.simulation_id in _simulations:
                _simulations[self.simulation_id]["live_state"] = live_state
                _simulations[self.simulation_id]["agents"] = self.agents

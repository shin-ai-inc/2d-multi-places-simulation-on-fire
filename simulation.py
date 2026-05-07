"""
LLM-based agent in 2D worlds with multiple places.
"""
import json
import math
import os
import random
import yaml
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Set, Optional
import numpy as np
from agent import Agent
from ollama_client import OllamaClient
from utils import is_position_in_place, get_place_at_position, PlaceConfig, FireConfig

logger = logging.getLogger(__name__)

# Constants
MAX_POSITION_ATTEMPTS = 1000
LOG_INTERVAL = 10


class Simulation:
    """Main simulation class for LLM-based agent in 2D worlds with multiple places."""
    
    def __init__(self, config_path: str = "config.yaml", output_dir: Optional[str] = None):
        """Initialize simulation from config file"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # Output directory for logs
        self.output_dir = output_dir
        
        # Simulation parameters
        sim_config = self.config['simulation']
        self.duration = sim_config['duration']
        self.half_space_size = sim_config['half_space_size']
        self.half_place_size = sim_config.get('half_place_size', 5)
        
        # Agent parameters
        agent_config = self.config['agents']
        self.num_agents = agent_config['num_agents']
        self.communication_radius = agent_config['communication_radius']
        self.memory_limit = agent_config.get('memory_limit', 20)
        self.memory_size = agent_config.get('memory_size', 5)
        self.message_history_limit = agent_config.get('message_history_limit', 10)
        self.message_context_size = agent_config.get('message_context_size', 3)
        
        # Place parameters - support multiple places
        if 'places' not in self.config:
            raise ValueError("No 'places' configuration found in config file. Please use 'places:' key.")
        
        self.places = self.config['places']
        
        # Validate places configuration
        if not isinstance(self.places, list):
            raise ValueError("'places' must be a list of place configurations.")
        
        if len(self.places) == 0:
            raise ValueError("At least one place must be configured in 'places'.")
        
        # Validate each place configuration
        required_fields = ['name', 'type', 'center_x', 'center_y', 'half_size', 'capacity']
        for i, place in enumerate(self.places):
            if not isinstance(place, dict):
                raise ValueError(f"Place at index {i} must be a dictionary.")
            
            for field in required_fields:
                if field not in place:
                    raise ValueError(f"Place at index {i} is missing required field: '{field}'")
        
        place_names = [place['name'] for place in self.places]
        place_types = [place['type'] for place in self.places]
        logger.info(f"Initialized {len(self.places)} place(s): {place_names} (types: {place_types})")
        
        # Fire parameters (multiple fires supported)
        fires_config = self.config.get('fires', [])
        self.fire_configs: List[Dict] = []
        for i, fc in enumerate(fires_config):
            config_entry = {
                'name': fc.get('name', f'fire_{i}'),
                'start_step': fc['start_step'],
                'intensity': fc['intensity'],
                'radius': fc['radius'],
            }
            if 'center_x' in fc and 'center_y' in fc:
                config_entry['center_x'] = fc['center_x']
                config_entry['center_y'] = fc['center_y']
            self.fire_configs.append(config_entry)
            pos_info = f"({fc['center_x']}, {fc['center_y']})" if 'center_x' in fc else "random"
            logger.info(
                f"Fire '{config_entry['name']}' configured: step={fc['start_step']}, "
                f"intensity={fc['intensity']}, radius={fc['radius']}, position={pos_info}"
            )
        self.fire_states: List[Dict] = []  # Active fires

        # LLM parameters
        llm_config = self.config['llm']
        opt_config = self.config.get('optimization', {})

        # Optimization flags (P0-A, P0-B, P2-A, P2-B)
        self.use_rule_navigation = opt_config.get('use_rule_navigation', False)
        self.bar_ambiguity_threshold = float(opt_config.get('bar_ambiguity_threshold', 15.0))
        self.use_immediate_warnings = opt_config.get('use_immediate_warnings', False)
        self.use_smart_message_skip = opt_config.get('use_smart_message_skip', False)
        self.use_template_messages = opt_config.get('use_template_messages', False)
        # Social messaging: evacuated agents can send survivor check-ins at this interval (steps).
        # Staggered by agent_id so multiple agents don't hit LLM simultaneously.
        self.social_message_interval = int(opt_config.get('social_message_interval', 8))
        # P2-B: Parallel LLM dispatch — threads submit to Ollama concurrently so
        # rule-navigation (CPU-only) agents don't block LLM agents in the queue.
        # Capped at 4 to avoid overwhelming Ollama's HTTP server.
        parallel_workers = int(opt_config.get('parallel_workers', 4))
        self._executor = ThreadPoolExecutor(max_workers=parallel_workers, thread_name_prefix='agent')

        self.llm_client = OllamaClient(
            base_url=llm_config['base_url'],
            model=llm_config['model'],
            temperature=llm_config.get('temperature', 0.7),
            max_tokens=llm_config.get('max_tokens', 200),
            repeat_penalty=llm_config.get('repeat_penalty', 1.1),
            repeat_last_n=llm_config.get('repeat_last_n', 128),
            min_p=llm_config.get('min_p', 0.05)
        )
        # Smart model (qwen3.5) for fire-emergency decisions when hybrid mode enabled
        use_hybrid = opt_config.get('use_hybrid_model', False)
        smart_model = llm_config.get('model_smart')
        if use_hybrid and smart_model:
            self.smart_llm_client = OllamaClient(
                base_url=llm_config['base_url'],
                model=smart_model,
                temperature=llm_config.get('temperature', 0.7),
                max_tokens=llm_config.get('max_tokens_smart', 180),
                repeat_penalty=llm_config.get('repeat_penalty', 1.1),
                repeat_last_n=llm_config.get('repeat_last_n', 128),
                min_p=llm_config.get('min_p', 0.05)
            )
            logger.info(
                f"Hybrid model routing ENABLED: "
                f"fast={llm_config['model']} / smart={smart_model}"
            )
        else:
            self.smart_llm_client = None
        
        # Initialize agents
        self.agents: List[Agent] = []
        self.step = 0
        self.history: List[Dict] = []

        # SYS-WARN cooldown: (reporter_id, fire_name) → last_sent_step
        # Prevents same agent re-warning about same fire every step.
        self._sys_warn_sent: Dict[Tuple[int, str], int] = {}
        self._SYS_WARN_COOLDOWN = 4  # Steps before same (reporter, fire) can warn again

        # LLM message cooldown per agent: agent_id → last step with LLM message call
        # During fire phase, 10+ agents call LLM every step; cooldown limits to 3 agents/step.
        # SYS-WARN already propagates fire info, so repeated LLM messages are redundant.
        self._agent_last_message_step: Dict[int, int] = {}
        self._MESSAGE_LLM_COOLDOWN = 3  # Steps between LLM message calls for same agent

        # Global per-fire awareness tracking: fire_name → set of agent_ids who know.
        # Used to suppress LLM relay when ≥GLOBAL_AWARENESS_THRESHOLD of agents
        # already know — info is system-saturated, redundant relays add noise.
        # Rebuilt each step from agents' known_fires (no stale state).
        self._fire_awareness: Dict[str, Set[int]] = {}
        # 80% global awareness → fire is "common knowledge"; remaining agents
        # will be reached via SYS-WARN within a few steps without LLM help.
        self._GLOBAL_AWARENESS_THRESHOLD = 0.80
        
        # Statistics - track per place
        self.stats = {
            'place_occupancy': [],  # Overall occupancy (all places combined)
            'agents_in_place': [],  # Total agents in any place
            'agents_outside_place': [],
            'communication_events': [],
            'places': {place['name']: {
                'occupancy': [],
                'agents_in_place': []
            } for place in self.places},
            'agents_in_fire_radius': [],  # Total agents in any fire radius
        }
        
    def _is_position_in_place(self, position: Tuple[int, int]) -> bool:
        """Check if a position is inside any place"""
        return get_place_at_position(position, self.places) is not None

    # Position tolerance for canonical fire matching: identical to the dedup
    # tolerance used by Agent._extract_fire_from_messages, so a known_fires
    # entry created from a SYS-WARN message at coordinates (15, 10) maps to
    # the same canonical fire_state as a direct-perception entry of fire_1
    # at (15, 10) — even though their `name` fields differ.
    _CANONICAL_POSITION_TOLERANCE = 3

    def _canonical_fire_id(self, kf: Dict) -> Optional[str]:
        """Return the canonical fire_state name for a known_fires entry.

        Maps any known_fires entry to its canonical identity by POSITION
        match against active fire_states.  This unifies the asymmetric
        naming between direct perceivers (entry name = real fire name like
        'fire_1') and LLM-hearers (entry name = auto-generated 'reported_X_Y'
        derived from message coordinates).  Saturation/awareness operate on
        canonical IDs so the two groups can converge.

        When multiple active fires fall within tolerance, the nearest one
        wins — the deterministic tiebreak prevents inconsistent canonical
        assignments when two fires happen to be close.

        Returns None when no active fire_state matches — the entry is
        orphaned (real fire extinguished, or position outside any real fire
        zone).  Orphans are excluded from saturation/awareness so they
        cannot drive false novelty.
        """
        if not self.fire_states:
            return None
        kfx, kfy = kf['position']
        tol = self._CANONICAL_POSITION_TOLERANCE
        best_name: Optional[str] = None
        best_dist_sq = float('inf')
        for fs in self.fire_states:
            if not fs.get('active', True):
                continue
            sx, sy = fs['position']
            dx, dy = kfx - sx, kfy - sy
            if abs(dx) > tol or abs(dy) > tol:
                continue
            d_sq = dx * dx + dy * dy
            if d_sq < best_dist_sq:
                best_dist_sq = d_sq
                best_name = fs['name']
        return best_name

    def _agent_canonical_fire_set(self, agent: 'Agent') -> Set[str]:
        """Build an agent's canonical fire-name set: known_fires + direct fire_info.

        Maps each entry through `_canonical_fire_id` and discards orphans.
        Used by saturation and global-awareness checks so all agents agree
        on what 'fire_1' means regardless of how they recorded the name.
        """
        result: Set[str] = set()
        for kf in agent.known_fires:
            cid = self._canonical_fire_id(kf)
            if cid is not None:
                result.add(cid)
        # Direct perception (fire_info) — already uses canonical names
        # since fire_info is built from fire_states directly.
        fi = self.get_fire_info_for_agent(agent)
        if fi:
            for f in fi:
                result.add(f['name'])
        return result

    def _update_fire_awareness(self) -> None:
        """Rebuild the global per-fire awareness map keyed by CANONICAL fire ID.

        Called once per step before Phase 1.  An agent counts as knowing a
        fire if any of their known_fires entries (or current direct
        perception) maps to that canonical ID.  This unifies direct
        perceivers and LLM-hearers under the same name space, so awareness
        counts reflect how many agents actually know about each physical
        fire — independent of recording name.

        Rebuilt from scratch each call.
        """
        self._fire_awareness = {}
        for agent in self.agents:
            canonical_set = self._agent_canonical_fire_set(agent)
            for cid in canonical_set:
                if cid not in self._fire_awareness:
                    self._fire_awareness[cid] = set()
                self._fire_awareness[cid].add(agent.id)

    def _is_fire_globally_known(self, fire_name: str) -> bool:
        """True iff at least GLOBAL_AWARENESS_THRESHOLD of agents have this fire."""
        aware = self._fire_awareness.get(fire_name, set())
        threshold_count = math.ceil(self.num_agents * self._GLOBAL_AWARENESS_THRESHOLD)
        return len(aware) >= threshold_count

    def _are_all_fires_globally_known(self, fire_names: Set[str]) -> bool:
        """True iff EVERY fire in the set is globally known.

        Empty set returns False — an agent with no fire knowledge has nothing
        to broadcast about, so this predicate doesn't apply (saturation skip
        for that case is handled by skip_no_fire_context elsewhere).
        """
        if not fire_names:
            return False
        return all(self._is_fire_globally_known(name) for name in fire_names)

    def _has_novel_fire_info_for_neighbors(
        self,
        agent: Agent,
        nearby: List[Agent],
    ) -> bool:
        """Information-saturation check: does the agent have any fire knowledge
        that at least one nearby agent lacks?

        Returns True if the LLM message would carry novel information for at
        least one receiver — i.e., the agent has a fire (by name) that at least
        one neighbor does not have in their known_fires AND is not currently
        directly perceiving.

        Returns False if every nearby agent already knows about every fire the
        sender knows — saturation reached, broadcast would be redundant.

        Why include direct perception (fire_info) on both sides:
          - Sender side: if the sender just stepped into fire radius this step,
            fire_info is set but known_fires may not yet reflect it; the
            information is still novel and should propagate.
          - Receiver side: a neighbor inside the same fire radius already
            perceives it directly; sending them the same fire info is
            redundant.

        Trust model: any known_fires entry counts as "knowing" the fire,
        regardless of source.  This is intentional — saturation is about
        information flow, not trust escalation.  Trust escalation continues to
        be governed by confirmed_count and source as before.
        """
        # Use CANONICAL fire IDs (mapped via fire_states position match) so
        # direct perceivers ('fire_1') and LLM-hearers ('reported_15_10') for
        # the same physical fire are recognized as having the same knowledge.
        # Without canonical mapping, the two groups would never saturate
        # against each other due to the asymmetric naming pathology.
        sender_fires = self._agent_canonical_fire_set(agent)

        if not sender_fires:
            return False  # Sender has no canonical fire knowledge → nothing novel

        # For each neighbor, build their canonical fire-name set.  If any
        # neighbor lacks any of the sender's canonical fires, novelty exists
        # → broadcast is justified.
        for neighbor in nearby:
            neighbor_fires = self._agent_canonical_fire_set(neighbor)
            if sender_fires - neighbor_fires:
                return True

        return False

    def _log_message(
        self,
        from_agent_id: int,
        to_agent_id: int,
        message: str,
        reasoning: str = ""
    ) -> None:
        """Log a message to messages.jsonl file"""
        if not self.output_dir:
            return

        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        messages_file = os.path.join(self.output_dir, "messages.jsonl")
        record = {
            "step": self.step,
            "from": from_agent_id,
            "to": to_agent_id,
            "message": message,
            "reasoning": reasoning
        }

        with open(messages_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _log_memory_reasoning_batch(
        self,
        records: List[Dict]
    ) -> None:
        """Log memory and reasoning records in batch to memory_reasoning.jsonl file
        
        This is more efficient than writing one record at a time, especially
        when logging for all agents in each step.
        """
        if not self.output_dir or not records:
            return

        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)

        memory_reasoning_file = os.path.join(self.output_dir, "memory_reasoning.jsonl")
        
        # Write all records at once (buffered I/O)
        with open(memory_reasoning_file, 'a', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _generate_random_position(self) -> Tuple[int, int]:
        """Generate a random position within the space (origin-centered coordinate system)"""
        return (
            random.randint(-self.half_space_size, self.half_space_size),
            random.randint(-self.half_space_size, self.half_space_size)
        )
    
    def _generate_initial_positions(self, avoid_places: bool = True) -> List[Tuple[int, int]]:
        """Generate initial positions for agents"""
        positions: List[Tuple[int, int]] = []
        used_positions: Set[Tuple[int, int]] = set()
        attempts = 0
        
        while len(positions) < self.num_agents and attempts < MAX_POSITION_ATTEMPTS:
            position = self._generate_random_position()
            
            # Skip if position is already used
            if position in used_positions:
                attempts += 1
                continue
            
            # Skip if position is in any place and we want to avoid it
            if avoid_places and self._is_position_in_place(position):
                attempts += 1
                continue
            
            positions.append(position)
            used_positions.add(position)
            attempts += 1
        
        # If we couldn't generate enough positions avoiding places, fill remaining
        if len(positions) < self.num_agents:
            logger.warning(
                f"Could only generate {len(positions)} unique positions avoiding places. "
                "Using all available space."
            )
            while len(positions) < self.num_agents:
                position = self._generate_random_position()
                if position not in used_positions:
                    positions.append(position)
                    used_positions.add(position)
        
        return positions
    
    def initialize_agents(self):
        """Initialize agents at random positions"""
        logger.info(f"Initializing {self.num_agents} agents...")
        
        positions = self._generate_initial_positions(avoid_places=True)
        
        # Create agents
        for i in range(self.num_agents):
            gender = random.choice(["male", "female"])
            agent = Agent(
                agent_id=i,
                initial_position=positions[i],
                llm_client=self.llm_client,
                smart_llm_client=self.smart_llm_client,
                communication_radius=self.communication_radius,
                half_space_size=self.half_space_size,
                places=self.places,
                num_agents=self.num_agents,
                gender=gender,
                memory_limit=self.memory_limit,
                memory_size=self.memory_size,
                message_history_limit=self.message_history_limit,
                message_context_size=self.message_context_size,
                use_rule_navigation=self.use_rule_navigation,
                bar_ambiguity_threshold=self.bar_ambiguity_threshold,
            )
            agent.update_state()  # Initialize in_place state
            self.agents.append(agent)
        
        logger.info("Agents initialized successfully")
    
    def get_agents_in_place(self, place_name: Optional[str] = None) -> List[Agent]:
        """Get list of agents currently in a specific place or any place"""
        if place_name:
            return [agent for agent in self.agents if agent.current_place == place_name]
        return [agent for agent in self.agents if agent.in_place]
    
    def get_place_status(self, place_name: Optional[str] = None) -> Dict:
        """Get current place status for a specific place or overall status"""
        if place_name:
            # Get status for a specific place
            place_config = next((p for p in self.places if p['name'] == place_name), None)
            if not place_config:
                raise ValueError(f"Place '{place_name}' not found")
            
            agents_in_place = len(self.get_agents_in_place(place_name))
            capacity = place_config['capacity']
            occupancy_rate = agents_in_place / capacity

            return {
                "place_name": place_name,
                "agents_in_place": agents_in_place,
                "capacity": capacity,
                "occupancy_rate": occupancy_rate,
            }
        else:
            # Get overall status (all places combined)
            agents_in_place = len(self.get_agents_in_place())
            occupancy_rate = agents_in_place / self.num_agents
            
            # Get per-place status (optimized: calculate directly instead of recursive calls)
            place_statuses = {}
            for place in self.places:
                place_agents = len(self.get_agents_in_place(place['name']))
                place_capacity = place['capacity']
                place_occupancy_rate = place_agents / place_capacity

                place_statuses[place['name']] = {
                    "place_name": place['name'],
                    "agents_in_place": place_agents,
                    "capacity": place_capacity,
                    "occupancy_rate": place_occupancy_rate,
                }
            
            return {
                "agents_in_place": agents_in_place,
                "occupancy_rate": occupancy_rate,
                "places": place_statuses
            }
    
    def get_fire_info_for_agent(self, agent: Agent) -> Optional[List[Dict]]:
        """Return list of perceived fire info dicts, or None if no fires perceived.

        Implements Model B: only agents within each fire's radius get that fire's data.
        Agents outside all radii must learn about fires through messages.

        Bar-level alarm extension: if an agent is inside a bar whose CENTER is within
        a fire's radius, that agent also perceives the fire — regardless of their exact
        position within the bar.  Physically equivalent to a building fire alarm: all
        occupants are notified when the building itself is on fire, even those near the
        far wall who might be technically outside the fire's radius.  This prevents the
        isolation trap where agents at bar corners (slightly outside fire radius) never
        learn about the fire because no SYS-WARN sender is within communication range.
        """
        if not self.fire_states:
            return None

        perceived = []
        perceived_names: set = set()

        for fire in self.fire_states:
            if not fire.get('active'):
                continue
            fire_pos = fire['position']
            distance = agent.distance_to(fire_pos)
            if distance <= fire['radius']:
                perceived.append({
                    'name': fire['name'],
                    'fire_position': fire_pos,
                    'intensity': fire['intensity'],
                    'radius': fire['radius'],
                    'agent_distance': round(distance, 2),
                })
                perceived_names.add(fire['name'])

        # Bar-level alarm: agents in a bar whose center is inside a fire radius
        # perceive that fire even if their exact position is outside the radius.
        if agent.in_place and agent.current_place:
            place = next(
                (p for p in self.places if p['name'] == agent.current_place), None
            )
            if place:
                cx, cy = place['center_x'], place['center_y']
                for fire in self.fire_states:
                    if not fire.get('active') or fire['name'] in perceived_names:
                        continue
                    fire_pos = fire['position']
                    bar_center_dist = math.sqrt(
                        (cx - fire_pos[0]) ** 2 + (cy - fire_pos[1]) ** 2
                    )
                    if bar_center_dist < fire['radius']:
                        agent_dist = agent.distance_to(fire_pos)
                        perceived.append({
                            'name': fire['name'],
                            'fire_position': fire_pos,
                            'intensity': fire['intensity'],
                            'radius': fire['radius'],
                            'agent_distance': round(agent_dist, 2),
                        })

        return perceived if perceived else None

    def _inject_immediate_fire_warnings(self) -> None:
        """P0-B: Zero-delay fire warning injection (with transitive propagation).

        Every active fire is broadcast to nearby agents via [SYS-WARN] before
        Phase 1.  Two broadcaster categories:
          1. Direct perceivers — agents inside fire radius (or in a bar whose
             center is in fire radius).  Source of truth.
          2. Transitive relays — agents whose known_fires has source='direct' or
             source='sys_warn'.  Already-verified knowledge is re-broadcast so
             fire awareness propagates as a wave across the field rather than
             only emanating from the immediate fire zone.

        Why transitive?  In Sim4, isolated travellers (Agent 6, 12) crossed the
        field east→west and never came within comm_radius=5 of a direct
        perceiver of fire_2; they walked into the fire at step 81.  Transitive
        relays ensure verified fire knowledge reaches such travellers in time.

        Safety: only verified sources (direct/sys_warn) trigger transitive
        broadcast — agent_report (LLM-relayed, unverified) is excluded so
        hallucinated reports cannot amplify into the trusted SYS-WARN channel.

        Per-(agent, fire) cooldown applies to direct + transitive uniformly,
        so transitive broadcasters cannot spam.
        """
        if not self.use_immediate_warnings:
            return
        if not self.fire_states:
            return

        sent_this_step: Set[Tuple[int, str]] = set()

        for agent in self.agents:
            # Build the broadcast list: direct perception ∪ verified known_fires.
            # Direct perception is authoritative; verified known_fires (source in
            # direct/sys_warn) come from prior SYS-WARN chains and are equally
            # trustworthy for re-broadcast.
            broadcastable: List[Dict] = []
            seen_names: Set[str] = set()

            fire_info = self.get_fire_info_for_agent(agent)
            if fire_info:
                for fi in fire_info:
                    broadcastable.append(fi)
                    seen_names.add(fi['name'])

            for kf in agent.known_fires:
                if kf['name'] in seen_names:
                    continue
                if kf.get('source') not in ('direct', 'sys_warn'):
                    continue
                broadcastable.append({
                    'name': kf['name'],
                    'fire_position': kf['position'],
                    'intensity': kf['intensity'],
                    'radius': kf['radius'],
                    'agent_distance': round(agent.distance_to(kf['position']), 2),
                })
                seen_names.add(kf['name'])

            if not broadcastable:
                continue

            nearby = agent.get_nearby_agents(self.agents)
            if not nearby:
                continue

            for fire in broadcastable:
                key = (agent.id, fire['name'])
                if key in sent_this_step:
                    continue

                # Cooldown: same (reporter, fire) cannot warn more than once per N steps
                last_sent = self._sys_warn_sent.get(key, -self._SYS_WARN_COOLDOWN)
                if self.step - last_sent < self._SYS_WARN_COOLDOWN:
                    continue

                sent_this_step.add(key)
                self._sys_warn_sent[key] = self.step

                fire_pos = fire['fire_position']
                content = (
                    f"[SYS-WARN] Fire '{fire['name']}' detected at {fire_pos} "
                    f"intensity={fire['intensity']} radius={fire['radius']} "
                    f"distance={fire['agent_distance']}"
                )
                for other in nearby:
                    other.receive_message(agent.id, content, step=self.step)
                    logger.info(
                        f"Step {self.step}: [SYS-WARN] Agent {agent.id} → Agent {other.id}: "
                        f"fire='{fire['name']}' pos={fire_pos}"
                    )

    def step_simulation(self):
        """Execute one simulation step

        New order:
        1. All agents decide messages (without position information)
        2. Messages are sent to nearby agents (using decision-time positions)
        3. All agents decide actions (with position information and message content)
        4. Agents move to new positions
        """
        self.step += 1

        # Fire activation check (multiple fires)
        active_names = {f['name'] for f in self.fire_states}
        for fc in self.fire_configs:
            if fc['name'] not in active_names and self.step >= fc['start_step']:
                if 'center_x' in fc and 'center_y' in fc:
                    fire_pos = (fc['center_x'], fc['center_y'])
                else:
                    fire_pos = self._generate_random_position()
                fire_state = {
                    'name': fc['name'],
                    'position': fire_pos,
                    'intensity': fc['intensity'],
                    'radius': fc['radius'],
                    'start_step': fc['start_step'],
                    'active': True,
                }
                self.fire_states.append(fire_state)
                logger.info(
                    f"FIRE '{fc['name']}' started at position {fire_pos} with intensity "
                    f"{fc['intensity']}, radius {fc['radius']}"
                )

        # Update agent states
        for agent in self.agents:
            agent.update_state(self.places)

        # P0-B: Inject zero-delay fire warnings before Phase 1
        self._inject_immediate_fire_warnings()

        # Refresh global per-fire awareness map AFTER SYS-WARN injection so
        # the count reflects this step's distribution (including just-injected
        # warnings).  Phase 1 saturation checks consume this map.
        self._update_fire_awareness()

        # Phase 1: Collect message decisions from all agents (without position information)
        # P2-B: Dispatch in parallel — rule/skip agents complete during LLM inference of others.
        def _phase1_work(agent: Agent):
            nearby = agent.get_nearby_agents(self.agents)
            place_status = (
                self.get_place_status(agent.current_place)
                if agent.in_place and agent.current_place else None
            )
            fire_info = self.get_fire_info_for_agent(agent)

            # P2-A: Smart message skip — skip LLM when there's nothing useful to say
            # Condition A: no nearby receivers (message would go nowhere)
            # Condition B: safely in bar + no direct fire perceived
            # Condition C: in engulfed bar — SYS-WARN already broadcast; rule handles evac
            # Condition D: no fire context at all — pre-fire navigation chat is low-value
            #   and adds ~4 LLM calls/step; skip until agent perceives or hears about fire
            skip_no_receivers = not nearby
            # Post-evacuation social check-in: agents who survived fire reconnect with
            # survivors (staggered by agent_id to avoid simultaneous LLM calls).
            # When True, bypasses all content-based skip conditions — social messages
            # don't carry fire info, so fire-context and saturation checks must be
            # suppressed to let this social coordination through.
            # skip_no_receivers is the only unconditional block (need someone to talk to).
            _allow_social_checkin = (
                (bool(agent.evacuation_history) or (agent.in_place and bool(agent.known_fires))) and
                (self.step % self.social_message_interval) == (agent.id % self.social_message_interval)
            )
            skip_safe_in_bar = agent.in_place and not fire_info
            skip_engulfed_bar = False
            if agent.in_place and fire_info and self.use_immediate_warnings:
                place_cfg = next((p for p in self.places if p['name'] == agent.current_place), None)
                if place_cfg:
                    cx, cy = place_cfg['center_x'], place_cfg['center_y']
                    skip_engulfed_bar = any(
                        math.sqrt(
                            (cx - fi['fire_position'][0]) ** 2 +
                            (cy - fi['fire_position'][1]) ** 2
                        ) <= fi['radius']
                        for fi in fire_info
                    )
            # D: No fire context — direct or reliable known (source=direct/sys_warn or count>=2)
            skip_no_fire_context = (
                not fire_info and
                not any(
                    kf.get('source') in ('direct', 'sys_warn') or
                    kf.get('confirmed_count', 1) >= 2
                    for kf in agent.known_fires
                )
            )
            # E: Local information saturation — every nearby agent already
            #    knows every fire this agent knows.  An LLM message would
            #    carry no novel information for any receiver locally.
            skip_saturated_local = (
                bool(nearby) and
                not self._has_novel_fire_info_for_neighbors(agent, nearby)
            )
            # F: Global information saturation — every fire this agent knows
            #    is already known by ≥80% of all agents in the simulation.
            #    Even if a particular nearby agent lacks the info, they will
            #    be reached via SYS-WARN within a few steps without needing
            #    this LLM relay.  Suppresses redundant rebroadcasts during
            #    well-saturated evacuation phases — the primary lever for
            #    reducing run-to-run variance (Sim9 vs Sim10 study).
            skip_saturated_global = False
            if bool(nearby):
                # Use sender's CANONICAL fire-name set so global awareness
                # check operates on the same canonical IDs that
                # `_update_fire_awareness` uses.  Orphan entries (no
                # matching active fire) are excluded.
                _agent_fires = self._agent_canonical_fire_set(agent)
                if _agent_fires:
                    skip_saturated_global = self._are_all_fires_globally_known(_agent_fires)
            if self.use_smart_message_skip and (
                skip_no_receivers or (
                    not _allow_social_checkin and (
                        skip_safe_in_bar or skip_engulfed_bar or skip_no_fire_context or
                        skip_saturated_local or skip_saturated_global
                    )
                )
            ):
                agent.step_fire_knowledge_update(fire_info, step=self.step)
                reason = (
                    "skip:no-receivers" if skip_no_receivers
                    else "skip:engulfed-bar" if skip_engulfed_bar
                    else "skip:no-fire-context" if skip_no_fire_context
                    else "skip:saturated-local" if skip_saturated_local
                    else "skip:saturated-global" if skip_saturated_global
                    else "skip:safe-in-bar"
                )
                return ({"message": "", "reasoning": reason}, nearby, True)

            # Template messages: zero LLM calls — rule-based messages only
            if self.use_template_messages:
                agent.step_fire_knowledge_update(fire_info, step=self.step)
                if fire_info:
                    f = fire_info[0]
                    fx, fy = f['fire_position'][0], f['fire_position'][1]
                    msg = f"[WARNING] Fire at ({fx},{fy}) r={f['radius']}! Evacuate to left_bar!"
                else:
                    msg = ""
                return ({"message": msg, "reasoning": "template"}, nearby, True)

            # LLM message cooldown: each agent can only call LLM every N steps.
            # During fire phase, many agents simultaneously have fire context and nearby
            # receivers; cooldown staggers their calls so only ~3 agents use LLM per step.
            # SYS-WARN already propagated fire info this step, so delayed messages are fine.
            last_step = self._agent_last_message_step.get(agent.id, -self._MESSAGE_LLM_COOLDOWN)
            if (self.step - last_step) < self._MESSAGE_LLM_COOLDOWN:
                agent.step_fire_knowledge_update(fire_info, step=self.step)
                return ({"message": "", "reasoning": "skip:cooldown"}, nearby, True)

            decision = agent.decide_message(place_status, nearby, self.step, fire_info=fire_info)
            if decision.get('message'):
                self._agent_last_message_step[agent.id] = self.step
            return (decision, nearby, False)

        phase1_results = list(self._executor.map(_phase1_work, self.agents))
        message_decisions = [
            (self.agents[i], phase1_results[i][0], phase1_results[i][1])
            for i in range(len(self.agents))
        ]
        skipped_count = sum(1 for r in phase1_results if r[2])
        if skipped_count:
            logger.debug(f"Step {self.step}: smart_message_skip saved {skipped_count}/{self.num_agents} LLM calls")

        # Phase 2: Send messages (using decision-time nearby agents, before movement)
        for agent, message_decision, nearby_agents in message_decisions:
            message_content = message_decision.get('message', '')
            if message_content and nearby_agents:
                logger.info(
                    f"Step {self.step}: Agent {agent.id} sends message to {len(nearby_agents)} nearby agent(s): "
                    f"\"{message_content}\""
                )
                for other_agent in nearby_agents:
                    other_agent.receive_message(agent.id, message_content, step=self.step)
                    # Log message to jsonl file
                    self._log_message(
                        from_agent_id=agent.id,
                        to_agent_id=other_agent.id,
                        message=message_content,
                        reasoning=message_decision.get('reasoning', '')
                    )

        # Phase 3: Collect action decisions from all agents (with position information and message content)
        # P2-B: Dispatch in parallel — rule-navigation agents (CPU-only) overlap LLM inference.
        #
        # Snapshot current bar occupancies for capacity-aware routing.
        # Each agent gets an identical snapshot so rule navigation can prefer less-crowded bars.
        bar_occupancies = {p['name']: len(self.get_agents_in_place(p['name'])) for p in self.places}
        for agent in self.agents:
            agent._bar_occupancies = bar_occupancies

        def _phase3_work(args):
            agent, message_decision, nearby = args
            place_status = (
                self.get_place_status(agent.current_place)
                if agent.in_place and agent.current_place else None
            )
            msg_content = message_decision.get('message', '')
            fire_info = self.get_fire_info_for_agent(agent)
            return agent.decide_action(place_status, nearby, self.step, msg_content, fire_info=fire_info)

        phase3_results = list(self._executor.map(_phase3_work, message_decisions))
        action_decisions = list(zip([a for a, _, _ in message_decisions], phase3_results))

        # Collect memory/reasoning records for batch writing
        memory_reasoning_records = [
            {
                "step": self.step,
                "id": agent.id,
                "memory": dec.get('memory', ''),
                "reasoning": dec.get('reasoning', ''),
            }
            for agent, dec in action_decisions
        ]

        # Write all memory/reasoning records in batch (more efficient than individual writes)
        self._log_memory_reasoning_batch(memory_reasoning_records)

        # Phase 4: Execute movement (after messages are sent and actions are decided)
        for agent, action_decision in action_decisions:
            if action_decision['action'] == 'move' and action_decision['direction']:
                agent.move(action_decision['direction'])

        # Update states after movement
        for agent in self.agents:
            agent.update_state(self.places)
        
        # Record statistics
        agents_in_place = len(self.get_agents_in_place())
        overall_status = self.get_place_status()
        self.stats['place_occupancy'].append(overall_status['occupancy_rate'])
        self.stats['agents_in_place'].append(agents_in_place)
        self.stats['agents_outside_place'].append(self.num_agents - agents_in_place)
        
        # Record per-place statistics
        for place in self.places:
            place_status = self.get_place_status(place['name'])
            self.stats['places'][place['name']]['occupancy'].append(place_status['occupancy_rate'])
            self.stats['places'][place['name']]['agents_in_place'].append(place_status['agents_in_place'])
        
        # Record fire statistics (count agents in any active fire radius)
        if self.fire_states:
            agents_in_any_fire = set()
            for fire in self.fire_states:
                if fire.get('active'):
                    for agent in self.agents:
                        if agent.distance_to(fire['position']) <= fire['radius']:
                            agents_in_any_fire.add(agent.id)
            self.stats['agents_in_fire_radius'].append(len(agents_in_any_fire))
        else:
            self.stats['agents_in_fire_radius'].append(0)

        # Store history
        self.history.append({
            'step': self.step,
            'place_status': overall_status,
            'agent_positions': [agent.position for agent in self.agents],
            'agents_in_place': [agent.id for agent in self.get_agents_in_place()],
            'fire_states': list(self.fire_states),
        })
        
        if self.step % LOG_INTERVAL == 0:
            place_info = ", ".join([
                f"{place['name']}: {self.get_place_status(place['name'])['agents_in_place']}"
                for place in self.places
            ])
            logger.info(
                f"Step {self.step}/{self.duration}: "
                f"{agents_in_place} agents in places ({place_info}), "
                f"{overall_status['occupancy_rate']:.1%} overall occupancy"
            )
    
    def run(self):
        """Run the full simulation"""
        logger.info("Starting simulation...")
        
        # Check Ollama connection
        if not self.llm_client.check_connection():
            logger.error("Cannot connect to Ollama. Please make sure Ollama is running.")
            return

        # Preload smart model (qwen3.5) so first fire-emergency call doesn't cold-start timeout
        if self.smart_llm_client:
            self.smart_llm_client.warmup()

        # Initialize agents
        self.initialize_agents()
        
        # Run simulation
        try:
            while self.step < self.duration:
                self.step_simulation()
        except KeyboardInterrupt:
            logger.info("Simulation interrupted by user")
        except Exception as e:
            logger.error(f"Error during simulation: {e}", exc_info=True)
        finally:
            self._executor.shutdown(wait=True)

        logger.info("Simulation completed")
    
    def get_statistics(self) -> Dict:
        """Get simulation statistics"""
        if not self.stats['place_occupancy']:
            return {}
        
        place_occupancy = np.array(self.stats['place_occupancy'])
        agents_in_place = np.array(self.stats['agents_in_place'])
        
        return {
            'mean_occupancy': float(np.mean(place_occupancy)),
            'std_occupancy': float(np.std(place_occupancy)),
            'mean_agents_in_place': float(np.mean(agents_in_place)),
            'max_agents_in_place': int(np.max(agents_in_place)),
            'min_agents_in_place': int(np.min(agents_in_place)),
            'total_steps': self.step
        }


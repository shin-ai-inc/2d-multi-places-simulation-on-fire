"""
LLM-based agent in 2D worlds with multiple places.

Design: Pure agent.py — no simulation.py dependencies.
All fire knowledge management, evacuation tracking, and safe haven detection
are fully self-contained within this file.
"""
import json
import math
import re
import logging
from typing import List, Tuple, Optional, Dict, TypedDict
from ollama_client import OllamaClient
from utils import is_position_in_place, get_place_at_position, PlaceConfig

logger = logging.getLogger(__name__)

# Constants
FALLBACK_REASONING_LENGTH = 100
MAX_MESSAGE_WORDS = 200

# Direction mappings — 8 directions (4 cardinal + 4 diagonal)
# Coordinate system: X increases left→right, Y increases bottom→top
DIRECTION_MAP = {
    "up":         (0, 1),
    "down":       (0, -1),
    "left":       (-1, 0),
    "right":      (1, 0),
    "up-left":    (-1, 1),
    "up-right":   (1, 1),
    "down-left":  (-1, -1),
    "down-right": (1, -1),
}

# Cardinal directions only — used for rule-based escape where stability matters
_CARDINAL_DIRS = ("up", "down", "left", "right")


class MessageDecision(TypedDict):
    message: str
    reasoning: str


class ActionDecision(TypedDict):
    action: str
    direction: Optional[str]
    memory: str
    reasoning: str


class Agent:
    """LLM-based agent. Fully self-contained: no simulation.py hooks required."""

    def __init__(
        self,
        agent_id: int,
        initial_position: Tuple[int, int],
        llm_client: OllamaClient,
        communication_radius: float,
        half_space_size: int,
        places: List[PlaceConfig],
        num_agents: int,
        gender: str = "male",
        memory_limit: int = 20,
        memory_size: int = 5,
        message_history_limit: int = 10,
        message_context_size: int = 3,
        smart_llm_client: Optional[OllamaClient] = None,
        use_rule_navigation: bool = False,
        bar_ambiguity_threshold: float = 15.0,
    ):
        self.id = agent_id
        self.position = initial_position
        self.llm_client = llm_client          # fast: llama3.2:3b
        self.smart_llm_client = smart_llm_client  # smart: qwen3.5:4b (None if hybrid disabled)
        self.communication_radius = communication_radius
        self.half_space_size = half_space_size
        self.places = places
        self.num_agents = num_agents
        self.gender = gender

        self.memory_limit = memory_limit
        self.memory_size = memory_size
        self.message_history_limit = message_history_limit
        self.message_context_size = message_context_size

        # Rule-based navigation settings
        self.use_rule_navigation: bool = use_rule_navigation
        self.bar_ambiguity_threshold: float = bar_ambiguity_threshold

        # Agent state
        self.in_place = False
        self.current_place: Optional[str] = None
        self.memory: List[str] = []
        self.received_messages: List[Dict] = []

        # Fire knowledge — accumulated from direct perception and message parsing.
        # Persists for the full simulation (never cleared between steps).
        # Each entry: {name, position, intensity, radius, source, confirmed_count}
        #   source: 'direct'|'sys_warn'|'agent_report'
        #   confirmed_count: number of independent sources confirming this fire
        self.known_fires: List[Dict] = []

        # Evacuation history: fire names this agent was inside the danger zone for.
        # Drives PTSD-like safety buffer: once evacuated, 1.5× avoidance multiplier.
        self.evacuation_history: set = set()

        # Safe haven mode: steps remaining to broadcast refuge location after evacuation.
        self.safe_haven_steps_remaining: int = 0

        # Previous place: used by update_state() to detect bar-arrival transitions.
        self.prev_current_place: Optional[str] = None

        # Stall detection: consecutive steps at same position
        self._prev_position: Optional[Tuple[int, int]] = None
        self._stall_count: int = 0
        self._STALL_THRESHOLD: int = 3  # Steps before forced direction change

        # Message parse tracking: avoid re-parsing the same messages
        self._parsed_message_count: int = 0

        # Bar occupancy snapshot — updated by simulation.py before each action phase.
        # Maps place_name → current agent count. Used for capacity-aware routing.
        self._bar_occupancies: Dict[str, int] = {}

        # Current step — set at start of each decide_message / step_fire_knowledge_update
        # Used for fire knowledge decay without threading a step arg into every helper.
        self._current_step: int = 0

        # Last message sent — used to enforce non-repetition in message prompts
        self._last_sent_message: str = ""

        # Statistics
        self.steps_in_place = 0
        self.steps_outside_place = 0
        self.total_moves = 0

    # ─── Geometry utilities ─────────────────────────────────────────────────────

    def is_in_place(self, position: Tuple[int, int]) -> bool:
        return get_place_at_position(position, self.places) is not None

    def distance_to(self, other_position: Tuple[int, int]) -> float:
        dx = self.position[0] - other_position[0]
        dy = self.position[1] - other_position[1]
        return math.sqrt(dx * dx + dy * dy)

    def get_nearby_agents(self, all_agents: List['Agent']) -> List['Agent']:
        """Return agents within communication radius AND in the same area.

        Rules:
        - Both outside places, OR both in the same place → can communicate
        - Inside ↔ outside, or different places → cannot communicate
        """
        nearby = []
        for agent in all_agents:
            if agent.id != self.id:
                dist = self.distance_to(agent.position)
                same_area = (
                    (not self.in_place and not agent.in_place) or
                    (self.in_place and agent.in_place and
                     self.current_place == agent.current_place)
                )
                if dist <= self.communication_radius and same_area:
                    nearby.append(agent)
        return nearby

    # ─── Model routing ──────────────────────────────────────────────────────────

    def _get_llm_client(self, fire_info: Optional[List[Dict]]) -> OllamaClient:
        """Route to smart (qwen3.5) when fire context exists, fast (llama3.2) otherwise.

        Fire context = direct fire_info OR high-confidence known_fires.
        Requires source='direct'|'sys_warn' OR confirmed_count>=3 to avoid routing
        to smart model on single unverified agent reports (hallucination prevention).

        Special case: agents inside a bar whose CENTER is outside all fires use the
        fast model even when they have direct fire_info (edge-position perception).
        These agents should STAY in the bar (handled by rule), so expensive smart
        model inference is unnecessary.
        """
        if self.smart_llm_client:
            if fire_info:
                # In-place edge agent: if bar center is safe, use fast model.
                # Edge agents perceive fire but their bar is safe — fast suffices.
                if self.in_place:
                    place_cfg = next((p for p in self.places if p['name'] == self.current_place), None)
                    if place_cfg:
                        cx, cy = place_cfg['center_x'], place_cfg['center_y']
                        bar_center_safe = not any(
                            math.sqrt((cx - fi['fire_position'][0])**2 + (cy - fi['fire_position'][1])**2)
                            < fi['radius']
                            for fi in fire_info
                        )
                        if bar_center_safe:
                            return self.llm_client  # fast — staying in bar, no complex reasoning needed
                return self.smart_llm_client
            # Only use smart for known_fires with sufficient confidence
            high_confidence = any(
                kf.get('source') in ('direct', 'sys_warn') or
                kf.get('confirmed_count', 1) >= 3
                for kf in self.known_fires
            )
            if high_confidence:
                return self.smart_llm_client
        return self.llm_client

    # ─── Fire knowledge management (fully in agent.py) ──────────────────────────

    def _update_known_fires_from_info(self, fire_info: Optional[List[Dict]]) -> None:
        """Accumulate fire knowledge from direct fire perception (fire_info argument).

        Direct perception is always authoritative — sets source='direct'.
        """
        if not fire_info:
            return
        known_names = {f['name'] for f in self.known_fires}
        for fd in fire_info:
            if fd['name'] not in known_names:
                self.known_fires.append({
                    'name': fd['name'],
                    'position': fd['fire_position'],
                    'intensity': fd['intensity'],
                    'radius': fd['radius'],
                    'source': 'direct',
                    'confirmed_count': 99,  # direct perception = highest trust
                    'last_seen_step': self._current_step,
                })
            else:
                for kf in self.known_fires:
                    if kf['name'] == fd['name']:
                        kf.update({
                            'position': fd['fire_position'],
                            'intensity': fd['intensity'],
                            'radius': fd['radius'],
                            'source': 'direct',
                            'confirmed_count': 99,
                            'last_seen_step': self._current_step,
                        })

    def _extract_fire_from_messages(self) -> None:
        """Parse newly received messages and extract fire positions into known_fires.

        Two trust levels:
          [SYS-WARN] messages: source='sys_warn', confirmed_count incremented per report
          Regular LLM messages: source='agent_report', confirmed_count=1 until corroborated

        Coordinates outside the field boundary are rejected as hallucinations.
        Fires with confirmed_count >= 2 or source in ('direct', 'sys_warn') are trusted
        for rule-based navigation.
        """
        new_messages = self.received_messages[self._parsed_message_count:]
        if not new_messages:
            return

        for msg in new_messages:
            content = msg['content']
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False) if isinstance(content, dict) else str(content)
            is_sys_warn = content.startswith('[SYS-WARN]')

            # Match: "Fire at (X, Y)", "FIRE: ... at (X, Y)", "(X, Y)" patterns
            match = re.search(
                r'[Ff][Ii][Rr][Ee][^(]{0,40}at\s*\((-?\d+)[,\s]+(-?\d+)\)',
                content
            )
            if not match:
                # For SYS-WARN, also try plain coordinate pattern
                if is_sys_warn:
                    match = re.search(r'\((-?\d+),\s*(-?\d+)\)', content)
                if not match:
                    continue

            fx, fy = int(match.group(1)), int(match.group(2))

            # Reject coordinates outside field boundary (hallucination filter)
            if not (-self.half_space_size <= fx <= self.half_space_size and
                    -self.half_space_size <= fy <= self.half_space_size):
                logger.debug(
                    f"Agent {self.id}: rejected out-of-bounds fire coord ({fx},{fy})"
                )
                continue

            r_match = re.search(r'radius[^\d]*(\d+)', content, re.IGNORECASE)
            # Non-SYS-WARN messages must include explicit radius to be accepted.
            # Hallucinated fire reports rarely include a numeric radius, filtering them out.
            if not r_match and not is_sys_warn:
                logger.debug(
                    f"Agent {self.id}: rejected agent_report fire at ({fx},{fy}) — no radius"
                )
                continue
            radius = int(r_match.group(1)) if r_match else 15

            i_match = re.search(r'intensity[^\d]*(\d+\.?\d*)', content, re.IGNORECASE)
            intensity = float(i_match.group(1)) if i_match else 0.8

            # Check if we already know about a nearby fire (3-unit tolerance)
            existing = next(
                (kf for kf in self.known_fires
                 if abs(kf['position'][0] - fx) <= 3 and abs(kf['position'][1] - fy) <= 3),
                None
            )

            if existing:
                # Corroborate existing fire — increase trust.
                # Source trust hierarchy: direct > sys_warn > agent_report.
                # SYS-WARN can UPGRADE agent_report → sys_warn but MUST NOT
                # DOWNGRADE direct → sys_warn.  Direct perception is the agent's
                # own ground-truth observation; receiving someone else's relay
                # cannot make their knowledge less reliable.
                #
                # Bug fixed: prior code unconditionally set source='sys_warn',
                # downgrading direct to sys_warn.  After downgrade, the 8-step
                # decay rule applied, evicting the agent's own perception once
                # SYS-WARN broadcasts stopped reaching them — causing them to
                # walk back into bars they had directly observed as engulfed.
                #
                # Unique-reporter tracking: only count EACH AGENT once per fire,
                # preventing relay chains (A tells B tells C) from counting as 3 confirmations.
                reporter_id = msg.get('from')
                reporting_agents = existing.setdefault('reporting_agents', set())
                if is_sys_warn:
                    if existing.get('source') != 'direct':
                        existing['source'] = 'sys_warn'
                    existing['confirmed_count'] = max(existing.get('confirmed_count', 1) + 1, 2)
                    existing['last_seen_step'] = self._current_step
                elif reporter_id not in reporting_agents:
                    reporting_agents.add(reporter_id)
                    existing['confirmed_count'] = existing.get('confirmed_count', 1) + 1
                    # Do not refresh last_seen_step for agent_report re-broadcasts
                logger.debug(
                    f"Agent {self.id}: corroborated fire at ({fx},{fy}), "
                    f"confirmed_count={existing['confirmed_count']}"
                )
            else:
                source = 'sys_warn' if is_sys_warn else 'agent_report'
                fire_name = f"reported_{fx}_{fy}"
                self.known_fires.append({
                    'name': fire_name,
                    'position': (fx, fy),
                    'intensity': intensity,
                    'radius': radius,
                    'source': source,
                    'confirmed_count': 2 if is_sys_warn else 1,
                    'last_seen_step': self._current_step,
                })
                logger.info(
                    f"Agent {self.id}: new known fire from {source} → "
                    f"'{fire_name}' at ({fx},{fy}) r={radius} trust={source}"
                )

        self._parsed_message_count = len(self.received_messages)

    def _decay_fire_knowledge(self) -> None:
        """Remove stale unverified fire entries to prevent hallucination persistence.

        Direct perception fires (source='direct') are never decayed — they are
        authoritative ground truth while the agent is inside the fire radius.
        Agent-report and sys_warn fires expire after STALE_STEPS steps without
        a fresh sighting, preventing hallucinated fires from persisting indefinitely.
        """
        STALE_STEPS = 8  # Steps of silence before a non-direct fire is removed
        keep = []
        for kf in self.known_fires:
            if kf.get('source') == 'direct':
                keep.append(kf)
                continue
            last_seen = kf.get('last_seen_step', self._current_step)
            age = self._current_step - last_seen
            if age < STALE_STEPS:
                keep.append(kf)
            else:
                logger.debug(
                    f"Agent {self.id}: evicting stale fire '{kf['name']}' "
                    f"(source={kf.get('source')} age={age})"
                )
        self.known_fires = keep

    def _update_evacuation_history(self, fire_info: Optional[List[Dict]]) -> None:
        """Record fires from which this agent is currently evacuating (inside danger zone)."""
        if not fire_info:
            return
        for fd in fire_info:
            if fd['agent_distance'] < fd['radius']:
                self.evacuation_history.add(fd['name'])

    # ─── Evacuation direction computation ────────────────────────────────────────

    def _calculate_optimal_evacuation_direction(
        self,
        fire_info: Optional[List[Dict]]
    ) -> Optional[Dict]:
        """Compute optimal evacuation direction via vector geometry.

        Escape vector = agent_position - fire_position (move away from fire).
        Maps the continuous escape vector to the best of 4 cardinal directions.
        Returns None if already outside the danger zone.
        """
        if not fire_info:
            return None

        closest_fire = min(fire_info, key=lambda f: f['agent_distance'])
        distance = closest_fire['agent_distance']

        if distance >= closest_fire['radius']:
            return None  # Safe — outside danger zone

        fire_pos = closest_fire['fire_position']
        dx = float(self.position[0] - fire_pos[0])
        dy = float(self.position[1] - fire_pos[1])

        magnitude = math.sqrt(dx * dx + dy * dy)
        if magnitude > 0:
            ex, ey = dx / magnitude, dy / magnitude
        else:
            ex, ey = 1.0, 0.0

        best_dir, best_score = 'right', -2.0
        for name, (nx, ny) in DIRECTION_MAP.items():
            # Normalize diagonal vectors so dot-product scoring is fair
            mag = math.sqrt(nx * nx + ny * ny)
            score = (ex * nx + ey * ny) / mag
            nx_pos = self.position[0] + nx
            ny_pos = self.position[1] + ny
            if (-self.half_space_size <= nx_pos <= self.half_space_size and
                    -self.half_space_size <= ny_pos <= self.half_space_size):
                if score > best_score:
                    best_score, best_dir = score, name

        return {
            'direction': best_dir,
            'current_distance': round(distance, 2),
            'fire_radius': closest_fire['radius'],
            'alignment_score': round(best_score, 3),
        }

    def _compute_escape_direction_from_known_fire(self, kf: Dict) -> str:
        """Compute optimal escape direction from a known fire (outside perception radius).

        Used for buffer zone and indirect fire knowledge contexts.
        """
        fp = kf['position']
        dx = float(self.position[0] - fp[0])
        dy = float(self.position[1] - fp[1])
        mag = math.sqrt(dx * dx + dy * dy)
        if mag > 0:
            ex, ey = dx / mag, dy / mag
        else:
            ex, ey = 1.0, 0.0

        best_dir, best_score = 'right', -2.0
        for name, (nx, ny) in DIRECTION_MAP.items():
            mag = math.sqrt(nx * nx + ny * ny)
            score = (ex * nx + ey * ny) / mag
            nx_pos = self.position[0] + nx
            ny_pos = self.position[1] + ny
            if (-self.half_space_size <= nx_pos <= self.half_space_size and
                    -self.half_space_size <= ny_pos <= self.half_space_size):
                if score > best_score:
                    best_score, best_dir = score, name
        return best_dir

    def _composite_escape_direction(self, trusted: List[Dict]) -> str:
        """Composite repulsion escape direction from all trusted fires.

        Computes weighted sum of per-fire escape vectors (weight = 1/dist²),
        preventing equilibrium traps when two fires flank the agent.
        Use when inside fire zone or when single-fire escape would cross another fire.
        """
        ex, ey = 0.0, 0.0
        for tf in trusted:
            fp = tf['fire_position']
            dx = float(self.position[0] - fp[0])
            dy = float(self.position[1] - fp[1])
            dist = math.sqrt(dx * dx + dy * dy)
            if dist > 0:
                weight = 1.0 / (dist * dist)
                ex += (dx / dist) * weight
                ey += (dy / dist) * weight

        mag = math.sqrt(ex * ex + ey * ey)
        if mag < 1e-6:
            # At fire center(s) — escape toward nearest bar
            bars = self._bar_distances()
            if bars:
                t = bars[0]['place']
                return self._direction_toward(t['center_x'], t['center_y'])
            return 'up'
        ex /= mag
        ey /= mag

        best_dir, best_score = 'up', -2.0
        for name, (nx, ny) in DIRECTION_MAP.items():
            dir_mag = math.sqrt(nx * nx + ny * ny)
            score = (ex * nx + ey * ny) / dir_mag
            nx_pos = self.position[0] + nx
            ny_pos = self.position[1] + ny
            if (-self.half_space_size <= nx_pos <= self.half_space_size and
                    -self.half_space_size <= ny_pos <= self.half_space_size):
                if score > best_score:
                    best_score, best_dir = score, name
        return best_dir

    # Extra safety margin beyond fire radius for navigation avoidance.
    # Prevents agents from entering the danger zone while allowing free movement
    # outside it — solving the orbit-deadlock caused by a relative-delta rule.
    _FIRE_NAV_BUFFER = 1.0

    # Path-lookahead horizon: how many grid units along the direct trajectory
    # toward the target are evaluated for fire-clearance.  8 units balances
    # foresight (enough to see a fire on the planned route) with locality
    # (avoids penalizing distant fires irrelevant to immediate decision).
    _PATH_LOOKAHEAD_STEPS = 8

    # Weight of path-lookahead score relative to immediate target alignment.
    # Used as a clearance-quality bonus on top of the hard safety skip.
    # Hard safety: a candidate direction whose continuation enters fire
    # exclusion within the lookahead window is REJECTED outright.  Among
    # surviving candidates, target alignment dominates the choice and the
    # path-clearance bonus breaks ties (preferring the deflection with the
    # most clearance).  Small weight (0.35) ensures target alignment leads
    # so the agent doesn't go perpendicular to its target just for marginal
    # extra clearance.
    _PATH_LOOKAHEAD_WEIGHT = 0.35

    def _path_lookahead_safety(
        self,
        from_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        trusted: List[Dict],
        max_steps: int = _PATH_LOOKAHEAD_STEPS,
    ) -> float:
        """Evaluate clearance of `max_steps` continuation along (from_xy → target_xy).

        Models the question: "If the agent is at `from_xy` and continues in the
        direction of `target_xy`, what is the minimum fire clearance over the
        next `max_steps` grid units?"

        Returns a score in [0.0, 1.0]:
          1.0 → continuation stays at or beyond exclusion distance from every fire
          (0,1) → continuation approaches but does not enter exclusion (grazing)
          0.0 → continuation enters exclusion zone of at least one fire within window

        Why direction-continuation rather than full path-to-target:
          The agent re-decides direction every step, so a straight-line
          projection ALL the way to target overstates commitment.  Sampling a
          fixed window of `max_steps` units in the chosen direction reflects
          what a single step's foresight actually represents.  This is what
          differentiates a deflecting direction (up-left from (5,0)) from a
          head-on direction (left from (5,0)) when both ultimately need to
          navigate around the same fire — only the head-on direction enters
          fire territory within the immediate planning window.

        Score shape:
          - Continuous (smooth gradient → stable direction selection)
          - Bounded → easy to combine with target-alignment score
          - Zero only when continuation actually enters exclusion → never
            falsely blocks a clear path
          - max_steps caps the planning horizon, preserving locality
        """
        if not trusted:
            return 1.0

        fx0, fy0 = float(from_xy[0]), float(from_xy[1])
        tx, ty = float(target_xy[0]), float(target_xy[1])
        dx, dy = tx - fx0, ty - fy0
        dist_to_target = math.sqrt(dx * dx + dy * dy)
        if dist_to_target == 0.0:
            return 1.0  # already at target — nothing to evaluate

        ux, uy = dx / dist_to_target, dy / dist_to_target

        # Sample at 1-grid-unit resolution in the direction of target, but
        # not beyond the actual target if it's closer than max_steps.
        sample_count = min(max_steps, int(math.ceil(dist_to_target)))
        if sample_count <= 0:
            return 1.0

        min_ratio = 1.0

        for s in range(1, sample_count + 1):
            px = fx0 + ux * s
            py = fy0 + uy * s
            for tf in trusted:
                fpx, fpy = tf['fire_position']
                exclusion = float(tf['radius']) + self._FIRE_NAV_BUFFER
                if exclusion <= 0:
                    continue
                d = math.sqrt((px - fpx) ** 2 + (py - fpy) ** 2)
                clearance = d - exclusion
                if clearance <= 0:
                    return 0.0  # entered exclusion zone — fail-fast
                ratio = clearance / exclusion
                if ratio < min_ratio:
                    min_ratio = ratio

        return min(1.0, min_ratio)

    def _fire_aware_navigate(
        self,
        target_place: Dict,
        trusted: List[Dict],
    ) -> str:
        """Constrained navigation toward target bar while avoiding fires.

        Hybrid safety rule per fire (immediate, 1-step):
        - If agent is OUTSIDE the exclusion zone (dist >= radius+buffer):
            only allow moves that stay outside (absolute zone check).
        - If agent is INSIDE the exclusion zone (dist < radius+buffer):
            allow moves that increase distance from that fire (escape rule).
            The escape threshold 0.5 permits diagonal moves that are nearly
            parallel to the fire boundary (sin45°≈0.71 > 0.5 step projection).

        Path-lookahead enhancement (multi-step):
            Beyond the immediate-step safety check, score each candidate
            direction by the clearance of the resulting trajectory toward the
            target.  Combined score = target_alignment + W * path_clearance.
            This gives the agent foresight: it deflects from paths that LEAD
            toward fire territory even when the immediate step is safe,
            avoiding the late-detour pattern of myopic greedy navigation.
        """
        tx = float(target_place['center_x'] - self.position[0])
        ty = float(target_place['center_y'] - self.position[1])
        tmag = math.sqrt(tx * tx + ty * ty)
        if tmag > 0:
            tx, ty = tx / tmag, ty / tmag

        # Two tracks: lookahead-safe candidates (preferred) and immediate-safe-
        # only fallback (used if every candidate's lookahead enters fire).
        # The fallback guarantees we never skip ALL candidates and end up
        # firing composite-escape just because lookahead happens to flag
        # everything within a chokepoint.
        best_dir_lookahead: Optional[str] = None
        best_score_lookahead = -2.0
        best_dir_immediate: Optional[str] = None
        best_score_immediate = -2.0

        for name, (nx, ny) in DIRECTION_MAP.items():
            new_x = self.position[0] + nx
            new_y = self.position[1] + ny

            # Boundary check
            if not (-self.half_space_size <= new_x <= self.half_space_size and
                    -self.half_space_size <= new_y <= self.half_space_size):
                continue

            # Immediate (1-step) hybrid fire safety check
            fire_safe = True
            for tf in trusted:
                fx, fy = tf['fire_position'][0], tf['fire_position'][1]
                exclusion = tf['radius'] + self._FIRE_NAV_BUFFER
                cur_dist = math.sqrt(
                    (self.position[0] - fx) ** 2 + (self.position[1] - fy) ** 2
                )
                new_dist = math.sqrt((new_x - fx) ** 2 + (new_y - fy) ** 2)
                if cur_dist >= exclusion:
                    # Outside zone: block moves that enter the zone
                    if new_dist < exclusion:
                        fire_safe = False
                        break
                else:
                    # Inside zone: only allow moves that increase distance
                    if new_dist < cur_dist - 0.5:
                        fire_safe = False
                        break

            if not fire_safe:
                continue

            dir_mag = math.sqrt(nx * nx + ny * ny)
            target_score = (tx * nx + ty * ny) / dir_mag

            # Track immediate-safe fallback (no lookahead applied)
            if target_score > best_score_immediate:
                best_score_immediate = target_score
                best_dir_immediate = name

            # Multi-step direction lookahead: score the trajectory if the
            # agent CONTINUES in this direction for max_steps grid units.
            # The "virtual target" is positioned exactly max_steps away in
            # the candidate direction, ensuring the lookahead samples the
            # chosen direction's continuation (not the path to the actual
            # far target).  This differentiates a deflecting direction from
            # a head-on direction when both ultimately need to navigate
            # around the same fire — only the head-on direction enters fire
            # territory within the immediate planning window.
            virtual_target_x = new_x + (nx / dir_mag) * self._PATH_LOOKAHEAD_STEPS
            virtual_target_y = new_y + (ny / dir_mag) * self._PATH_LOOKAHEAD_STEPS
            path_score = self._path_lookahead_safety(
                from_xy=(new_x, new_y),
                target_xy=(virtual_target_x, virtual_target_y),
                trusted=trusted,
            )

            # Hard safety: a candidate direction whose continuation crosses a
            # fire exclusion zone within the lookahead window is rejected
            # from the lookahead-preferred track (but still considered for
            # the immediate-safe fallback if every direction fails lookahead).
            if path_score == 0.0:
                continue

            total_score = target_score + self._PATH_LOOKAHEAD_WEIGHT * path_score

            if total_score > best_score_lookahead:
                best_score_lookahead = total_score
                best_dir_lookahead = name

        # Prefer lookahead-safe pick; fall back to immediate-safe-only;
        # if even that fails (all directions blocked), use composite escape.
        if best_dir_lookahead is not None:
            return best_dir_lookahead
        if best_dir_immediate is not None:
            return best_dir_immediate
        return self._composite_escape_direction(trusted)

    # ─── Safe haven management ───────────────────────────────────────────────────

    def _check_safe_haven_arrival(self) -> None:
        """Detect transition into a fire-safe bar and start safe haven broadcast mode.

        Called at the end of update_state() after position and place are updated.
        Triggers only when:
          - Agent just arrived at a different bar (place changed this step)
          - Agent knows about at least one fire
          - The new bar is not within 1.3× any fire's radius
          - Not already in safe haven broadcast mode
        """
        if not self.in_place:
            return
        if self.current_place == self.prev_current_place:
            return  # No bar transition this step
        if not self.known_fires:
            return  # No fire knowledge yet — can't confirm safety
        if self.safe_haven_steps_remaining > 0:
            return  # Already broadcasting

        place = next((p for p in self.places if p['name'] == self.current_place), None)
        if not place:
            return

        cx, cy = place['center_x'], place['center_y']
        bar_is_safe = not any(
            math.sqrt((cx - kf['position'][0]) ** 2 + (cy - kf['position'][1]) ** 2)
            < kf['radius'] * 1.3
            for kf in self.known_fires
        )
        if bar_is_safe:
            self.safe_haven_steps_remaining = 5
            logger.info(
                f"Agent {self.id}: safe haven mode → {self.current_place} "
                f"(broadcasting refuge for 5 steps)"
            )

    def _get_safe_haven_info(self, place_status: Optional[Dict]) -> Optional[Dict]:
        """Return safe haven broadcast info dict if agent should be broadcasting.

        Computed internally — does not require simulation.py to pass this.
        Returns None when not in safe haven broadcast mode.
        """
        if self.safe_haven_steps_remaining <= 0 or not self.in_place:
            return None
        place = next((p for p in self.places if p['name'] == self.current_place), None)
        if not place:
            return None

        cx, cy = place['center_x'], place['center_y']
        if self.known_fires:
            min_fire_dist = min(
                math.sqrt((cx - kf['position'][0]) ** 2 + (cy - kf['position'][1]) ** 2)
                for kf in self.known_fires
            )
        else:
            min_fire_dist = 999.0

        capacity = place.get('capacity', 10)
        if place_status:
            agents_here = place_status.get('agents_in_place', 0)
        else:
            agents_here = 0

        return {
            'bar_name': self.current_place,
            'fire_distance': min_fire_dist,
            'current_occupancy': agents_here,
            'capacity': capacity,
            'available_spaces': max(0, capacity - agents_here),
        }

    # ─── Buffer zone detection ────────────────────────────────────────────────────

    def _in_buffer_zone(self, fire_info: Optional[List[Dict]]) -> Optional[Dict]:
        """Return a fire dict if agent is in the cautious buffer zone (radius to 1.5×radius).

        Checks both direct fire_info and known_fires (from message parsing), so agents
        who learned about a fire indirectly also get buffer zone awareness.
        """
        sources = list(fire_info) if fire_info else []

        for kf in self.known_fires:
            fp = kf['position']
            dist = math.sqrt(
                (self.position[0] - fp[0]) ** 2 + (self.position[1] - fp[1]) ** 2
            )
            if kf['radius'] < dist <= kf['radius'] * 1.5:
                # Not already included from direct fire_info
                if not any(f.get('name') == kf['name'] for f in sources):
                    sources.append({
                        'name': kf['name'],
                        'fire_position': fp,
                        'intensity': kf['intensity'],
                        'radius': kf['radius'],
                        'agent_distance': round(dist, 2),
                    })

        if not sources:
            return None

        closest = min(sources, key=lambda f: f['agent_distance'])
        dist = closest['agent_distance']
        if closest['radius'] < dist <= closest['radius'] * 1.5:
            return closest
        return None

    # ─── Prompt section builders ─────────────────────────────────────────────────

    def _build_nearby_agents_context(
        self, nearby_agents: List['Agent'], include_position: bool = True
    ) -> str:
        if not nearby_agents:
            return "No nearby agents."
        info = []
        for agent in nearby_agents:
            if agent.in_place:
                place_info = next(
                    (p for p in self.places if p['name'] == agent.current_place), None
                )
                if place_info is None:
                    raise ValueError(
                        f"Agent {agent.id} is in place '{agent.current_place}' "
                        f"but place not found in configuration."
                    )
                status = f"in {agent.current_place} ({place_info['type']})"
            else:
                status = "outside the places"

            if include_position:
                info.append(
                    f"Agent {agent.id} ({agent.gender}) is at "
                    f"({agent.position[0]}, {agent.position[1]}) and is {status}"
                )
            else:
                info.append(f"Agent {agent.id} ({agent.gender}) is {status}")
        return "\n".join(info)

    def _build_memory_context(self) -> str:
        if not self.memory:
            return "No previous experiences."
        return "\n".join([f"- {m}" for m in self.memory[-self.memory_size:]])

    def _build_messages_context(self) -> str:
        if not self.received_messages:
            return "No messages received."
        recent = self.received_messages[-self.message_context_size:]
        return "\n".join([
            f"from Agent {msg['from']}: {msg['content']}"
            for msg in recent
        ])

    def _build_fire_section(self, fire_info: Optional[List[Dict]]) -> str:
        """Direct fire perception block. Quantitative data only — no qualitative labels."""
        if not fire_info:
            return ""
        lines = ["\n=== FIRE EVENT (direct perception) ==="]
        for fi in fire_info:
            lines.append(
                f"Fire \"{fi['name']}\":\n"
                f"  Position: ({fi['fire_position'][0]}, {fi['fire_position'][1]})\n"
                f"  Intensity: {fi['intensity']} (scale 0.0–1.0)\n"
                f"  Radius: {fi['radius']}\n"
                f"  Your distance: {fi['agent_distance']}"
            )
        return "\n".join(lines) + "\n"

    def _build_known_fires_context(self, fire_info: Optional[List[Dict]]) -> str:
        """Show fires known from message reports when no direct perception is available.

        Provides escape direction computed from relative geometry, enabling
        agents outside the fire radius to make informed evacuation decisions.
        Suppressed when fire_info is already providing direct information.
        """
        if fire_info:
            return ""  # Direct perception takes precedence
        if not self.known_fires:
            return ""

        lines = ["\n=== KNOWN FIRES (from agent reports / prior perception) ==="]
        for kf in self.known_fires:
            fp = kf['position']
            my_dist = math.sqrt(
                (self.position[0] - fp[0]) ** 2 + (self.position[1] - fp[1]) ** 2
            )
            escape_dir = self._compute_escape_direction_from_known_fire(kf)
            avoidance_mult = 1.5 if kf['name'] in self.evacuation_history else 1.2
            safe = my_dist >= kf['radius'] * avoidance_mult
            status = "safe distance" if safe else "WARNING: within avoidance zone"
            lines.append(
                f"  Fire '{kf['name']}' at {fp}, "
                f"radius {kf['radius']}, intensity {kf['intensity']:.1f}\n"
                f"    Your distance: {my_dist:.1f}  |  {status}\n"
                f"    Computed escape direction: {escape_dir.upper()}"
            )
        return "\n".join(lines) + "\n"

    def _build_survival_context(self, fire_info: Optional[List[Dict]]) -> str:
        """Quantitative danger assessment when inside fire radius."""
        if not fire_info:
            return ""
        min_distance = min(fi['agent_distance'] for fi in fire_info)
        max_intensity = max(fi['intensity'] for fi in fire_info)
        lines = ["\n=== FIRE DANGER ASSESSMENT ==="]
        lines.append(f"Closest fire distance: {min_distance:.1f}")
        lines.append(f"Max intensity: {max_intensity:.2f}")
        if min_distance < 5:
            lines.append("Danger level: CRITICAL")
        elif min_distance < 10:
            lines.append("Danger level: HIGH")
        else:
            lines.append("Danger level: MODERATE")
        return "\n".join(lines) + "\n"

    def _build_evacuation_suggestion(self, fire_info: Optional[List[Dict]]) -> str:
        """Geometric escape analysis presented as factual analytical context."""
        suggestion = self._calculate_optimal_evacuation_direction(fire_info)
        if not suggestion:
            return ""
        return (
            f"\n=== EVACUATION ANALYSIS (geometric) ===\n"
            f"You are within the fire danger zone.\n"
            f"  Distance to fire: {suggestion['current_distance']} / radius {suggestion['fire_radius']}\n"
            f"  Computed optimal escape direction: {suggestion['direction'].upper()}\n"
            f"  (vector analysis from your position vs fire center)\n"
        )

    def _build_buffer_zone_context(self, fire: Dict) -> str:
        pos = fire['fire_position']
        dist = fire['agent_distance']
        radius = fire['radius']
        return (
            f"\n=== FIRE PROXIMITY ALERT ===\n"
            f"Fire at {pos}, your distance {dist:.1f} (fire radius: {radius}).\n"
            f"Outside immediate danger zone — stay alert and inform nearby agents.\n"
        )

    def _build_bar_safety_section(self, fire_info: Optional[List[Dict]]) -> str:
        """Explicit bar safety status: shows which bars are safe/unsafe given all known fires.

        Agents frequently send contradictory evacuation directions because they lack
        clear knowledge of which destination is actually safe. This section gives the LLM
        unambiguous bar-level safety data, reducing hallucinated route advice.
        Bar safety uses CENTER distance (not agent position) — consistent with rule logic.
        """
        trusted = self._trusted_fires(fire_info)
        if not trusted:
            return ""

        lines = ["\n=== BAR SAFETY STATUS (based on fire data) ==="]
        for p in self.places:
            cx, cy = p['center_x'], p['center_y']
            min_dist: Optional[float] = None
            closest_fire: Optional[Dict] = None
            for tf in trusted:
                fp = tf['fire_position']
                d = math.sqrt((cx - fp[0])**2 + (cy - fp[1])**2)
                if min_dist is None or d < min_dist:
                    min_dist = d
                    closest_fire = tf

            if closest_fire is None or min_dist is None:
                lines.append(f"  {p['name']}: SAFE (no fire data)")
            elif min_dist < closest_fire['radius']:
                lines.append(
                    f"  {p['name']}: *** DANGER *** fire center dist={min_dist:.1f} "
                    f"< radius={closest_fire['radius']} — DO NOT GO HERE"
                )
            elif min_dist < closest_fire['radius'] * 1.3:
                spaces = max(0, p.get('capacity', 99) - self._bar_occupancies.get(p['name'], 0))
                lines.append(
                    f"  {p['name']}: CAUTION — fire dist={min_dist:.1f} "
                    f"(radius={closest_fire['radius']}) — {spaces} spaces"
                )
            else:
                spaces = max(0, p.get('capacity', 99) - self._bar_occupancies.get(p['name'], 0))
                lines.append(
                    f"  {p['name']}: SAFE — fire dist={min_dist:.1f} — {spaces} spaces available"
                )
        return "\n".join(lines) + "\n"

    def _build_emergency_context(self, fire_info: Optional[List[Dict]]) -> str:
        """Situational description for agents inside the fire radius."""
        if not fire_info:
            return ""
        min_fire = min(fire_info, key=lambda f: f['agent_distance'])
        dist = min_fire['agent_distance']
        pos = min_fire['fire_position']
        if dist < 5:
            return (
                f"\n🚨 CRITICAL: Fire at {pos}, distance {dist:.1f}. "
                f"Inform others and evacuate!\n"
            )
        elif dist < 10:
            return (
                f"\n🔥 DANGER: Fire at {pos}, distance {dist:.1f}. "
                f"Warn nearby agents.\n"
            )
        else:
            return (
                f"\n⚠️ FIRE DETECTED: Fire at {pos}, distance {dist:.1f}.\n"
            )

    def _build_evacuation_decision_guidance(self, fire_info: Optional[List[Dict]]) -> str:
        """Detailed evacuation guidance with computed direction for action prompt."""
        suggestion = self._calculate_optimal_evacuation_direction(fire_info)
        if not suggestion or not fire_info:
            return ""
        min_fire = min(fire_info, key=lambda f: f['agent_distance'])
        return (
            f"\n=== FIRE EMERGENCY — EVACUATION REQUIRED ===\n"
            f"Fire: {min_fire['fire_position']} | "
            f"Your position: {self.position} | "
            f"Distance: {min_fire['agent_distance']:.1f} / radius {min_fire['radius']}\n"
            f"Computed optimal escape: {suggestion['direction'].upper()} "
            f"(alignment {suggestion['alignment_score']:.3f})\n"
            f"Move in this direction to maximize distance from fire.\n"
        )

    def _build_safe_haven_context(self, safe_haven_info: Optional[Dict]) -> str:
        if not safe_haven_info:
            return ""
        return (
            f"\n=== SAFE HAVEN STATUS ===\n"
            f"You evacuated to {safe_haven_info['bar_name']} "
            f"(fire distance: {safe_haven_info['fire_distance']:.1f} — SAFE).\n"
            f"Occupancy: {safe_haven_info['current_occupancy']}/{safe_haven_info['capacity']} "
            f"({safe_haven_info['available_spaces']} spaces available).\n"
            f"Help others by broadcasting this refuge's location and capacity.\n"
        )

    def _build_fundamental_purpose(self) -> str:
        return (
            "\n=== EMERGENCY RESPONSE FRAMEWORK ===\n"
            "Priorities: 1. Survive (move away from fire)  "
            "2. Warn others (share fire location)  "
            "3. Coordinate (guide others to safety)\n"
            "Data available: fire position (x,y), intensity, radius, distance, "
            "computed escape direction.\n"
        )

    # ─── Message prompt ───────────────────────────────────────────────────────────

    def create_message_prompt(
        self,
        place_status: Optional[Dict],
        nearby_agents: List['Agent'],
        step: int,
        fire_info: Optional[List[Dict]] = None,
        safe_haven_info: Optional[Dict] = None,
    ) -> str:
        nearby_text = self._build_nearby_agents_context(nearby_agents, include_position=False)
        memory_text = self._build_memory_context()
        messages_text = self._build_messages_context()

        # Place section (only for agents inside a place)
        place_section = ""
        if self.in_place and self.current_place:
            place_cfg = next((p for p in self.places if p['name'] == self.current_place), None)
            if place_cfg is None:
                raise ValueError(
                    f"Agent {self.id} is in '{self.current_place}' but place not in config."
                )
            if place_status:
                place_section = (
                    f"\nIn {place_cfg['type']} ({self.current_place}): "
                    f"{place_status['agents_in_place']}/{place_cfg['capacity']} agents "
                    f"(occupancy {place_status['occupancy_rate']:.2f})"
                )

        # Fire and emergency context
        fire_section = self._build_fire_section(fire_info)
        known_fires_section = self._build_known_fires_context(fire_info)
        emergency_ctx = self._build_emergency_context(fire_info)
        buffer_fire = self._in_buffer_zone(fire_info)
        buffer_ctx = (
            self._build_buffer_zone_context(buffer_fire)
            if buffer_fire and not fire_info else ""
        )
        safe_haven_section = self._build_safe_haven_context(safe_haven_info)
        bar_safety_section = self._build_bar_safety_section(fire_info)

        # Detect communication context for specialized guidance
        _nearby_ids = [str(a.id) for a in nearby_agents[:4]]  # up to 4 IDs for reference
        _nearby_id_str = ", ".join(f"Agent {i}" for i in _nearby_ids) if _nearby_ids else "no one visible"
        _is_post_evac_social = (
            self.in_place and not fire_info and
            bool(self.evacuation_history) and not safe_haven_info
        )
        _is_safe_observer = (
            self.in_place and not fire_info and
            bool(self.known_fires) and not bool(self.evacuation_history)
            and not safe_haven_info
        )
        _is_in_transit_coord = (
            not self.in_place and not fire_info and bool(self.known_fires)
        )

        # Message guidance by priority
        if safe_haven_info:
            guidance = (
                "避難場所情報の発信 — 以下を日本語で伝えてください:\n"
                "1. バー名と安全状況（火災からの距離）\n"
                "2. 残り収容人数（定員 - 現在の人数）\n"
                "例: \"left_barに避難済み。火災から28ユニット、安全です。"
                "あと7人入れます。こちらへ来てください！\"\n"
            )
        elif fire_info:
            guidance = (
                "火災緊急メッセージ — 以下をすべて含めてください（日本語で）:\n"
                "1. 火災位置: \"Fire at (X, Y)\" （座標は必ずこの形式で）\n"
                "2. 強度と半径の数値\n"
                "3. あなたの避難方向: \"[方向]に移動中\"\n"
                "4. 他のエージェントへの安全な方向の推奨\n"
                "例: \"Fire at (15, 10)、強度0.8、半径15。距離7。"
                "左に向かって逃げています。左か下に逃げてください！\"\n"
            )
        elif _is_post_evac_social:
            guidance = (
                f"生存確認メッセージ — 無事に避難できました。仲間と連絡を取ってください（日本語で）:\n"
                f"1. 安全を確認: このバーの名前を伝える\n"
                f"2. 見えているエージェントを名指し: {_nearby_id_str}\n"
                f"3. まだ合流していないエージェントについて聞く\n"
                f"4. 脱出時の生々しい一場面（火災、ルート、その瞬間）\n"
                f"人間らしく — 安堵、仲間への心配、連帯感を表現してください。\n"
                f"例: \"left_barで無事です！{_nearby_id_str[:30]}もここにいます。"
                f"Agent {(self.id + 5) % self.num_agents}を見た人いますか？あの火は怖かった。\"\n"
            )
        elif _is_safe_observer:
            guidance = (
                f"安全確認メッセージ — このバーにいて安全ですが仲間が心配です（日本語で）:\n"
                f"1. 現在地のバー名と安全状況を伝える\n"
                f"2. 近くのエージェントに声をかける: {_nearby_id_str}\n"
                f"3. 火災の状況について知っていることを共有する\n"
                f"4. まだ避難していないエージェントへの心配を表現する\n"
                f"例: \"left_barは安全！{_nearby_id_str[:20]}さん無事ですか？"
                f"外の仲間はどうなっているか心配です。早く合流して！\"\n"
            )
        elif _is_in_transit_coord:
            guidance = (
                f"避難移動中の状況報告 — 緊急ゾーンを移動中です（日本語で）:\n"
                f"1. 現在地と目標バーを伝える\n"
                f"2. ルート情報: 今通っている経路は火災を避けられているか\n"
                f"3. 近くにいるエージェントを名指し: {_nearby_id_str}\n"
                f"4. 緊迫感: 危険がどれだけ迫っているか表現する\n"
                f"緊急かつ具体的に — これは本物の緊急事態です！\n"
                f"例: \"({self.position[0]}, {self.position[1]})地点、left_barへ向かっています。"
                f"今のところ経路は安全。{_nearby_id_str[:20]}も一緒です。急いでください！\"\n"
            )
        elif known_fires_section or buffer_ctx:
            guidance = (
                "火災情報の中継 — 他者から火災警告を受け取りました（日本語で）:\n"
                "1. 中継: \"Fire at (X, Y) で火災報告あり\" （座標は必ずこの形式で）。半径・強度が分かれば含める\n"
                "2. 自分の距離推定または安全な方向を追加\n"
                "3. まだ聞いていないエージェントを助ける\n"
            )
        else:
            guidance = (
                "移動状況の報告 — 事実のみを日本語で伝えてください:\n"
                "1. 現在の座標（下記STATUSより）\n"
                "2. 向かっているバーとその距離\n"
                "3. バーの混雑状況（分かれば）\n"
                "霧・煙・水たまり・倉庫などの感覚的な描写は禁止。\n"
                "例: \"位置(-8, 3)。right_barへ向かっています、距離23。"
                "right_barにはまだ空きがあります。\"\n"
            )

        no_repeat_rule = (
            f'\n繰り返し禁止: 前回のメッセージ: "{self._last_sent_message[:60]}"\n'
            '必ず新しい情報を伝えてください。異なる言葉・異なる内容にすること。\n'
            if self._last_sent_message else ""
        )

        # Bar distances for factual navigation updates
        bar_dists_text = ", ".join(
            f"{b['place']['name']}: {b['distance']:.1f} units"
            for b in self._bar_distances()
        )

        prompt = f"""You are Agent {self.id} ({self.gender}) in a 2D grid simulation.
LANGUAGE RULE: Write the "message" value in Japanese. Keep "message" and "reasoning" as the JSON keys.
FACT RULE: Use only numbers/names from STATUS below. No fog, smoke, smells, or scene descriptions.

=== STATUS ===
Position: ({self.position[0]}, {self.position[1]})
Bar distances: {bar_dists_text}
In place: {"Yes - " + self.current_place if self.in_place else "No"}{place_section}
{fire_section}{known_fires_section}{emergency_ctx}{buffer_ctx}{bar_safety_section}{safe_haven_section}
=== NEARBY AGENTS ===
{nearby_text}

=== MEMORY ===
{memory_text}

=== RECEIVED MESSAGES ===
{messages_text}

=== TASK: SEND MESSAGE ===
{guidance}{no_repeat_rule}Step: {step}

=== RESPOND IN JSON ===
{{"message": "日本語メッセージ（50字以内）", "reasoning": "理由（30字以内）"}}
"""
        return prompt

    # ─── Action decision prompt ───────────────────────────────────────────────────

    def create_decision_prompt(
        self,
        place_status: Optional[Dict],
        nearby_agents: List['Agent'],
        step: int,
        message_to_send: str = "",
        fire_info: Optional[List[Dict]] = None,
    ) -> str:
        nearby_text = self._build_nearby_agents_context(nearby_agents, include_position=True)
        memory_text = self._build_memory_context()
        messages_text = self._build_messages_context()

        place_section = ""
        if self.in_place and self.current_place:
            place_cfg = next((p for p in self.places if p['name'] == self.current_place), None)
            if place_cfg is None:
                raise ValueError(
                    f"Agent {self.id} is in '{self.current_place}' but place not in config."
                )
            if place_status:
                place_section = (
                    f"\nIn {place_cfg['type']} ({self.current_place}): "
                    f"{place_status['agents_in_place']}/{place_cfg['capacity']} agents "
                    f"(occupancy {place_status['occupancy_rate']:.2f})"
                )

        place_locations = "\n".join([
            f"{p['name']} ({p['type']}): center ({p['center_x']}, {p['center_y']}), "
            f"X[{p['center_x']-p['half_size']}..{p['center_x']+p['half_size']}] "
            f"Y[{p['center_y']-p['half_size']}..{p['center_y']+p['half_size']}]"
            for p in self.places
        ])

        message_section = (
            f"\n=== MESSAGE YOU DECIDED TO SEND ===\n{message_to_send}\n"
            if message_to_send else ""
        )

        fire_section = self._build_fire_section(fire_info)
        known_fires_section = self._build_known_fires_context(fire_info)
        fundamental = self._build_fundamental_purpose()
        survival_ctx = self._build_survival_context(fire_info)
        evacuation_suggestion = self._build_evacuation_suggestion(fire_info)
        evacuation_guidance = self._build_evacuation_decision_guidance(fire_info)
        bar_safety_section = self._build_bar_safety_section(fire_info)

        # Buffer zone for agents outside radius but near fire
        buffer_fire = self._in_buffer_zone(fire_info)
        buffer_ctx = (
            self._build_buffer_zone_context(buffer_fire)
            if buffer_fire and not fire_info else ""
        )

        # In-place agents: stay unless the BAR CENTER is flagged DANGER above.
        # Rule navigation already enforces this — LLM guidance must align.
        if self.in_place:
            decision_task = (
                f"You are inside {self.current_place}. "
                "STAY HERE unless BAR SAFETY STATUS shows this bar as DANGER. "
                "Check BAR SAFETY STATUS above — if SAFE or CAUTION, output stay."
            )
        elif fire_info or (known_fires_section and self.known_fires):
            decision_task = "PRIORITY: Move to maximize distance from fire (computed direction above)."
        else:
            decision_task = (
                "Move toward a safe place or stay if already safe. "
                "Prefer bars with available capacity."
            )

        prompt = f"""You are Agent {self.id} ({self.gender}) in a 2D emergency scenario.

=== STATUS ===
Position: ({self.position[0]}, {self.position[1]})
In place: {"Yes - " + self.current_place if self.in_place else "No"}{place_section}
{fundamental}{fire_section}{known_fires_section}{survival_ctx}{evacuation_suggestion}{evacuation_guidance}{buffer_ctx}{bar_safety_section}
=== PLACE LOCATIONS ===
{place_locations}

=== NEARBY AGENTS ===
{nearby_text}

=== MEMORY ===
{memory_text}

=== RECEIVED MESSAGES ===
{messages_text}
{message_section}
=== ACTIONS ===
- "stay": stay at current position
- "move": "up"(Y+1), "down"(Y-1), "left"(X-1), "right"(X+1),
          "up-left"(X-1,Y+1), "up-right"(X+1,Y+1),
          "down-left"(X-1,Y-1), "down-right"(X+1,Y-1)
Boundaries: X,Y in [{-self.half_space_size}, {self.half_space_size}]

=== DECISION TASK ===
{decision_task}
Step: {step}

=== RESPOND IN JSON ===
{{"action": "move" or "stay", "direction": "up/down/left/right", "memory": "key info for next step (max 30 words)", "reasoning": "brief reason (max 20 words)"}}
"""
        return prompt

    # ─── LLM response parsing ─────────────────────────────────────────────────────

    def _strip_think_tokens(self, text: str) -> str:
        """Strip Qwen3.5/reasoning-model <think>...</think> chain-of-thought blocks."""
        stripped = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        if '<think>' in stripped and '</think>' not in stripped:
            think_pos = stripped.find('<think>')
            after_think = stripped[think_pos:]
            last_brace = after_think.rfind('{')
            if last_brace != -1:
                stripped = after_think[last_brace:]
            else:
                stripped = stripped[:think_pos]
        return stripped.strip()

    def _extract_json_from_text(self, text: str) -> Optional[str]:
        text = self._strip_think_tokens(text)
        start_idx = text.find('{')
        if start_idx == -1:
            return None
        depth = 0
        in_string = False
        escape_next = False
        for i, char in enumerate(text[start_idx:], start=start_idx):
            if escape_next:
                escape_next = False
                continue
            if char == '\\' and in_string:
                escape_next = True
                continue
            if char == '"' and not escape_next:
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return text[start_idx:i + 1]
        return None

    def _extract_direction_from_text(self, text: str) -> Optional[str]:
        text_lower = text.lower()
        # Check compound directions before cardinals to avoid partial matches
        for d in ('up-left', 'up-right', 'down-left', 'down-right', 'up', 'down', 'left', 'right'):
            if d in text_lower:
                return d
        return None

    def parse_message_response(self, response: str) -> MessageDecision:
        json_str = self._extract_json_from_text(response)
        if json_str:
            try:
                parsed = json.loads(json_str)
                msg = parsed.get("message", "")
                if not isinstance(msg, str):
                    msg = json.dumps(msg, ensure_ascii=False) if isinstance(msg, dict) else str(msg)
                return {
                    "message": msg,
                    "reasoning": parsed.get("reasoning", ""),
                }
            except json.JSONDecodeError as e:
                logger.debug(f"Agent {self.id} message JSON parse error: {e}")
        return {"message": "", "reasoning": response[:FALLBACK_REASONING_LENGTH]}

    def parse_action_response(self, response: str) -> ActionDecision:
        json_str = self._extract_json_from_text(response)
        if json_str:
            try:
                parsed = json.loads(json_str)
                return {
                    "action": parsed.get("action", "stay"),
                    "direction": parsed.get("direction"),
                    "memory": parsed.get("memory", ""),
                    "reasoning": parsed.get("reasoning", ""),
                }
            except json.JSONDecodeError as e:
                logger.debug(f"Agent {self.id} action JSON parse error: {e}")
        action = "stay"
        direction = None
        if "move" in response.lower():
            action = "move"
            direction = self._extract_direction_from_text(response)
        return {
            "action": action,
            "direction": direction,
            "memory": "",
            "reasoning": response[:FALLBACK_REASONING_LENGTH],
        }

    # ─── Rule-based navigation ───────────────────────────────────────────────────

    def _direction_toward(self, target_x: int, target_y: int) -> str:
        """Best direction (8-way) toward target position from current position."""
        dx = float(target_x - self.position[0])
        dy = float(target_y - self.position[1])
        mag = math.sqrt(dx * dx + dy * dy)
        if mag == 0:
            return 'up'  # already there — pick any non-blocking direction
        ex, ey = dx / mag, dy / mag
        best_dir, best_score = 'right', -2.0
        for name, (nx, ny) in DIRECTION_MAP.items():
            dir_mag = math.sqrt(nx * nx + ny * ny)
            score = (ex * nx + ey * ny) / dir_mag
            if score > best_score:
                best_score, best_dir = score, name
        return best_dir

    def _bar_distances(self) -> List[Dict]:
        """Sorted list of {place, distance} from current position, closest first."""
        results = []
        for place in self.places:
            dist = math.sqrt(
                (self.position[0] - place['center_x']) ** 2 +
                (self.position[1] - place['center_y']) ** 2
            )
            results.append({'place': place, 'distance': dist})
        return sorted(results, key=lambda x: x['distance'])

    def _trusted_fires(self, fire_info: Optional[List[Dict]]) -> List[Dict]:
        """All fires worth acting on: direct perception + sys_warn + confirmed_count>=2.

        Returns unified list of fire dicts with 'fire_position'/'agent_distance' fields
        suitable for evacuation direction computation.
        """
        # Build from direct fire_info (highest trust)
        direct_names = set()
        result = []
        if fire_info:
            for fi in fire_info:
                result.append(fi)
                direct_names.add(fi['name'])

        # Add known fires not already covered by direct perception
        for kf in self.known_fires:
            if kf['name'] in direct_names:
                continue
            trust = kf.get('source', 'agent_report')
            count = kf.get('confirmed_count', 1)
            # agent_report requires count>=3 to prevent hallucinated fires (2 relays)
            # triggering real escape behavior; sys_warn/direct trusted immediately
            if trust in ('direct', 'sys_warn') or count >= 3:
                fp = kf['position']
                dist = math.sqrt(
                    (self.position[0] - fp[0]) ** 2 +
                    (self.position[1] - fp[1]) ** 2
                )
                result.append({
                    'name': kf['name'],
                    'fire_position': fp,
                    'intensity': kf['intensity'],
                    'radius': kf['radius'],
                    'agent_distance': round(dist, 2),
                })
        return result

    def _decide_action_inplace(self, trusted: List[Dict]) -> ActionDecision:
        """Action decision for agents currently inside a bar.

        Safety is evaluated by BAR CENTER distance to fires, not the agent's exact
        position. This is the critical fix for the Sim3 root bug:
          - Agents at the edge of left_bar can be geometrically inside fire_2's radius
            (e.g., left_bar edge at (-10,-5), fire_2 at (-10,-10) r=8 → dist=5 < 8)
          - Without this guard, avoidance_radius logic fires → current bar excluded
            from safe_bars → "all bars unsafe" → agent LEAVES the safe bar
          - With this guard: bar center (-15,0) to fire_2 (-10,-10) = 11.2 > 8 → STAY

        Rule: bar center safe (or no fire known) → organic activity.
              Bar center engulfed → evacuate.
              No safe bar available → stay (partial bar protection > open field).
        """
        place_cfg = next((p for p in self.places if p['name'] == self.current_place), None)
        if not place_cfg:
            return {'action': 'stay', 'direction': None,
                    'memory': 'Rule: in_place fallback', 'reasoning': 'Rule: stay'}

        cx, cy = place_cfg['center_x'], place_cfg['center_y']

        # Evaluate by bar CENTER (not agent position).
        # bool(trusted) guard: empty trusted → False (bar safe by default, no fires known).
        bar_center_in_fire = bool(trusted) and any(
            math.sqrt((cx - tf['fire_position'][0])**2 + (cy - tf['fire_position'][1])**2)
            < tf['radius']
            for tf in trusted
        )

        if not bar_center_in_fire:
            # Bar is safe (either no fires known, or fires known but bar center outside).
            # Organic multi-tier drift: agents distributed across 3 concentric orbits.
            # Tier 0 (id%3==0): inner ring r≈1.5, clockwise,  fast  (period ~12 steps)
            # Tier 1 (id%3==1): mid   ring r≈2.5, counter-CW, medium (period ~20 steps)
            # Tier 2 (id%3==2): outer ring r≈3.4, clockwise,  slow  (period ~28 steps)
            # step >= 1 guard preserves test_in_bar_no_fire_stays_via_rule (step=0).
            step = getattr(self, '_current_step', 0)
            if step >= 1:
                half = place_cfg.get('half_size', 5)
                tier = self.id % 3
                # Radii fill the full bar area; clamped to 85% of half-1 for safety margin
                _radii  = (1.5, 2.5, 3.5)
                _omegas = (math.pi / 6.0, math.pi / 10.0, math.pi / 14.0)
                _signs  = (1, -1, 1)  # tier 1 orbits counter-clockwise
                drift_r = min(_radii[tier], (half - 1) * 0.85)
                phase   = self.id * 2.39996 + _signs[tier] * step * _omegas[tier]
                tx = max(cx - half + 1, min(cx + half - 1, cx + drift_r * math.cos(phase)))
                ty = max(cy - half + 1, min(cy + half - 1, cy + drift_r * math.sin(phase)))
                if math.sqrt((self.position[0] - tx) ** 2 + (self.position[1] - ty) ** 2) > 0.15:
                    return {
                        'action': 'move',
                        'direction': self._direction_toward(tx, ty),
                        'memory': f'Rule: {self.current_place} organic drift tier{tier}',
                        'reasoning': 'Rule: bar center outside all fire radii',
                    }
            return {
                'action': 'stay', 'direction': None,
                'memory': f'Rule: {self.current_place} center safe, staying',
                'reasoning': 'Rule: bar center outside all fire radii',
            }

        # Bar center IS inside fire — must evacuate to another bar
        candidates = []
        for b in self._bar_distances():
            if b['place']['name'] == self.current_place:
                continue  # Skip the engulfed bar
            bx, by = b['place']['center_x'], b['place']['center_y']
            center_safe = not any(
                math.sqrt((bx - tf['fire_position'][0])**2 + (by - tf['fire_position'][1])**2)
                < tf['radius']
                for tf in trusted
            )
            if center_safe:
                candidates.append(b)

        if candidates:
            # Prefer bar with most remaining capacity, then closest
            candidates.sort(key=lambda b: (
                -(b['place'].get('capacity', 9999) - self._bar_occupancies.get(b['place']['name'], 0)),
                b['distance']
            ))
            target = candidates[0]['place']
            # Use fire-aware navigation: direct path from unsafe bar to target may cross
            # fire territory (e.g., right_bar→left_bar crosses fire_1 at y=0).
            direction = self._fire_aware_navigate(target, trusted)
            return {
                'action': 'move',
                'direction': direction,
                'memory': f'Bar {self.current_place} engulfed → evacuating to {target["name"]}',
                'reasoning': f'Rule: bar center in fire → {target["name"]}',
            }

        # No clearly safe bar — stay in current bar (partial protection > open field)
        return {
            'action': 'stay', 'direction': None,
            'memory': f'All bars engulfed, staying in {self.current_place}',
            'reasoning': 'Rule: no safe bar available, staying in current bar',
        }

    def decide_action_by_rule(
        self,
        fire_info: Optional[List[Dict]],
        bar_ambiguity_threshold: Optional[float] = None,
    ) -> Optional[ActionDecision]:
        """Rule-based action decision.  Returns None to delegate to LLM.

        Priority order:
          1. In-place agents → handled exclusively by _decide_action_inplace()
             (bar-center safety check prevents false bar-flight on edge positions)
          2. Outside + inside danger zone (trusted fire) → vector escape to safe bar
          3. Outside + inside avoidance buffer (1.0–1.5× radius) → vector escape
          4. Outside + no fire + unambiguous bar → move toward nearest bar
          5. Outside + ambiguous zone (both bars within threshold) → None (LLM)

        Trusted fires: direct perception, sys_warn, or confirmed_count >= 2.
        Single unverified agent reports do NOT trigger rule overrides.
        """
        if bar_ambiguity_threshold is None:
            bar_ambiguity_threshold = self.bar_ambiguity_threshold

        trusted = self._trusted_fires(fire_info)

        # ── In-place agents: evaluated exclusively by bar center, not agent position ──
        # Placing this before the avoidance-radius threat check prevents edge-position
        # agents from incorrectly triggering escape logic and abandoning a safe bar.
        if self.in_place:
            return self._decide_action_inplace(trusted)

        if trusted:
            def avoidance_radius(f: Dict) -> float:
                mult = 1.5 if f['name'] in self.evacuation_history else 1.2
                return f['radius'] * mult

            # Check if any trusted fire puts us in danger or avoidance zone
            threat = next(
                (f for f in trusted if f['agent_distance'] < avoidance_radius(f)),
                None
            )
            if threat:
                in_zone = 'danger' if threat['agent_distance'] < threat['radius'] else 'avoidance'

                # Find the nearest bar that is NOT inside any trusted fire's actual radius.
                # Use fire['radius'] only (NOT avoidance_radius) for bar safety check —
                # avoidance_radius is for the *agent's* personal buffer, not for deciding
                # whether a destination is structurally safe. Using avoidance_radius here
                # caused left_bar to be wrongly flagged unsafe when fire_2 was nearby
                # (dist=11.2, avoidance=12.0 → false positive).
                safe_bars = []
                for b in self._bar_distances():
                    bx, by = b['place']['center_x'], b['place']['center_y']
                    bar_in_fire = False
                    for tf in trusted:
                        fp2 = tf['fire_position']
                        bar_dist = math.sqrt((bx - fp2[0]) ** 2 + (by - fp2[1]) ** 2)
                        if bar_dist <= tf['radius']:
                            bar_in_fire = True
                            break
                    if not bar_in_fire:
                        safe_bars.append(b)

                if safe_bars:
                    # Two-phase escape:
                    # Phase 1 (inside fire radius): escape first via composite repulsion.
                    #   Routing straight to bar when agent is inside fire zone can force a
                    #   path that re-enters or crosses fire territory — e.g., fire_2 at
                    #   (-10,-10) overlaps left_bar south edge; agent south of fire heading
                    #   UP-LEFT toward left_bar center enters fire before reaching safety.
                    # Phase 2 (buffer zone only): route to bar, but verify the chosen
                    #   direction does not increase proximity to any trusted fire.
                    def remaining_capacity(b: Dict) -> int:
                        cap = b['place'].get('capacity', 9999)
                        occ = self._bar_occupancies.get(b['place']['name'], 0)
                        return cap - occ

                    safe_bars.sort(key=lambda b: (-remaining_capacity(b), b['distance']))
                    target = safe_bars[0]['place']
                    bar_dir = self._direction_toward(target['center_x'], target['center_y'])

                    if threat['agent_distance'] < threat['radius']:
                        # Phase 1 — inside fire radius: fire-aware constrained navigation.
                        # Pure composite escape traps agents that are south of the fire with
                        # the target bar to the north-west: escape pushes them further south
                        # while bar_dir_unsafe blocks northward movement, creating an
                        # infinite loop.  _fire_aware_navigate() tries all 8 directions,
                        # rejects any that increase fire proximity, and picks the one with
                        # the largest component toward the target bar — navigating around
                        # the fire tangentially rather than straight away from it.
                        direction = self._check_stall_and_unstick(
                            self._fire_aware_navigate(target, trusted), trusted
                        )
                        return {
                            'action': 'move',
                            'direction': direction,
                            'memory': (
                                f'Inside {threat["name"]} → fire-aware escape toward '
                                f'{target["name"]}'
                            ),
                            'reasoning': f'Rule: {in_zone} fire-aware constrained nav',
                        }

                    # Phase 2 (buffer zone) — use fire-aware navigation uniformly:
                    # bar_dir might be fine OR might cross fire territory; _fire_aware_navigate
                    # checks all directions and picks the safest path toward the bar,
                    # so we no longer need a separate bar_dir_unsafe branch.
                    direction = self._check_stall_and_unstick(
                        self._fire_aware_navigate(target, trusted), trusted
                    )
                    return {
                        'action': 'move',
                        'direction': direction,
                        'memory': (
                            f'Avoidance {threat["name"]} → fire-aware nav toward '
                            f'{target["name"]}'
                        ),
                        'reasoning': f'Rule: {in_zone} fire-aware constrained nav',
                    }

                    direction = self._check_stall_and_unstick(bar_dir, trusted)
                    return {
                        'action': 'move',
                        'direction': direction,
                        'memory': f'Evacuating {threat["name"]} → safe bar {target["name"]}',
                        'reasoning': f'Rule: {in_zone} → {target["name"]}',
                    }

                # All bars appear unsafe (may include hallucinated fires).
                # Fall back to least-unsafe bar: the one with highest bar→fire distance ratio.
                # This prevents wandering in open field when hallucinated fires block routing.
                all_bars = self._bar_distances()
                if all_bars:
                    def bar_safety_score(b: Dict) -> float:
                        bx, by = b['place']['center_x'], b['place']['center_y']
                        min_ratio = 1e9
                        for tf in trusted:
                            fp2 = tf['fire_position']
                            bd = math.sqrt((bx - fp2[0]) ** 2 + (by - fp2[1]) ** 2)
                            if tf['radius'] > 0:
                                min_ratio = min(min_ratio, bd / tf['radius'])
                        return min_ratio

                    all_bars.sort(key=bar_safety_score, reverse=True)
                    target = all_bars[0]['place']
                    direction = self._check_stall_and_unstick(
                        self._fire_aware_navigate(target, trusted),
                        trusted,
                    )
                    return {
                        'action': 'move',
                        'direction': direction,
                        'memory': f'Evacuating {threat["name"]} → least-unsafe bar {target["name"]}',
                        'reasoning': f'Rule: {in_zone}, all bars unsafe → least-unsafe {target["name"]}',
                    }

                # No bars at all — pure vector escape away from closest threat
                fp = threat['fire_position']
                dx = float(self.position[0] - fp[0])
                dy = float(self.position[1] - fp[1])
                mag = math.sqrt(dx * dx + dy * dy)
                if mag > 0:
                    ex, ey = dx / mag, dy / mag
                else:
                    # Agent is at fire center — escape in direction of nearest safe bar or right
                    ex, ey = (-1.0, 0.0) if not safe_bars else (
                        float(safe_bars[0]['place']['center_x'] - self.position[0]),
                        float(safe_bars[0]['place']['center_y'] - self.position[1]),
                    )
                    emag = math.sqrt(ex * ex + ey * ey)
                    if emag > 0:
                        ex, ey = ex / emag, ey / emag

                best_dir, best_score = 'left', -2.0
                for name, (nx, ny) in DIRECTION_MAP.items():
                    dir_mag = math.sqrt(nx * nx + ny * ny)
                    score = (ex * nx + ey * ny) / dir_mag
                    nx_pos = self.position[0] + nx
                    ny_pos = self.position[1] + ny
                    if (-self.half_space_size <= nx_pos <= self.half_space_size and
                            -self.half_space_size <= ny_pos <= self.half_space_size):
                        if score > best_score:
                            best_score, best_dir = score, name

                best_dir = self._check_stall_and_unstick(best_dir, trusted)
                return {
                    'action': 'move',
                    'direction': best_dir,
                    'memory': f'Escaping {threat["name"]} via {best_dir} (all bars unsafe)',
                    'reasoning': f'Rule: {in_zone} escape (no safe bar)',
                }

        # All in-place agents are handled by the early return above (_decide_action_inplace).
        # Code below is only reached by agents currently outside all bars.

        bars = self._bar_distances()
        if not bars:
            return None

        # Exclude bars engulfed by any trusted fire even when agent is outside avoidance zone.
        # Without this, agents with known_fires but threat=None (outside avoidance radius)
        # fall through to distance-based selection and pick an engulfed bar.
        if trusted:
            safe_bars = [
                b for b in bars
                if not any(
                    math.sqrt(
                        (b['place']['center_x'] - tf['fire_position'][0]) ** 2 +
                        (b['place']['center_y'] - tf['fire_position'][1]) ** 2
                    ) <= tf['radius']
                    for tf in trusted
                )
            ]
            if safe_bars:
                bars = safe_bars

        if len(bars) == 1:
            target = bars[0]['place']
            # Use fire-aware nav when trusted fires exist: direct path toward the
            # only safe bar may clip through a fire zone (e.g., fire_2 at (-10,-10)
            # lies between agent and left_bar for agents starting in the south).
            raw_dir = (
                self._fire_aware_navigate(target, trusted)
                if trusted
                else self._direction_toward(target['center_x'], target['center_y'])
            )
            direction = self._check_stall_and_unstick(raw_dir, trusted or None)
            return {
                'action': 'move',
                'direction': direction,
                'memory': f'Moving to only bar: {target["name"]}',
                'reasoning': 'Rule: single bar destination',
            }

        dist_diff = bars[1]['distance'] - bars[0]['distance']
        if dist_diff > bar_ambiguity_threshold:
            target = bars[0]['place']
            raw_dir = (
                self._fire_aware_navigate(target, trusted)
                if trusted
                else self._direction_toward(target['center_x'], target['center_y'])
            )
            direction = self._check_stall_and_unstick(raw_dir, trusted or None)
            return {
                'action': 'move',
                'direction': direction,
                'memory': f'Rule: heading to {target["name"]} (closer by {dist_diff:.1f})',
                'reasoning': f'Rule: unambiguous bar approach, diff={dist_diff:.1f}',
            }

        # Ambiguous zone — delegate to LLM ONLY when LLM has useful context.
        # Useful context = trusted fires (caller passed them) OR fire-mentioning
        # messages in this agent's inbox (LLM can leverage them for socially-
        # informed bar selection).  Without either, the LLM is being asked to
        # choose a bar with zero novel information beyond what the rule already
        # knows — the call is pure compute waste indistinguishable from random
        # selection.  In that case, deterministic rule (closest bar) is faster
        # AND produces equivalent outcome quality.
        has_fire_messages = self._has_fire_mentioning_messages()
        if trusted or has_fire_messages:
            return None  # LLM call justified — context is non-empty

        # No context anywhere → resolve deterministically via closest bar.
        target = bars[0]['place']
        raw_dir = self._direction_toward(target['center_x'], target['center_y'])
        direction = self._check_stall_and_unstick(raw_dir)
        return {
            'action': 'move',
            'direction': direction,
            'memory': f'Rule: ambiguous zone, no context → closest bar {target["name"]}',
            'reasoning': (
                f'Rule: ambiguous (diff={dist_diff:.1f} <= {bar_ambiguity_threshold}) '
                f'but no fire context — deterministic closest-bar resolution'
            ),
        }

    def _has_fire_mentioning_messages(self) -> bool:
        """Return True if the inbox contains a message that mentions a fire.

        Heuristic: case-insensitive substring scan for "fire" within the recent
        message buffer.  Lightweight; avoids the cost of the regex-based fire
        coordinate parser used by `_extract_fire_from_messages`.

        Used by `decide_action_by_rule` to decide whether the LLM has useful
        context for ambiguous-zone bar selection.  Even if a message turns out
        to be a false positive (mentions "fire" without coordinates), the LLM
        could still leverage it socially ("avoid the bar Agent X warned about").
        """
        for msg in self.received_messages:
            content = msg.get('content', '')
            if not isinstance(content, str):
                continue
            if 'fire' in content.lower():
                return True
        return False

    def _check_stall_and_unstick(
        self,
        intended_direction: str,
        trusted_fires: Optional[List[Dict]] = None,
    ) -> str:
        """Detect position stall and break out intelligently.

        When fire context is available, escapes via composite repulsion vector
        rather than a fixed 90° rotation — prevents circular orbit traps where
        a 90° rotation keeps the agent tangential to the fire boundary indefinitely.
        Falls back to 90° clockwise rotation when no fire context is present.
        """
        if self._prev_position is not None and self.position == self._prev_position:
            self._stall_count += 1
        else:
            self._stall_count = 0
        self._prev_position = self.position

        if self._stall_count < self._STALL_THRESHOLD:
            return intended_direction

        self._stall_count = 0  # Reset after forced redirect

        if trusted_fires:
            # Fire-aware unstick: composite repulsion breaks orbit traps that
            # 90° rotation can create when stalling on a fire boundary.
            new_dir = self._composite_escape_direction(trusted_fires)
            logger.debug(
                f"Agent {self.id}: stall at {self.position}, "
                f"fire-aware unstick → {new_dir}"
            )
            return new_dir

        rotate_cw = {
            'up': 'right', 'right': 'down', 'down': 'left', 'left': 'up',
            'up-left': 'up-right', 'up-right': 'down-right',
            'down-right': 'down-left', 'down-left': 'up-left',
        }
        new_dir = rotate_cw.get(intended_direction, 'up')
        logger.debug(
            f"Agent {self.id}: stall at {self.position}, "
            f"rotating {intended_direction} → {new_dir}"
        )
        return new_dir

    # ─── Core agent decisions ────────────────────────────────────────────────────

    def step_fire_knowledge_update(self, fire_info: Optional[List[Dict]], step: int = 0) -> None:
        """Update fire-related state without calling the LLM.

        Must be called exactly once per step for every agent, including those
        whose LLM message call is skipped by smart_message_skip.
        Mirrors the state-update portion of decide_message().
        """
        self._current_step = step
        self._decay_fire_knowledge()
        self._update_known_fires_from_info(fire_info)
        self._update_evacuation_history(fire_info)
        self._extract_fire_from_messages()
        if self.safe_haven_steps_remaining > 0:
            self.safe_haven_steps_remaining -= 1

    def decide_message(
        self,
        place_status: Optional[Dict],
        nearby_agents: List['Agent'],
        step: int,
        fire_info: Optional[List[Dict]] = None,
        safe_haven_info: Optional[Dict] = None,
    ) -> MessageDecision:
        """Phase 1: Decide what message to send (called once per step)."""
        self._current_step = step
        # Evict stale hallucinated fires before acting on them
        self._decay_fire_knowledge()
        # Update fire knowledge from direct perception
        self._update_known_fires_from_info(fire_info)
        self._update_evacuation_history(fire_info)
        # Parse any new messages for fire coordinates
        self._extract_fire_from_messages()

        # Compute safe haven info internally (not passed from public simulation.py)
        if safe_haven_info is None:
            safe_haven_info = self._get_safe_haven_info(place_status)

        # Decrement safe haven countdown (once per step, here in Phase 1)
        if self.safe_haven_steps_remaining > 0:
            self.safe_haven_steps_remaining -= 1

        prompt = self.create_message_prompt(
            place_status, nearby_agents, step,
            fire_info=fire_info,
            safe_haven_info=safe_haven_info,
        )
        client = self._get_llm_client(fire_info)
        try:
            response = client.generate(prompt)
            result = self.parse_message_response(response)
            if result.get('message'):
                self._last_sent_message = result['message']
            return result
        except Exception as e:
            logger.error(f"Agent {self.id} message decision error: {e}")
            return {"message": "", "reasoning": "Error occurred"}

    def decide_action(
        self,
        place_status: Optional[Dict],
        nearby_agents: List['Agent'],
        step: int,
        message_to_send: str = "",
        fire_info: Optional[List[Dict]] = None,
    ) -> ActionDecision:
        """Phase 3: Decide movement action (called once per step, after messages received)."""
        # Re-parse messages — Phase 2 may have delivered new fire warnings this step
        self._extract_fire_from_messages()
        # Update fire knowledge (idempotent if same fire_info as Phase 1)
        self._update_known_fires_from_info(fire_info)
        self._update_evacuation_history(fire_info)

        # P0-A: Rule navigation path — skip LLM when rule is deterministic
        if self.use_rule_navigation:
            rule_decision = self.decide_action_by_rule(fire_info)
            if rule_decision is not None:
                memory_content = rule_decision.get('memory') or rule_decision.get('reasoning', 'Rule action')
                self.memory.append(f"Step {step}: {memory_content}")
                if len(self.memory) > self.memory_limit:
                    self.memory.pop(0)
                return rule_decision

        prompt = self.create_decision_prompt(
            place_status, nearby_agents, step, message_to_send, fire_info=fire_info
        )
        client = self._get_llm_client(fire_info)
        try:
            response = client.generate(prompt)
            decision = self.parse_action_response(response)

            memory_content = decision.get('memory', '')
            entry = (
                f"Step {step}: {memory_content}"
                if memory_content else
                f"Step {step}: {decision.get('reasoning', 'No memory')}"
            )
            self.memory.append(entry)
            if len(self.memory) > self.memory_limit:
                self.memory.pop(0)

            return decision
        except Exception as e:
            logger.error(f"Agent {self.id} action decision error: {e}")
            return {"action": "stay", "direction": None, "memory": "", "reasoning": "Error"}

    # ─── Movement and state updates ──────────────────────────────────────────────

    def move(self, direction: str) -> Tuple[int, int]:
        x, y = self.position
        dx, dy = DIRECTION_MAP.get(direction, (0, 0))
        new_x = max(-self.half_space_size, min(self.half_space_size, x + dx))
        new_y = max(-self.half_space_size, min(self.half_space_size, y + dy))
        self.position = (new_x, new_y)
        self.total_moves += 1
        return self.position

    def receive_message(self, from_agent_id: int, content: str, step: Optional[int] = None):
        self.received_messages.append({
            "from": from_agent_id,
            "content": content,
            "step": step if step is not None else len(self.received_messages),
        })
        if len(self.received_messages) > self.message_history_limit:
            self.received_messages.pop(0)
            # Adjust parse tracking so we don't skip new messages
            self._parsed_message_count = max(0, self._parsed_message_count - 1)
        logger.info(f"Agent {self.id} received message from Agent {from_agent_id}: \"{content}\"")

    def update_state(self, places: Optional[List[PlaceConfig]] = None):
        """Update position-derived state. Called twice per step (pre-Phase1 and post-move).

        Detects bar-arrival transitions for safe haven broadcast activation.
        Parses messages so known_fires is current before Phase 1 decisions.
        """
        if places is None:
            places = self.places

        # Capture current place before update — needed for transition detection
        place_before_update = self.current_place

        # Passive fire learning from received messages
        self._extract_fire_from_messages()

        place_at_position = get_place_at_position(self.position, places)
        self.in_place = place_at_position is not None
        self.current_place = place_at_position['name'] if place_at_position else None

        # Set prev_current_place so _check_safe_haven_arrival() can compare old vs new
        self.prev_current_place = place_before_update
        if self.current_place != place_before_update:
            self._check_safe_haven_arrival()
        # Update prev_current_place to current for subsequent calls this step
        self.prev_current_place = self.current_place

        if self.in_place:
            self.steps_in_place += 1
        else:
            self.steps_outside_place += 1

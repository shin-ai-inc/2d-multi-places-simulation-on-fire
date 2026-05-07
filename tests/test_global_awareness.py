"""
TDD: Global Fire Awareness Tracking (t-wada style — RED first)

Self-critique observation that motivated this fix:
  Sim8/9/10 variance: 2.95 / 3.87 / 1.48 min — a 2.6× spread on identical
  code, driven entirely by random initial agent positions creating different
  evacuation topologies.

  Sim9's slow case: 370 LLM messages vs Sim10's 134.  Cause: agents moved
  through evolving local neighborhoods.  The current saturation check is
  spatial-only — "do MY current nearby agents lack info I have?".  When
  agents move, new neighbors enter range; those new neighbors haven't been
  individually informed by THIS sender, so saturation says "not saturated"
  → LLM called → message count balloons.

  But globally, 80%+ of agents already know about the fire (fire_1 has
  been propagating since step 35 via SYS-WARN).  The new neighbor will
  be informed via SYS-WARN within a few steps — the LLM relay is
  redundant at the system level.

The principle, in one sentence:
  "An agent's communication is novel only if the SYSTEM lacks the
   information, not just if a particular neighbor lacks it."

Fix:
  Track per-fire global awareness count.  Skip LLM when EVERY fire the
  sender knows is globally well-known (≥80% of agents have it in their
  known_fires).  Below threshold, broadcast remains useful (info still
  spreading).  Above threshold, redundancy at system level → skip.

Why "essential":
  Reduces variance.  A high-quality optimization isn't just faster on
  best case — it's PREDICTABLE.  Hackathon evaluators care about typical
  performance, not best-case lottery.  Variance reduction is the next
  most-important objective once correctness and best-case are solid.

Invariants:
  - Spatial saturation continues to apply (still skip if local neighbors
    all know; new check is ADDITIONAL).
  - When a NEW fire emerges, global awareness starts low → LLM not skipped
    → info propagates fast.
  - Direct perception still works (always populates known_fires regardless).
"""
import sys
import os
import math
sys.path.insert(0, os.path.dirname(__file__))

from unittest.mock import MagicMock
from agent import Agent
from utils import PlaceConfig


def make_agent(position, agent_id=0):
    places = [
        PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                    half_size=5, capacity=12),
        PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                    half_size=5, capacity=10),
    ]
    client = MagicMock()
    client.generate.return_value = '{"message":"test","reasoning":"mock"}'
    return Agent(
        agent_id=agent_id,
        initial_position=position,
        llm_client=client,
        communication_radius=5,
        half_space_size=25,
        places=places,
        num_agents=15,
        gender="male",
    )


def fire_kf(name, position):
    return {
        'name': name, 'position': position, 'intensity': 0.5, 'radius': 8,
        'source': 'sys_warn', 'confirmed_count': 2, 'last_seen_step': 50,
    }


class MinimalSimulation:
    """Stub for testing global awareness logic.  Mirrors the attributes that
    the real Simulation class initializes in __init__ that this test suite
    exercises via Simulation method calls."""
    def __init__(self, num_agents=15):
        self.places = [
            PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                        half_size=5, capacity=12),
            PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                        half_size=5, capacity=10),
        ]
        self.communication_radius = 5
        self.step = 60
        self.num_agents = num_agents
        self.agents = []
        # Tests reference fire_1 at (15,10), fire_2 at (-10,-10), and an
        # arbitrary 'reported_widely' at (10,5) for corroboration scenario.
        # All must appear in fire_states for canonical mapping to assign a
        # canonical ID and have the awareness check work as documented.
        self.fire_states = [
            {'name': 'fire_1', 'position': (15, 10), 'intensity': 0.8,
             'radius': 15, 'start_step': 1, 'active': True},
            {'name': 'fire_2', 'position': (-10, -10), 'intensity': 0.5,
             'radius': 8, 'start_step': 1, 'active': True},
            {'name': 'reported_widely', 'position': (10, 5), 'intensity': 0.5,
             'radius': 8, 'start_step': 1, 'active': True},
        ]
        self.use_immediate_warnings = True
        self._sys_warn_sent: dict = {}
        self._SYS_WARN_COOLDOWN = 4
        self._fire_awareness: dict = {}
        self._GLOBAL_AWARENESS_THRESHOLD = 0.80
        self._CANONICAL_POSITION_TOLERANCE = 3

    def _canonical_fire_id(self, kf):
        from simulation import Simulation
        return Simulation._canonical_fire_id(self, kf)

    def _agent_canonical_fire_set(self, agent):
        from simulation import Simulation
        return Simulation._agent_canonical_fire_set(self, agent)

    def get_fire_info_for_agent(self, agent):
        return None  # not relevant for these tests

    def _update_fire_awareness(self):
        from simulation import Simulation
        Simulation._update_fire_awareness(self)

    def _is_fire_globally_known(self, fire_name):
        from simulation import Simulation
        return Simulation._is_fire_globally_known(self, fire_name)

    def _are_all_fires_globally_known(self, fire_names):
        from simulation import Simulation
        return Simulation._are_all_fires_globally_known(self, fire_names)


# ─── Tests for fire awareness tracking ───────────────────────────────────────

def test_awareness_count_zero_when_no_agent_knows():
    """No agent has the fire in known_fires → awareness count = 0."""
    sim = MinimalSimulation(num_agents=5)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(5)]
    sim._update_fire_awareness()

    assert sim._is_fire_globally_known('fire_unknown') is False, (
        "Fire never seen → not globally known"
    )
    print(f"  ✅ Zero awareness reported correctly")


def test_awareness_below_threshold_not_globally_known():
    """Less than 80% of agents know → not globally known."""
    sim = MinimalSimulation(num_agents=10)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(10)]
    # 7 of 10 know fire_1 (70% < 80%)
    for i in range(7):
        sim.agents[i].known_fires.append(fire_kf('fire_1', (15, 10)))
    sim._update_fire_awareness()

    assert sim._is_fire_globally_known('fire_1') is False, (
        f"7/10 agents know (70%) → below 80% threshold"
    )
    print(f"  ✅ Below-threshold awareness correctly NOT globally known")


def test_awareness_at_threshold_is_globally_known():
    """80% or more of agents know → globally known."""
    sim = MinimalSimulation(num_agents=10)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(10)]
    # 8 of 10 know fire_1 (80%)
    for i in range(8):
        sim.agents[i].known_fires.append(fire_kf('fire_1', (15, 10)))
    sim._update_fire_awareness()

    assert sim._is_fire_globally_known('fire_1') is True, (
        f"8/10 agents know (80%) → meets threshold"
    )
    print(f"  ✅ At-threshold awareness correctly globally known")


def test_awareness_above_threshold_is_globally_known():
    """Above 80% → globally known."""
    sim = MinimalSimulation(num_agents=15)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(15)]
    # 13 of 15 know fire_1 (87%)
    for i in range(13):
        sim.agents[i].known_fires.append(fire_kf('fire_1', (15, 10)))
    sim._update_fire_awareness()

    assert sim._is_fire_globally_known('fire_1') is True
    print(f"  ✅ 87% awareness correctly globally known")


def test_all_fires_globally_known_combines_per_fire():
    """All-fires check returns True only when EVERY listed fire is globally known."""
    sim = MinimalSimulation(num_agents=10)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(10)]

    # fire_1: 9/10 know (≥80%) — globally known
    for i in range(9):
        sim.agents[i].known_fires.append(fire_kf('fire_1', (15, 10)))
    # fire_2: 3/10 know (<80%) — NOT globally known
    for i in range(3):
        sim.agents[i].known_fires.append(fire_kf('fire_2', (-10, -10)))
    sim._update_fire_awareness()

    assert sim._are_all_fires_globally_known({'fire_1'}) is True
    assert sim._are_all_fires_globally_known({'fire_2'}) is False
    assert sim._are_all_fires_globally_known({'fire_1', 'fire_2'}) is False, (
        "If ANY fire is not globally known, all-fires check returns False"
    )
    print(f"  ✅ Per-fire combination logic correct")


def test_empty_fire_set_returns_false():
    """Empty fire set → False (no fires to check, can't be globally known)."""
    sim = MinimalSimulation(num_agents=10)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(10)]
    sim._update_fire_awareness()

    assert sim._are_all_fires_globally_known(set()) is False, (
        "Empty fire set means agent has no fires to broadcast — "
        "saturation skip should not trigger via this path"
    )
    print(f"  ✅ Empty set returns False (no spurious skip)")


def test_awareness_rebuilds_correctly_after_update():
    """Awareness is rebuilt fresh each update_fire_awareness call (no stale state)."""
    sim = MinimalSimulation(num_agents=10)
    sim.agents = [make_agent((i, 0), agent_id=i) for i in range(10)]
    # Initially, 9/10 know
    for i in range(9):
        sim.agents[i].known_fires.append(fire_kf('fire_1', (15, 10)))
    sim._update_fire_awareness()
    assert sim._is_fire_globally_known('fire_1') is True

    # Now simulate fire decay: 6/10 know (below threshold)
    # Reset known_fires for some agents to simulate decay
    for i in range(3, 9):
        sim.agents[i].known_fires.clear()
    # Now only agents 0, 1, 2 know
    sim._update_fire_awareness()
    assert sim._is_fire_globally_known('fire_1') is False, (
        "After decay, awareness rebuilt from current state — should drop to 30%"
    )
    print(f"  ✅ Awareness rebuilt fresh each update (no stale state)")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_awareness_count_zero_when_no_agent_knows,
        test_awareness_below_threshold_not_globally_known,
        test_awareness_at_threshold_is_globally_known,
        test_awareness_above_threshold_is_globally_known,
        test_all_fires_globally_known_combines_per_fire,
        test_empty_fire_set_returns_false,
        test_awareness_rebuilds_correctly_after_update,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            print(f"\n[TEST] {t.__name__}")
            t()
            passed += 1
        except Exception as e:
            import traceback
            print(f"  ❌ FAILED: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{len(tests)} passed, {failed} failed")
    if failed == 0:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
        sys.exit(1)

"""
TDD: Information Saturation Skip Tests (t-wada style — RED first)

Essential observation from Sim7 analysis:
  Of the 278 LLM-generated messages, many are INFORMATIONALLY REDUNDANT —
  the sender's known_fires are already known to ALL nearby receivers (e.g.,
  Agent 3 broadcasts "fire_1 at (15, 10)" repeatedly to neighbors who already
  received SYS-WARN about fire_1 minutes earlier).

  Real emergency communication has a natural convergence: once information
  has propagated through a local network, broadcasters stop repeating it.
  The current model lacks this convergence.

Fix:
  Information saturation skip — skip Phase 1 LLM when EVERY nearby agent
  already has knowledge of EVERY fire in the sender's known_fires.

  Preserves novelty-driven communication:
   - New fires (e.g., fire_2 at step 45) trigger broadcasts because some
     neighbors lack the info → not saturated → LLM called.
   - After SYS-WARN propagates a fire to all locally-connected agents,
     redundant repetition is suppressed → saturated → LLM skipped.

Why "essential" not "surface":
  This is not just throttling.  It encodes the principle that an agent's
  message has value only if it carries NOVEL information for at least one
  receiver.  Without this principle, the agent's communication is
  performative noise — degrading both the demo's signal-to-noise ratio
  AND wasting compute.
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


class MinimalSimulation:
    """Minimal stub for testing _phase1_work skip logic."""

    def __init__(self):
        self.places = [
            PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                        half_size=5, capacity=12),
            PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                        half_size=5, capacity=10),
        ]
        self.communication_radius = 5
        self.step = 50
        self.num_agents = 15
        self.agents = []
        # Real fires that test scenarios reference — populates the canonical-
        # mapping table so saturation/awareness checks find a canonical name
        # for the test's known_fires entries.
        self.fire_states = [
            {'name': 'fire_1', 'position': (15, 10), 'intensity': 0.8,
             'radius': 15, 'start_step': 1, 'active': True},
            {'name': 'fire_2', 'position': (-10, -10), 'intensity': 0.5,
             'radius': 8, 'start_step': 1, 'active': True},
        ]
        self.use_immediate_warnings = True
        self.use_smart_message_skip = True
        self.use_template_messages = False
        self._sys_warn_sent: dict = {}
        self._SYS_WARN_COOLDOWN = 4
        self._agent_last_message_step: dict = {}
        self._MESSAGE_LLM_COOLDOWN = 3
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
        if not self.fire_states:
            return None
        result = []
        for fire in self.fire_states:
            if not fire.get('active', True):
                continue
            pos = fire['position']
            dist = math.sqrt(
                (agent.position[0] - pos[0])**2 + (agent.position[1] - pos[1])**2
            )
            if dist <= fire['radius']:
                result.append({
                    'name': fire['name'],
                    'fire_position': pos,
                    'intensity': fire['intensity'],
                    'radius': fire['radius'],
                    'agent_distance': round(dist, 2),
                })
        return result if result else None

    def _has_novel_fire_info_for_neighbors(self, agent, nearby):
        """Test the helper directly via the simulation method."""
        from simulation import Simulation
        return Simulation._has_novel_fire_info_for_neighbors(self, agent, nearby)


def make_known_fire(name, position, source='sys_warn', count=2):
    return {
        'name': name,
        'position': position,
        'intensity': 0.5,
        'radius': 8,
        'source': source,
        'confirmed_count': count,
        'last_seen_step': 50,
    }


# ─── Tests for the helper predicate ──────────────────────────────────────────

def test_novel_when_neighbor_lacks_fire():
    """Sender knows fire_1, neighbor doesn't → novel info exists."""
    sim = MinimalSimulation()
    sender = make_agent((0, 0), agent_id=0)
    neighbor = make_agent((3, 0), agent_id=1)

    sender.known_fires.append(make_known_fire('fire_1', (15, 10)))
    # neighbor has no fire knowledge

    sim.agents = [sender, neighbor]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [neighbor])
    assert has_novel is True, "Sender has fire_1, neighbor doesn't → must communicate"
    print(f"  ✅ Novel info detected when neighbor lacks knowledge")


def test_saturated_when_all_neighbors_know_all_fires():
    """All neighbors know all sender's fires → saturated, no novel info."""
    sim = MinimalSimulation()
    sender = make_agent((0, 0), agent_id=0)
    neighbor1 = make_agent((3, 0), agent_id=1)
    neighbor2 = make_agent((-2, 1), agent_id=2)

    fire_1 = make_known_fire('fire_1', (15, 10))
    sender.known_fires.append(dict(fire_1))
    neighbor1.known_fires.append(dict(fire_1))
    neighbor2.known_fires.append(dict(fire_1))

    sim.agents = [sender, neighbor1, neighbor2]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [neighbor1, neighbor2])
    assert has_novel is False, (
        "All neighbors already know fire_1 → saturated, no novel info to share"
    )
    print(f"  ✅ Saturation detected when all neighbors informed")


def test_novel_when_one_of_two_neighbors_lacks_info():
    """One neighbor lacks info → not saturated; LLM call is justified."""
    sim = MinimalSimulation()
    sender = make_agent((0, 0), agent_id=0)
    informed = make_agent((3, 0), agent_id=1)
    uninformed = make_agent((-2, 1), agent_id=2)

    fire_1 = make_known_fire('fire_1', (15, 10))
    sender.known_fires.append(dict(fire_1))
    informed.known_fires.append(dict(fire_1))
    # uninformed has nothing

    sim.agents = [sender, informed, uninformed]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [informed, uninformed])
    assert has_novel is True, (
        "uninformed neighbor lacks fire_1 → must broadcast"
    )
    print(f"  ✅ Novel info detected when even one neighbor lacks info")


def test_novel_when_sender_has_extra_fire():
    """Sender knows fire_1 + fire_2, neighbors only know fire_1 → fire_2 is novel."""
    sim = MinimalSimulation()
    sender = make_agent((0, 0), agent_id=0)
    neighbor = make_agent((3, 0), agent_id=1)

    sender.known_fires.append(make_known_fire('fire_1', (15, 10)))
    sender.known_fires.append(make_known_fire('fire_2', (-10, -10)))
    neighbor.known_fires.append(make_known_fire('fire_1', (15, 10)))
    # neighbor lacks fire_2

    sim.agents = [sender, neighbor]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [neighbor])
    assert has_novel is True, "Sender has fire_2 that neighbor lacks → novel"
    print(f"  ✅ Novel info detected for newer fire")


def test_no_novel_when_sender_has_no_fire_knowledge():
    """If sender has no fire knowledge, there's nothing novel to share."""
    sim = MinimalSimulation()
    sender = make_agent((0, 0), agent_id=0)
    neighbor = make_agent((3, 0), agent_id=1)
    # no fire knowledge anywhere

    sim.agents = [sender, neighbor]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [neighbor])
    assert has_novel is False, (
        "Sender has no fire knowledge → nothing novel to communicate"
    )
    print(f"  ✅ No novelty when sender knows nothing")


def test_direct_perception_overrides_known_fires():
    """Sender's direct fire_info counts as novel even if not yet in known_fires.

    Edge case: agent just entered fire radius this step; fire_info is set
    but known_fires hasn't been updated yet (decide_message runs before
    update).  The novelty check should consider direct perception.

    Geometry note: fire_2 has radius 8 around (-10, -10).  Sender placed
    INSIDE fire (dist=7 from center) so they directly perceive.  Neighbor
    placed OUTSIDE fire (dist=11) but within comm_radius=5 of sender so
    they could receive a broadcast.  Neighbor has no fire knowledge → the
    sender's direct perception is novel for them.
    """
    sim = MinimalSimulation()
    sender = make_agent((-10, -3), agent_id=0)   # dist 7 to fire_2 → inside
    neighbor = make_agent((-10, 1), agent_id=1)  # dist 11 → outside; 4 from sender

    fire_state = {
        'name': 'fire_2', 'position': (-10, -10),
        'intensity': 0.5, 'radius': 8,
        'start_step': 45, 'active': True,
    }
    sim.fire_states = [fire_state]

    sim.agents = [sender, neighbor]
    has_novel = sim._has_novel_fire_info_for_neighbors(sender, [neighbor])
    assert has_novel is True, (
        "Direct perception (fire_info set) counts as novel even before "
        "known_fires update — receiver must learn"
    )
    print(f"  ✅ Direct perception triggers novelty")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_novel_when_neighbor_lacks_fire,
        test_saturated_when_all_neighbors_know_all_fires,
        test_novel_when_one_of_two_neighbors_lacks_info,
        test_novel_when_sender_has_extra_fire,
        test_no_novel_when_sender_has_no_fire_knowledge,
        test_direct_perception_overrides_known_fires,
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

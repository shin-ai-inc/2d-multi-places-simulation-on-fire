"""
TDD: Transitive SYS-WARN Propagation Tests (t-wada style)

Root cause addressed:
  In Sim4, Agent 6 entered fire_2 at step 81 because fire_2 SYS-WARN never reached
  them — they were traveling alone east-to-west and never came within
  comm_radius=5 of an agent directly perceiving fire_2 (within fire_2's r=8 zone).

  Current SYS-WARN model: only agents DIRECTLY inside fire radius can broadcast.
  Isolated agents traversing the field stay ignorant until they enter the fire.

Fix being tested:
  Transitive SYS-WARN — any agent with reliable fire knowledge (source=direct or
  source=sys_warn) re-broadcasts SYS-WARN to nearby agents. This propagates fire
  awareness as a wave across the field, reaching isolated agents before they
  walk into fires.

Safety invariants:
  - Transitive broadcasters use the same per-(agent, fire) cooldown as direct
    broadcasters — no spam.
  - Only verified fire knowledge (source=direct/sys_warn) triggers transitive
    broadcast — agent_report fires are NOT auto-broadcast (would amplify any
    LLM hallucinations).
  - Each agent broadcasts at most once per fire per step.
"""
import sys
import os
import math
sys.path.insert(0, os.path.dirname(__file__))

from unittest.mock import MagicMock
from agent import Agent
from utils import PlaceConfig


def make_mock_agent(agent_id, position, half_space_size=25):
    places = [
        PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                    half_size=5, capacity=12),
        PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                    half_size=5, capacity=10),
    ]
    client = MagicMock()
    client.generate.return_value = '{"action":"stay","direction":null,"memory":"","reasoning":"mock"}'
    return Agent(
        agent_id=agent_id,
        initial_position=position,
        llm_client=client,
        communication_radius=5,
        half_space_size=half_space_size,
        places=places,
        num_agents=5,
        gender="male",
    )


def make_fire_state(name, position, radius, intensity, active=True):
    return {
        'name': name,
        'position': position,
        'intensity': intensity,
        'radius': radius,
        'start_step': 1,
        'active': active,
    }


class MinimalSimulation:
    """Minimal simulation stub to test _inject_immediate_fire_warnings transitive logic."""

    def __init__(self):
        self.places = [
            PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                        half_size=5, capacity=12),
            PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                        half_size=5, capacity=10),
        ]
        self.communication_radius = 5
        self.step = 50
        self.agents = []
        self.fire_states = []
        self.use_immediate_warnings = True
        self._sys_warn_sent: dict = {}
        self._SYS_WARN_COOLDOWN = 4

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


# ─── Tests ────────────────────────────────────────────────────────────────────

def test_transitive_relay_via_sys_warn_knowledge():
    """Agent A (sys_warn-knowledge of fire) broadcasts to nearby agent C.

    Topology:
      Fire at (-10, -10) r=8.  Agent A at (0, 0) — far from fire (no direct
      perception) but has sys_warn knowledge from a prior step.  Agent C at
      (3, 0) — within comm_radius=5 of A but no fire knowledge yet.

    Expected: Agent C receives SYS-WARN about the fire from Agent A.
    """
    from simulation import Simulation

    sim = MinimalSimulation()
    sim.fire_states = [make_fire_state("fire_2", (-10, -10), radius=8, intensity=0.5)]

    agent_a = make_mock_agent(0, (0, 0))   # far from fire (dist ≈ 14.14, no direct)
    agent_c = make_mock_agent(2, (3, 0))   # within 5 of A, no fire knowledge

    # Pre-condition: agent_a has SYS-WARN knowledge of fire_2 (from earlier step)
    agent_a.known_fires.append({
        'name': 'fire_2',
        'position': (-10, -10),
        'intensity': 0.5,
        'radius': 8,
        'source': 'sys_warn',
        'confirmed_count': 2,
        'last_seen_step': 45,
    })

    sim.agents = [agent_a, agent_c]
    Simulation._inject_immediate_fire_warnings(sim)

    sys_msgs = [m for m in agent_c.received_messages if '[SYS-WARN]' in m['content']]
    assert len(sys_msgs) >= 1, (
        f"Transitive SYS-WARN expected: agent_a has sys_warn knowledge AND has "
        f"nearby agent_c, but agent_c got: {agent_c.received_messages}"
    )
    assert '(-10, -10)' in sys_msgs[0]['content']
    print(f"  ✅ Transitive SYS-WARN propagated: {sys_msgs[0]['content'][:100]}...")


def test_no_transitive_relay_for_agent_report_only():
    """Agent_report-only knowledge (LLM-relayed, unverified) does NOT trigger transitive SYS-WARN.

    Rationale: prevents amplification of LLM hallucinations.  Only verified
    sources (direct perception, SYS-WARN chain) propagate as SYS-WARN.
    """
    from simulation import Simulation

    sim = MinimalSimulation()
    sim.fire_states = [make_fire_state("fire_2", (-10, -10), radius=8, intensity=0.5)]

    agent_a = make_mock_agent(0, (0, 0))
    agent_c = make_mock_agent(2, (3, 0))

    # Agent A only has agent_report knowledge (low trust)
    agent_a.known_fires.append({
        'name': 'reported_-10_-10',
        'position': (-10, -10),
        'intensity': 0.5,
        'radius': 8,
        'source': 'agent_report',
        'confirmed_count': 2,
        'last_seen_step': 45,
    })

    sim.agents = [agent_a, agent_c]
    Simulation._inject_immediate_fire_warnings(sim)

    sys_msgs = [m for m in agent_c.received_messages if '[SYS-WARN]' in m['content']]
    assert len(sys_msgs) == 0, (
        f"Transitive SYS-WARN must NOT propagate from agent_report only: "
        f"{sys_msgs}"
    )
    print(f"  ✅ agent_report knowledge does NOT trigger transitive SYS-WARN")


def test_transitive_respects_cooldown():
    """Transitive broadcast respects the per-(agent, fire) cooldown."""
    from simulation import Simulation

    sim = MinimalSimulation()
    sim.fire_states = [make_fire_state("fire_2", (-10, -10), radius=8, intensity=0.5)]

    agent_a = make_mock_agent(0, (0, 0))
    agent_c = make_mock_agent(2, (3, 0))

    agent_a.known_fires.append({
        'name': 'fire_2',
        'position': (-10, -10),
        'intensity': 0.5,
        'radius': 8,
        'source': 'sys_warn',
        'confirmed_count': 2,
        'last_seen_step': 45,
    })

    sim.agents = [agent_a, agent_c]

    # First step: warning sent
    sim.step = 50
    Simulation._inject_immediate_fire_warnings(sim)
    msgs1 = len([m for m in agent_c.received_messages if '[SYS-WARN]' in m['content']])

    # Next step (within cooldown=4): no new warning from same (agent, fire)
    sim.step = 51
    Simulation._inject_immediate_fire_warnings(sim)
    msgs2 = len([m for m in agent_c.received_messages if '[SYS-WARN]' in m['content']])

    assert msgs1 == 1, f"Expected 1 message after step 50, got {msgs1}"
    assert msgs2 == 1, (
        f"Cooldown violated: expected still 1 SYS-WARN at step 51 (within cooldown=4), "
        f"got {msgs2}"
    )
    print(f"  ✅ Cooldown respected: msgs1={msgs1}, msgs2={msgs2}")


def test_isolated_traveler_eventually_warned():
    """Multi-step propagation: warning travels via chain to isolated agent.

    Topology (1D for simplicity):
      Fire-perceiver A at (-10, -10) [inside fire_2]
      Relay B at (-5, -5) [comm radius reaches A]
      Relay C at (0, 0) [comm radius reaches B]
      Isolated traveler T at (5, 0) [comm radius reaches C, but originally far from A]

    After multiple invocations, T should receive SYS-WARN via the relay chain
    (without ever being near fire-perceiver A directly).
    """
    from simulation import Simulation

    sim = MinimalSimulation()
    sim.fire_states = [make_fire_state("fire_2", (-10, -10), radius=8, intensity=0.5)]

    a = make_mock_agent(0, (-10, -10))   # inside fire_2 → direct perception
    b = make_mock_agent(1, (-5, -5))     # within 5 of A (~7.07 actually, slightly out)
    c = make_mock_agent(2, (0, 0))       # within 5 of B? dist to B = ~7.07
    t = make_mock_agent(3, (3, 0))       # within 5 of C (dist=3)

    # Adjust positions so chain is truly within comm_radius=5
    a.position = (-10, -10)
    b.position = (-7, -7)   # dist to A ≈ 4.24 ✓
    c.position = (-3, -3)   # dist to B ≈ 5.66... let me use closer
    c.position = (-4, -4)   # dist to B ≈ 4.24 ✓
    t.position = (-1, -1)   # dist to C ≈ 4.24 ✓

    sim.agents = [a, b, c, t]

    # Step 50: A perceives directly → broadcasts to B (within 5)
    sim.step = 50
    Simulation._inject_immediate_fire_warnings(sim)
    # B has SYS-WARN now? Need to update_state to parse messages
    b.update_state()

    # Step 51: B (sys_warn knowledge) → broadcasts to C (transitive)
    sim.step = 51
    sim._sys_warn_sent.clear()  # reset for cleaner test of next hop
    Simulation._inject_immediate_fire_warnings(sim)
    c.update_state()

    # Step 52: C (sys_warn knowledge) → broadcasts to T
    sim.step = 52
    sim._sys_warn_sent.clear()
    Simulation._inject_immediate_fire_warnings(sim)

    t_msgs = [m for m in t.received_messages if '[SYS-WARN]' in m['content']]
    assert len(t_msgs) >= 1, (
        f"Isolated traveler T should receive SYS-WARN via relay chain "
        f"after 3 steps. Received: {t.received_messages}"
    )
    print(f"  ✅ Relay chain propagation reached isolated traveler: "
          f"{t_msgs[0]['content'][:80]}...")


def test_transitive_does_not_amplify_to_all_agents():
    """Transitive broadcaster only reaches nearby agents (not global broadcast).

    This is a sanity check that transitive SYS-WARN respects communication radius
    (not a global broadcast).
    """
    from simulation import Simulation

    sim = MinimalSimulation()
    sim.fire_states = [make_fire_state("fire_2", (-10, -10), radius=8, intensity=0.5)]

    a = make_mock_agent(0, (0, 0))                  # has sys_warn knowledge
    near = make_mock_agent(1, (3, 0))                # within 5 of A (dist 3)
    far = make_mock_agent(2, (20, 20))               # far away (dist ~28)

    a.known_fires.append({
        'name': 'fire_2',
        'position': (-10, -10),
        'intensity': 0.5,
        'radius': 8,
        'source': 'sys_warn',
        'confirmed_count': 2,
        'last_seen_step': 45,
    })

    sim.agents = [a, near, far]
    Simulation._inject_immediate_fire_warnings(sim)

    near_msgs = [m for m in near.received_messages if '[SYS-WARN]' in m['content']]
    far_msgs = [m for m in far.received_messages if '[SYS-WARN]' in m['content']]
    assert len(near_msgs) >= 1, "Nearby agent should receive transitive SYS-WARN"
    assert len(far_msgs) == 0, f"Far agent should NOT receive: {far_msgs}"
    print(f"  ✅ Transitive respects comm_radius: near=received, far=not received")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_transitive_relay_via_sys_warn_knowledge,
        test_no_transitive_relay_for_agent_report_only,
        test_transitive_respects_cooldown,
        test_isolated_traveler_eventually_warned,
        test_transitive_does_not_amplify_to_all_agents,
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

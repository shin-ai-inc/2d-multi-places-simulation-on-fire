"""
TDD: Canonical Fire Identity (t-wada style — RED first)

Diagnostic from rev2 (slowest 5-trial run, 205s, 2748 fire coordinate mentions):
  ZERO ghost coordinates outside the 3-unit dedup tolerance of real fires.
  The variance is NOT caused by LLM hallucinations of fake fire positions.

Real root cause:
  Direct perceiver and LLM-hearer agents end up with DIFFERENT NAMES for the
  same physical fire:
    - Direct: `_update_known_fires_from_info` stores 'fire_1' (the real name
      from fire_states)
    - LLM-hearer: `_extract_fire_from_messages` stores 'reported_15_10'
      (auto-generated from coordinates)
  Saturation/awareness checks compare by NAME, so a direct perceiver's
  {'fire_1'} never matches an LLM-hearer's {'reported_15_10'} — always
  triggers spurious "novel info" → unnecessary LLM broadcasts → variance.

Fix:
  Canonical fire identity by POSITION.  Any known_fires entry whose
  position matches an active fire_state (within 3-unit dedup tolerance) is
  represented by the fire_state's canonical name in saturation/awareness
  checks.  Entries with no matching active fire_state (truly stale or
  hallucinated) are excluded.

Why "essential":
  Eliminates the asymmetric-naming pathology that has been silently
  inflating LLM broadcast counts in unfavourable agent configurations.
  Variance reduction here is robust because it addresses the actual
  mechanism, verified empirically (no ghosts, only naming).

Invariants:
  - Real fires (in fire_states) continue to count for saturation/awareness
    regardless of how each agent recorded the name.
  - Stale/orphaned entries (no matching active fire) are excluded —
    cannot drive false novelty.
  - When fire_states is empty (testing without simulated fires), the
    function returns None for any input, so test setups must populate
    fire_states for canonical mapping to engage.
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
        num_agents=10,
        gender="male",
    )


def kf(name, position, source='direct', count=99):
    return {
        'name': name, 'position': position, 'intensity': 0.8, 'radius': 15,
        'source': source, 'confirmed_count': count, 'last_seen_step': 50,
    }


def fire_state(name, position, radius=15, intensity=0.8):
    return {
        'name': name, 'position': position, 'intensity': intensity,
        'radius': radius, 'start_step': 1, 'active': True,
    }


class MinimalSimulation:
    """Stub matching simulation attributes used by canonical fire mapping."""
    def __init__(self, num_agents=10):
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
        self.fire_states = []
        self.use_immediate_warnings = True
        self._sys_warn_sent: dict = {}
        self._SYS_WARN_COOLDOWN = 4
        self._fire_awareness: dict = {}
        self._GLOBAL_AWARENESS_THRESHOLD = 0.80
        self._CANONICAL_POSITION_TOLERANCE = 3

    def get_fire_info_for_agent(self, agent):
        return None  # not needed for these tests

    def _canonical_fire_id(self, kf):
        from simulation import Simulation
        return Simulation._canonical_fire_id(self, kf)


# ─── Tests ────────────────────────────────────────────────────────────────────

def test_canonical_id_for_direct_perceiver_name():
    """Direct perceiver stored 'fire_1' — canonical ID is 'fire_1'."""
    sim = MinimalSimulation()
    sim.fire_states = [fire_state('fire_1', (15, 10), radius=15)]
    direct_kf = kf('fire_1', (15, 10), source='direct')

    canonical = sim._canonical_fire_id(direct_kf)
    assert canonical == 'fire_1', f"Expected 'fire_1', got {canonical}"
    print(f"  ✅ Direct perceiver name → canonical 'fire_1'")


def test_canonical_id_for_extracted_name():
    """LLM-hearer stored 'reported_15_10' for the same fire — canonical 'fire_1'."""
    sim = MinimalSimulation()
    sim.fire_states = [fire_state('fire_1', (15, 10), radius=15)]
    extracted_kf = kf('reported_15_10', (15, 10), source='sys_warn', count=2)

    canonical = sim._canonical_fire_id(extracted_kf)
    assert canonical == 'fire_1', (
        f"Extracted name should map to canonical via position; got {canonical}"
    )
    print(f"  ✅ Extracted name 'reported_15_10' → canonical 'fire_1'")


def test_canonical_id_within_dedup_tolerance():
    """Position within ±3 of real fire → maps to canonical."""
    sim = MinimalSimulation()
    sim.fire_states = [fire_state('fire_1', (15, 10))]
    # Slight position drift (within tolerance)
    drifted_kf = kf('reported_13_8', (13, 8))

    canonical = sim._canonical_fire_id(drifted_kf)
    assert canonical == 'fire_1', (
        f"Position (13,8) is within ±3 of (15,10) → should map to fire_1"
    )
    print(f"  ✅ Position drift within tolerance → canonical mapped")


def test_canonical_id_outside_tolerance_returns_none():
    """Position far from any real fire → no canonical mapping (orphan)."""
    sim = MinimalSimulation()
    sim.fire_states = [fire_state('fire_1', (15, 10))]
    orphan_kf = kf('reported_5_0', (5, 0))  # 11 units from fire_1, no match

    canonical = sim._canonical_fire_id(orphan_kf)
    assert canonical is None, (
        f"Position (5,0) is not near any real fire → orphan, expected None, got {canonical}"
    )
    print(f"  ✅ Orphan entry correctly returns None")


def test_canonical_id_empty_fire_states_returns_none():
    """No fire_states → all entries are orphans (no canonical mapping)."""
    sim = MinimalSimulation()
    sim.fire_states = []
    any_kf = kf('fire_1', (15, 10))

    assert sim._canonical_fire_id(any_kf) is None
    print(f"  ✅ Empty fire_states → all entries orphan")


def test_canonical_id_inactive_fire_excluded():
    """Inactive fire_state → not used for canonical mapping."""
    sim = MinimalSimulation()
    fs = fire_state('fire_1', (15, 10))
    fs['active'] = False
    sim.fire_states = [fs]
    any_kf = kf('fire_1', (15, 10))

    assert sim._canonical_fire_id(any_kf) is None, (
        "Inactive fire shouldn't map (fire is gone — entry is stale)"
    )
    print(f"  ✅ Inactive fire excluded from canonical mapping")


def test_canonical_id_picks_nearest_when_multiple_match():
    """When two fires both within tolerance, picks the closer one."""
    sim = MinimalSimulation()
    sim.fire_states = [
        fire_state('fire_a', (15, 10)),
        fire_state('fire_b', (12, 8)),  # 3.6 units from fire_a — both could match
    ]
    # Position (13, 9): dist to fire_a = sqrt(4+1)=2.24, to fire_b = sqrt(1+1)=1.41
    test_kf = kf('reported_13_9', (13, 9))

    canonical = sim._canonical_fire_id(test_kf)
    assert canonical == 'fire_b', (
        f"Should pick nearest fire (fire_b at distance 1.41 vs fire_a at 2.24); "
        f"got {canonical}"
    )
    print(f"  ✅ Nearest-fire tiebreak correct: chose 'fire_b'")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_canonical_id_for_direct_perceiver_name,
        test_canonical_id_for_extracted_name,
        test_canonical_id_within_dedup_tolerance,
        test_canonical_id_outside_tolerance_returns_none,
        test_canonical_id_empty_fire_states_returns_none,
        test_canonical_id_inactive_fire_excluded,
        test_canonical_id_picks_nearest_when_multiple_match,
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

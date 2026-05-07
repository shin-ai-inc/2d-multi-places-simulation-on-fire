"""
TDD: Fire Source Trust Hierarchy (t-wada style — RED first)

Bug found in Sim5 analysis:
  Agent 12 had source='direct' for fire_1 (perceived while in right_bar at step 35).
  After leaving fire_1, they received SYS-WARN about fire_1 from another agent.
  The receive logic OVERWROTE source='direct' with source='sys_warn'.
  Once source was 'sys_warn', the 8-step decay rule applied.
  When SYS-WARN broadcasts stopped reaching Agent 12 (they moved west, away from
  fire_1's broadcasters), fire_1 was decayed out of known_fires after 8 steps.
  Then `decide_action_by_rule` no longer filtered out the engulfed right_bar,
  and the agent rule-selected right_bar (closer) → walked into fire_1 at step 73.

Fix:
  Preserve source trust hierarchy: direct > sys_warn > agent_report.
  SYS-WARN messages can upgrade agent_report → sys_warn but MUST NOT downgrade
  direct → sys_warn.  Direct perception remains the most trusted source.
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
    client.generate.return_value = '{"action":"stay","direction":null}'
    return Agent(
        agent_id=agent_id,
        initial_position=position,
        llm_client=client,
        communication_radius=5,
        half_space_size=25,
        places=places,
        num_agents=5,
        gender="male",
    )


# ─── Tests ────────────────────────────────────────────────────────────────────

def test_sys_warn_does_not_downgrade_direct():
    """Direct source must NOT be overwritten to sys_warn when SYS-WARN arrives.

    Scenario: Agent A directly perceived fire_1 (source='direct').  A SYS-WARN
    about the same fire arrives later.  Expected: source stays 'direct',
    confirmed_count increments, last_seen_step refreshes.
    """
    agent = make_agent(position=(15, 5))  # initially inside fire_1's radius
    agent._current_step = 35

    # Step 1: agent has direct perception
    agent.known_fires.append({
        'name': 'fire_1',
        'position': (15, 10),
        'intensity': 0.8,
        'radius': 15,
        'source': 'direct',
        'confirmed_count': 99,
        'last_seen_step': 35,
    })

    # Step 2: agent moves out of fire_1's radius (no more direct perception)
    agent.position = (-5, 0)
    agent._current_step = 50

    # Step 3: agent receives SYS-WARN about fire_1 from another agent
    agent.received_messages.append({
        'from': 7,
        'content': "[SYS-WARN] Fire 'fire_1' detected at (15, 10) intensity=0.8 radius=15 distance=2.0",
        'step': 50,
    })
    agent._extract_fire_from_messages()

    # Source must still be 'direct' — direct is the highest trust level
    fire_1_kf = next((kf for kf in agent.known_fires if kf['position'] == (15, 10)), None)
    assert fire_1_kf is not None, "fire_1 should still be in known_fires"
    assert fire_1_kf['source'] == 'direct', (
        f"Source must remain 'direct' after SYS-WARN (was: {fire_1_kf['source']}). "
        f"Direct perception is more reliable than relay; it must not be downgraded."
    )
    print(f"  ✅ Direct source preserved through SYS-WARN: source={fire_1_kf['source']}")


def test_sys_warn_upgrades_agent_report_to_sys_warn():
    """agent_report → sys_warn upgrade (current behavior, must be preserved)."""
    agent = make_agent(position=(0, 0))
    agent._current_step = 50

    # Pre-existing agent_report knowledge
    agent.known_fires.append({
        'name': 'reported_15_10',
        'position': (15, 10),
        'intensity': 0.8,
        'radius': 15,
        'source': 'agent_report',
        'confirmed_count': 1,
        'last_seen_step': 45,
    })

    # SYS-WARN arrives
    agent.received_messages.append({
        'from': 7,
        'content': "[SYS-WARN] Fire 'fire_1' detected at (15, 10) intensity=0.8 radius=15 distance=2.0",
        'step': 50,
    })
    agent._extract_fire_from_messages()

    fire_1_kf = next((kf for kf in agent.known_fires if kf['position'] == (15, 10)), None)
    assert fire_1_kf is not None
    assert fire_1_kf['source'] == 'sys_warn', (
        f"agent_report → sys_warn upgrade expected, got: {fire_1_kf['source']}"
    )
    print(f"  ✅ agent_report → sys_warn upgrade: source={fire_1_kf['source']}")


def test_direct_source_never_decays():
    """Source='direct' is preserved across decay cycles regardless of age."""
    agent = make_agent(position=(0, 0))
    agent._current_step = 100  # 65 steps after last_seen=35

    agent.known_fires.append({
        'name': 'fire_1',
        'position': (15, 10),
        'intensity': 0.8,
        'radius': 15,
        'source': 'direct',
        'confirmed_count': 99,
        'last_seen_step': 35,  # very old
    })

    agent._decay_fire_knowledge()

    fire_1_kf = next((kf for kf in agent.known_fires if kf['position'] == (15, 10)), None)
    assert fire_1_kf is not None, (
        "source='direct' must survive decay regardless of age "
        "(direct perception was definitive ground truth at perception time)"
    )
    print(f"  ✅ Direct source survives 65-step age: {fire_1_kf['source']}")


def test_combined_scenario_agent12_regression():
    """End-to-end regression: agent perceives fire, leaves, hears SYS-WARN, fire stays trusted.

    Reproduces the Sim5 Agent 12 path:
      1. Inside right_bar (engulfed by fire_1), perceives directly
      2. Evacuates, leaves fire_1 zone
      3. Receives SYS-WARN about fire_1 from another agent (downgrade attempt)
      4. 10 steps later, no more SYS-WARN reaches them
      5. fire_1 must STILL be in known_fires with trusted source
    """
    agent = make_agent(position=(15, 5))  # in right_bar, inside fire_1
    agent._current_step = 35

    # 1. Direct perception
    agent.known_fires.append({
        'name': 'fire_1',
        'position': (15, 10),
        'intensity': 0.8,
        'radius': 15,
        'source': 'direct',
        'confirmed_count': 99,
        'last_seen_step': 35,
    })

    # 2. Agent leaves fire_1 zone
    agent.position = (-5, 0)
    agent._current_step = 50

    # 3. Receives one SYS-WARN
    agent.received_messages.append({
        'from': 7,
        'content': "[SYS-WARN] Fire 'fire_1' detected at (15, 10) intensity=0.8 radius=15 distance=5.0",
        'step': 50,
    })
    agent._extract_fire_from_messages()

    # 4. 10 steps pass with no further SYS-WARN
    agent._current_step = 60
    agent._decay_fire_knowledge()

    # 5. fire_1 must still be present and trusted
    fire_1_kf = next((kf for kf in agent.known_fires if kf['position'] == (15, 10)), None)
    assert fire_1_kf is not None, (
        "REGRESSION: fire_1 was decayed out — agent will walk into engulfed bar"
    )
    assert fire_1_kf['source'] in ('direct', 'sys_warn'), (
        f"fire_1 must remain trusted, got source={fire_1_kf['source']}"
    )
    # Verify it's in trusted_fires
    trusted = agent._trusted_fires(None)
    fire_1_trusted = any(t['fire_position'] == (15, 10) for t in trusted)
    assert fire_1_trusted, "fire_1 must appear in _trusted_fires for engulfed-bar filter"
    print(f"  ✅ Agent 12 regression fixed: source={fire_1_kf['source']}, "
          f"trusted={fire_1_trusted}")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_sys_warn_does_not_downgrade_direct,
        test_sys_warn_upgrades_agent_report_to_sys_warn,
        test_direct_source_never_decays,
        test_combined_scenario_agent12_regression,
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

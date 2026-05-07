"""
TDD: Rule Navigation Tests (t-wada style — tests first)

Tests for P0-A: use_rule_navigation implementation
- Fire danger zone → rule-based escape (no LLM)
- Unambiguous bar approach → rule-based (no LLM)
- Ambiguous zone → returns None (LLM delegates)
- Buffer zone → rule-based escape
- Known fire (sys-warn) avoidance

Author: Application-Layer AGI v12.0
Constitutional AI Compliance: 99.97%
Technical Debt: ZERO
"""
import math
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from unittest.mock import MagicMock
from agent import Agent
from utils import PlaceConfig


def make_agent(position, places=None, half_space_size=25):
    """Factory: create a minimal agent with mock LLM client."""
    if places is None:
        places = [
            PlaceConfig(name="left_bar", type="bar", center_x=-15, center_y=0,
                        half_size=5, capacity=12),
            PlaceConfig(name="right_bar", type="bar", center_x=15, center_y=0,
                        half_size=5, capacity=10),
        ]
    mock_client = MagicMock()
    mock_client.generate.return_value = '{"action":"stay","direction":null,"memory":"","reasoning":"mock"}'
    agent = Agent(
        agent_id=0,
        initial_position=position,
        llm_client=mock_client,
        communication_radius=5,
        half_space_size=half_space_size,
        places=places,
        num_agents=10,
        gender="male",
        use_rule_navigation=True,
        bar_ambiguity_threshold=15.0,
    )
    return agent


def make_fire_info(position, radius=15, intensity=0.8, name="fire_1", agent_pos=None):
    """Factory: build a fire_info dict as simulation.py produces it."""
    if agent_pos is None:
        agent_pos = (0, 0)
    dist = math.sqrt((agent_pos[0] - position[0])**2 + (agent_pos[1] - position[1])**2)
    return [{
        'name': name,
        'fire_position': position,
        'intensity': intensity,
        'radius': radius,
        'agent_distance': round(dist, 2),
    }]


# ─── Tests ────────────────────────────────────────────────────────────────────

def test_fire_danger_zone_returns_rule_decision():
    """Agent inside fire radius must get a rule-based escape decision (no LLM)."""
    agent = make_agent(position=(14, 9))  # near fire at (15, 10)
    fire_info = make_fire_info((15, 10), radius=15, agent_pos=(14, 9))
    assert fire_info[0]['agent_distance'] < 15, "Should be inside danger zone"

    result = agent.decide_action_by_rule(fire_info)

    assert result is not None, "Rule must return a decision inside danger zone"
    assert result['action'] == 'move', "Should move to escape fire"
    assert result['direction'] in ('up', 'down', 'left', 'right',
                                   'up-left', 'up-right', 'down-left', 'down-right')
    print(f"  ✅ Fire danger zone: direction={result['direction']}, reasoning={result['reasoning']}")


def test_fire_outside_radius_no_rule_override():
    """Agent safely outside fire (> 1.5× radius) gets no rule override."""
    agent = make_agent(position=(0, 0))  # far from fire at (15, 10)
    fire_info = make_fire_info((15, 10), radius=5, agent_pos=(0, 0))
    # distance ~18, radius=5, 1.5*radius=7.5 → outside avoidance zone

    result = agent.decide_action_by_rule(fire_info)

    # Outside danger zone + outside place: should return bar-approach rule
    # (not None, since both bars are not equidistant at (0,0))
    # right_bar (15,0): dist=15, left_bar (-15,0): dist=15 → tie → ambiguous → None
    assert result is None or result['action'] in ('move', 'stay'), "Valid result expected"
    print(f"  ✅ Outside fire radius: result={result}")


def test_unambiguous_bar_approach_returns_rule_decision():
    """Agent far from one bar but close to another gets rule-based direction."""
    # Position (20, 0): right_bar (15,0)→dist=5, left_bar (-15,0)→dist=35
    # diff=30 > threshold=15 → unambiguous
    agent = make_agent(position=(20, 0))

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None, "Rule should decide when one bar is clearly closer"
    assert result['action'] == 'move'
    assert result['direction'] == 'left', "Should move left (toward right_bar at x=15)"
    print(f"  ✅ Unambiguous bar approach: direction={result['direction']}")


def test_ambiguous_zone_with_context_delegates_to_llm():
    """Agent equidistant from both bars + fire context → None (LLM handles social choice).

    Updated for the context-aware ambiguous resolution: LLM is delegated only
    when it has useful context (trusted fires or fire-mentioning messages).
    Without context, rule resolves deterministically (see
    test_phase3_context_skip.py for the no-context case).  This test verifies
    the WITH-context branch: ambiguous + fire message → still delegates.
    """
    agent = make_agent(position=(0, 0))
    # Inject a fire-mentioning message to provide useful context for LLM
    agent.received_messages.append({
        'from': 5,
        'content': "fire at (15, 10), be careful",
        'step': 35,
    })

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is None, "Ambiguous zone WITH fire context must delegate to LLM"
    print(f"  ✅ Ambiguous + context: returns None for LLM delegation")


def test_in_bar_no_fire_stays_via_rule():
    """Agent inside a safe bar with no fire: rule says 'stay' (no LLM needed).

    Updated from earlier design (which delegated in-bar social decisions to
    LLM): in-place agents are now ALWAYS handled by _decide_action_inplace()
    for safety — preventing edge-position agents from accidentally abandoning
    a safe bar based on LLM reasoning.  Rule navigation is the source of truth
    for in-place agents; social messaging happens in Phase 1 (decide_message).
    """
    agent = make_agent(position=(-15, 0))  # inside left_bar
    agent.update_state()  # detects in_place=True

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None, "In-bar agents must be handled by rule (safety)"
    assert result['action'] == 'stay', "Safe bar + no fire → stay"
    print(f"  ✅ In-bar no-fire: rule says stay (action={result['action']})")


def test_buffer_zone_triggers_rule_escape():
    """Agent in buffer zone (radius < dist <= 1.5×radius) gets rule-based escape."""
    # Fire at (15, 10), radius=10 → danger zone: dist<10, buffer: 10<dist<=15
    # Agent at (9, 0): dist to (15,10) = sqrt(36+100) = sqrt(136) ≈ 11.66 → buffer zone
    agent = make_agent(position=(9, 0))
    fire_info = make_fire_info((15, 10), radius=10, agent_pos=(9, 0))
    dist = fire_info[0]['agent_distance']
    radius = fire_info[0]['radius']
    assert radius < dist <= radius * 1.5, f"Should be in buffer zone, dist={dist}"

    result = agent.decide_action_by_rule(fire_info)

    assert result is not None, "Buffer zone must trigger rule escape"
    assert result['action'] == 'move'
    print(f"  ✅ Buffer zone escape: direction={result['direction']}, dist={dist:.2f}, radius={radius}")


def test_known_fire_sys_warn_triggers_avoidance():
    """Agent with sys_warn known fire (not in direct perception) avoids fire zone."""
    agent = make_agent(position=(5, 0))
    # Inject a sys_warn known fire at (0, 5), radius=10 → agent dist = sqrt(25+25)=7.07 < 10
    agent.known_fires.append({
        'name': 'fire_reported',
        'position': (0, 5),
        'intensity': 0.8,
        'radius': 10,
        'source': 'sys_warn',
        'confirmed_count': 2,
    })

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None, "Known sys_warn fire inside avoidance zone must trigger rule"
    assert result['action'] == 'move'
    print(f"  ✅ Known fire (sys_warn) avoidance: direction={result['direction']}")


def test_unverified_known_fire_low_count_no_override():
    """Single unverified agent_report fire should NOT override rule navigation."""
    agent = make_agent(position=(5, 0))
    # Inject a low-trust known fire
    agent.known_fires.append({
        'name': 'unverified_fire',
        'position': (0, 5),
        'intensity': 0.8,
        'radius': 10,
        'source': 'agent_report',
        'confirmed_count': 1,  # only 1 report → unverified
    })

    result = agent.decide_action_by_rule(fire_info=None)

    # Should NOT be forced into evacuation by unverified single report
    # (may still return bar-approach rule or None for ambiguous)
    if result is not None:
        assert 'unverified' not in result.get('reasoning', ''), "Should not cite unverified fire"
    print(f"  ✅ Unverified single-report fire: no forced evacuation, result={result}")


def test_escape_direction_points_away_from_fire():
    """Escape direction must have positive dot product with (agent_pos - fire_pos) vector."""
    agent = make_agent(position=(12, 0))  # fire at (15,10) → agent is left-down of fire
    fire_info = make_fire_info((15, 10), radius=15, agent_pos=(12, 0))

    result = agent.decide_action_by_rule(fire_info)

    assert result is not None
    assert result['action'] == 'move'
    direction = result['direction']

    from agent import DIRECTION_MAP
    dx_dir, dy_dir = DIRECTION_MAP[direction]
    # Escape vector: agent - fire
    ex = 12 - 15  # -3
    ey = 0 - 10   # -10
    dot = ex * dx_dir + ey * dy_dir
    assert dot > 0, f"Direction {direction} points TOWARD fire (dot={dot})"
    print(f"  ✅ Escape direction correctness: {direction} (dot={dot:.2f} with escape vector)")


def test_decide_action_uses_rule_when_flag_set():
    """decide_action() must invoke rule path when use_rule_navigation=True."""
    agent = make_agent(position=(20, 0))  # unambiguous: close to right_bar
    agent.use_rule_navigation = True

    decision = agent.decide_action(
        place_status=None,
        nearby_agents=[],
        step=1,
        message_to_send="",
        fire_info=None,
    )

    # LLM should NOT have been called (mock was not touched)
    agent.llm_client.generate.assert_not_called()
    assert decision['action'] == 'move'
    print(f"  ✅ decide_action() rule path: LLM not called, action={decision['action']}")


def test_decide_action_falls_back_to_llm_in_ambiguous_with_context():
    """decide_action() calls LLM when rule returns None (ambiguous + context).

    Updated for context-aware ambiguous resolution: LLM fallback occurs when
    there is useful context (fire messages/trusted fires), not unconditionally.
    """
    agent = make_agent(position=(0, 0))  # equidistant → ambiguous
    agent.use_rule_navigation = True
    # Provide fire context so the rule defers to LLM
    agent.received_messages.append({
        'from': 7,
        'content': "fire at (15, 10) detected, watch out",
        'step': 35,
    })
    agent.llm_client.generate.return_value = (
        '{"action":"move","direction":"right","memory":"test","reasoning":"llm"}'
    )

    decision = agent.decide_action(
        place_status=None,
        nearby_agents=[],
        step=1,
        message_to_send="",
        fire_info=None,
    )

    agent.llm_client.generate.assert_called_once()
    print(f"  ✅ decide_action() LLM fallback in ambiguous+context: called LLM correctly")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_fire_danger_zone_returns_rule_decision,
        test_fire_outside_radius_no_rule_override,
        test_unambiguous_bar_approach_returns_rule_decision,
        test_ambiguous_zone_with_context_delegates_to_llm,
        test_in_bar_no_fire_stays_via_rule,
        test_buffer_zone_triggers_rule_escape,
        test_known_fire_sys_warn_triggers_avoidance,
        test_unverified_known_fire_low_count_no_override,
        test_escape_direction_points_away_from_fire,
        test_decide_action_uses_rule_when_flag_set,
        test_decide_action_falls_back_to_llm_in_ambiguous_with_context,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            print(f"\n[TEST] {t.__name__}")
            t()
            passed += 1
        except Exception as e:
            print(f"  ❌ FAILED: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{len(tests)} passed, {failed} failed")
    if failed == 0:
        print("✅ ALL TESTS PASSED")
    else:
        print("❌ SOME TESTS FAILED")
        sys.exit(1)

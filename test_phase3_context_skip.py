"""
TDD: Phase 3 Context-Aware Ambiguous Zone Resolution (t-wada style — RED first)

Essential observation:
  Sim7/Sim8 analysis revealed that pre-fire LLM calls in Phase 3 (action
  decisions for ambiguous-zone agents) operate on EMPTY context: no trusted
  fires (fire hasn't started), no fire messages received (skip_no_fire_context
  prevented Phase 1 broadcasts), and the LLM is asked to choose a bar with
  zero novel information beyond what the rule already knows.

  These calls are indistinguishable from random selection but cost 1+ second
  each.  At 4 ambiguous-zone agents × 30 pre-fire steps × ~1.2s/call ≈ 144s
  of pure compute waste in pre-fire alone.

The principle, in one sentence:
  "Call the LLM only when its inference can use information that the rule
   cannot."  Anywhere else, deterministic rule is faster AND equivalent in
  outcome quality (the LLM has no advantage).

Fix:
  In `decide_action_by_rule`, when an agent reaches the ambiguous-bar branch:
    - If trusted fires exist OR recent fire-related messages exist → return
      None (LLM call justified — context is non-empty).
    - Otherwise → return a deterministic closest-bar decision (no LLM).

Why "essential":
  This is the dual of saturation skip applied to action decisions.  Both
  are the same principle: communication and decision-making should be
  driven by information advantage, not by ceremony.  Without this principle,
  the simulation pays an LLM tax for decisions that could be made for free.

Invariants preserved:
  - When fire context exists, ambiguous-zone agents still consult the LLM
    (social bar selection based on warnings remains).
  - The deterministic fallback picks the CLOSEST bar — never an unsafe one
    (engulfed-bar filter still applies upstream).
  - All existing rule paths (in-place, threat zone, etc.) unchanged.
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
        num_agents=15,
        gender="male",
        use_rule_navigation=True,
        bar_ambiguity_threshold=10.0,  # match config.yaml
    )


# ─── Tests for the context-aware ambiguous-zone resolution ───────────────────

def test_ambiguous_no_context_uses_rule_not_llm():
    """Pre-fire: ambiguous zone + no trusted fires + no fire messages → rule.

    Agent at (0, 0): equidistant from both bars (dist_diff = 0 < threshold 10).
    No fires, no messages.  LLM has nothing to leverage.  Expected:
    rule returns a non-None decision (closest bar, deterministic), avoiding
    the wasteful LLM call.
    """
    agent = make_agent(position=(0, 0))
    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None, (
        "No context (no fires, no fire messages) → rule should resolve "
        "deterministically (closest bar), not delegate to LLM."
    )
    assert result['action'] == 'move'
    assert result['direction'] is not None
    print(f"  ✅ No context: rule resolves with direction={result['direction']}")


def test_ambiguous_with_trusted_fire_still_uses_llm():
    """Ambiguous zone with trusted fire → still delegate to LLM.

    Note: with trusted fire, the engulfed-bar filter typically narrows to
    one bar, so it usually doesn't reach the ambiguous branch.  This test
    constructs a case where BOTH bars are safe (fire far from both) so
    the ambiguous branch IS reached, and verifies that LLM is delegated
    for social/contextual decision.
    """
    agent = make_agent(position=(0, 20))  # north of both bars, near top
    # Fire at (0, -20) — far from both bars (dist to left_bar = ~25, right_bar = ~25)
    # Both bars safe (radius 3 → exclusion 4 << 25).
    fire_info = [{
        'name': 'fire_far',
        'fire_position': (0, -20),
        'intensity': 0.5,
        'radius': 3,
        'agent_distance': 40.0,
    }]

    # Verify bars not engulfed (radius 3 << bar distances)
    # Verify agent outside avoidance zone (1.5 × 3 = 4.5 << 40)
    result = agent.decide_action_by_rule(fire_info)

    # With fire context (trusted via direct fire_info), LLM still useful
    # for social bar selection.  Expected: returns None (delegate to LLM).
    assert result is None, (
        f"Ambiguous zone WITH trusted fire context → LLM delegation expected, "
        f"got: {result}"
    )
    print(f"  ✅ With trusted fire context: rule defers to LLM (returns None)")


def test_ambiguous_with_fire_message_uses_llm():
    """Ambiguous zone + recent fire message in inbox → delegate to LLM.

    The agent has received messages mentioning a fire.  The LLM can use
    these messages to make a more informed bar choice (e.g., 'left_bar
    is unsafe per Agent 5').  Expected: returns None (LLM call justified).
    """
    agent = make_agent(position=(0, 0))
    # Inject a fire-mentioning message into inbox
    agent.received_messages.append({
        'from': 5,
        'content': "Heads up: fire at (15, 10), radius 15",
        'step': 35,
    })

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is None, (
        f"Ambiguous zone with fire-mentioning message → LLM delegation, "
        f"got: {result}"
    )
    print(f"  ✅ With fire message in inbox: rule defers to LLM (returns None)")


def test_ambiguous_no_context_picks_closest_bar():
    """Verify deterministic resolution chooses the actual closest bar."""
    # Agent slightly closer to left_bar
    agent = make_agent(position=(-3, 0))  # left_bar (-15, 0) is closer
    # dist_left = 12, dist_right = 18, diff = 6 < threshold 10 → ambiguous

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None
    # Direction should point toward left_bar (negative x direction)
    assert result['direction'] in ('left', 'up-left', 'down-left'), (
        f"Should head toward closer bar (left_bar at (-15,0)), got: {result['direction']}"
    )
    print(f"  ✅ Deterministic closest-bar: direction={result['direction']}")


def test_unambiguous_zone_unchanged():
    """Outside ambiguous zone (clear winner) → existing behavior unchanged."""
    agent = make_agent(position=(15, 0))  # very close to right_bar
    # dist_right ≈ 0, dist_left ≈ 30, diff = 30 > threshold 10 → NOT ambiguous

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None
    assert result['action'] in ('move', 'stay')
    print(f"  ✅ Unambiguous zone: behavior preserved (action={result['action']})")


def test_in_place_unchanged():
    """In-place agents remain handled by _decide_action_inplace (regression)."""
    agent = make_agent(position=(-15, 0))  # inside left_bar
    agent.update_state()  # detects in_place=True

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None
    assert result['action'] == 'stay'
    print(f"  ✅ In-place: still handled by rule (action={result['action']})")


def test_non_fire_message_does_not_trigger_llm():
    """Generic non-fire message in inbox → no LLM (no fire context to leverage)."""
    agent = make_agent(position=(0, 0))
    # Non-fire message (e.g., social chatter)
    agent.received_messages.append({
        'from': 5,
        'content': "Hey, how's it going? Heading to the bar.",
        'step': 5,
    })

    result = agent.decide_action_by_rule(fire_info=None)

    assert result is not None, (
        "Non-fire message provides no useful context for bar selection — "
        "rule should resolve, not call LLM"
    )
    print(f"  ✅ Non-fire message: rule resolves (action={result['action']})")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_ambiguous_no_context_uses_rule_not_llm,
        test_ambiguous_with_trusted_fire_still_uses_llm,
        test_ambiguous_with_fire_message_uses_llm,
        test_ambiguous_no_context_picks_closest_bar,
        test_unambiguous_zone_unchanged,
        test_in_place_unchanged,
        test_non_fire_message_does_not_trigger_llm,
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

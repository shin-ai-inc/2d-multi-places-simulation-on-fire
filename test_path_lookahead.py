"""
TDD: Path Lookahead Navigation Tests (t-wada style — RED first)

Essential improvement addressed:
  Current `_fire_aware_navigate` is MYOPIC — checks only the immediate next step
  for fire-zone entry.  When an agent is far from a fire but the direct path
  toward target crosses fire territory, the agent walks straight toward the fire
  until ~1 step from exclusion, then is forced to detour.  This produces
  needlessly long paths and occasional fire entries when avoidance reaction is
  too late (e.g., Sim4 Agent 12 entered fire_2 at step 81).

Mathematical essence:
  For each candidate direction, compute the LINE SEGMENT from the resulting
  position to the target bar center, and find the MINIMUM CLEARANCE between
  this segment and every trusted fire's exclusion radius.  Combine path-
  clearance score with target-alignment score; pick the direction maximizing
  the weighted sum.

  Path safety score: ratio of (closest-approach − exclusion) to exclusion,
  clamped to [0, 1].  Already-clear paths score 1.0; paths that clip the
  exclusion zone score < 1.0; paths that enter the zone score 0.0.

Invariants preserved:
  - Existing single-step fire safety check still applies (cannot enter
    exclusion zone in next step).
  - Repulsion/escape behavior inside exclusion zone unchanged.
  - When trusted is empty (no fires known), nothing changes.

Why "essential" not "surface":
  The current bug isn't a missing edge-case — it's the absence of a planning
  horizon.  A properly intelligent agent considers where its current move will
  LEAD; greedy agents optimize only the present step.  Lookahead is the
  minimal addition that gives agents this fundamental capability.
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


def fire_dict(name, pos, radius, intensity=0.5):
    """Construct a trusted-fire dict matching the format produced by _trusted_fires."""
    return {
        'name': name,
        'fire_position': pos,
        'intensity': intensity,
        'radius': radius,
        'agent_distance': 999.0,  # Large; not used by lookahead score itself
    }


# ─── Helper-function tests (the lookahead score primitive) ───────────────────

def test_lookahead_score_returns_one_for_safe_path():
    """No fires near the path → safety score = 1.0."""
    agent = make_agent(position=(0, 0))
    target_xy = (10, 0)
    # Fire far from path
    trusted = [fire_dict("far_fire", (0, 20), radius=5)]

    score = agent._path_lookahead_safety(
        from_xy=(1, 0),
        target_xy=target_xy,
        trusted=trusted,
        max_steps=8,
    )
    assert score == 1.0, f"Safe path expected 1.0, got {score}"
    print(f"  ✅ Safe path scores 1.0")


def test_lookahead_score_zero_when_path_enters_exclusion():
    """Direct path crosses fire exclusion → safety score = 0.0."""
    agent = make_agent(position=(0, 0))
    # Path from (0,0) to (10,0).  Fire at (5,0) r=3, exclusion=4.
    # Path passes EXACTLY through fire center → cleared depth = 0.
    trusted = [fire_dict("blocking_fire", (5, 0), radius=3)]

    score = agent._path_lookahead_safety(
        from_xy=(0, 0),
        target_xy=(10, 0),
        trusted=trusted,
        max_steps=10,
    )
    assert score == 0.0, f"Path through fire center expected 0.0, got {score}"
    print(f"  ✅ Path entering exclusion scores 0.0")


def test_lookahead_score_intermediate_for_grazing_path():
    """Path passes near (but outside) exclusion → safety score in (0, 1)."""
    agent = make_agent(position=(0, 0))
    # Fire at (5, 5) r=3.  exclusion = 4 (radius + buffer 1).  Path from (0,0)
    # to (10, 0) passes closest at (5, 0): distance = 5, clearance = 1.
    # Score = clearance/exclusion = 1/4 = 0.25.
    trusted = [fire_dict("grazing_fire", (5, 5), radius=3)]

    score = agent._path_lookahead_safety(
        from_xy=(0, 0),
        target_xy=(10, 0),
        trusted=trusted,
        max_steps=10,
    )
    assert 0.0 < score < 1.0, f"Grazing path expected (0,1), got {score}"
    # Allow some numeric tolerance
    expected = 1.0 / 4.0
    assert abs(score - expected) < 0.05, f"Expected ~{expected}, got {score}"
    print(f"  ✅ Grazing path scores {score:.3f} (expected ~{expected:.3f})")


def test_lookahead_score_handles_empty_trusted_fires():
    """No trusted fires → safety score = 1.0 (no danger)."""
    agent = make_agent(position=(0, 0))
    score = agent._path_lookahead_safety(
        from_xy=(0, 0),
        target_xy=(10, 0),
        trusted=[],
        max_steps=8,
    )
    assert score == 1.0
    print(f"  ✅ No fires → score 1.0")


def test_lookahead_score_at_target():
    """from_xy == target_xy → safety score = 1.0 (no path to evaluate)."""
    agent = make_agent(position=(0, 0))
    score = agent._path_lookahead_safety(
        from_xy=(5, 5),
        target_xy=(5, 5),
        trusted=[fire_dict("any", (10, 10), radius=5)],
        max_steps=8,
    )
    assert score == 1.0
    print(f"  ✅ At-target → score 1.0")


def test_lookahead_score_bounds_max_steps():
    """Lookahead never sees beyond max_steps along the path.

    Fire is far from from_xy → if max_steps doesn't reach it, safety stays 1.0.
    """
    agent = make_agent(position=(0, 0))
    # Fire at (50, 0).  Path from (0,0) to (100, 0).  max_steps=5 → only first
    # 5 grid units sampled.  Fire at distance 50 is beyond lookahead window.
    trusted = [fire_dict("distant", (50, 0), radius=5)]

    score = agent._path_lookahead_safety(
        from_xy=(0, 0),
        target_xy=(100, 0),
        trusted=trusted,
        max_steps=5,
    )
    assert score == 1.0, f"Fire beyond lookahead window should not reduce score, got {score}"
    print(f"  ✅ Lookahead window respected (fire beyond max_steps ignored)")


# ─── Integration tests (lookahead changes navigation choice) ──────────────────

def test_lookahead_prefers_detour_when_direct_path_clips_fire():
    """When direct (left) path enters fire exclusion, lookahead prefers up-left.

    Setup: agent at (5, 0) heading to left_bar (-15, 0).
    Fire at (-5, 0) r=3, exclusion=4.  Direct path from (5,0) to (-15,0)
    along y=0 passes through (-5, 0) — exactly fire center.  Greedy nav
    would choose 'left' (highest target alignment) and walk toward fire
    until 1 step from exclusion, then detour.  Lookahead-aware nav should
    prefer 'up-left' even from far away to avoid the entire fire region.
    """
    agent = make_agent(position=(5, 0))
    target = {'name': 'left_bar', 'center_x': -15, 'center_y': 0}
    trusted = [fire_dict("blocker", (-5, 0), radius=3)]

    direction = agent._fire_aware_navigate(target, trusted)

    # Direction must NOT be 'left' (which would walk toward fire center)
    # Must be a deflection: 'up-left' or 'down-left'
    assert direction in ('up-left', 'down-left'), (
        f"Lookahead should deflect from direct path to fire center, got: {direction}"
    )
    print(f"  ✅ Lookahead deflected to '{direction}' (avoiding head-on fire)")


def test_lookahead_does_not_override_immediate_safety():
    """Lookahead score never lets agent enter exclusion zone next step.

    Setup: agent at (-9, -10), trying to reach left_bar (-15, 0).
    Fire at (-10, -10) r=8, exclusion=9.  Agent's current distance = 1
    (already inside exclusion).  All "outward" directions still must
    obey escape rule (new_dist >= cur_dist - 0.5).
    """
    agent = make_agent(position=(-9, -10))
    target = {'name': 'left_bar', 'center_x': -15, 'center_y': 0}
    trusted = [fire_dict("nearby", (-10, -10), radius=8)]

    direction = agent._fire_aware_navigate(target, trusted)

    # Verify the resulting move does not REDUCE distance to fire by more than 0.5
    # (the escape rule)
    from agent import DIRECTION_MAP
    dx, dy = DIRECTION_MAP[direction]
    new_pos = (agent.position[0] + dx, agent.position[1] + dy)
    cur_dist = math.sqrt((agent.position[0] - (-10))**2 + (agent.position[1] - (-10))**2)
    new_dist = math.sqrt((new_pos[0] - (-10))**2 + (new_pos[1] - (-10))**2)
    assert new_dist >= cur_dist - 0.5, (
        f"Escape rule violated: cur_dist={cur_dist:.2f}, new_dist={new_dist:.2f}"
    )
    print(f"  ✅ Immediate safety enforced (cur={cur_dist:.2f} → new={new_dist:.2f})")


def test_lookahead_no_change_when_path_already_clear():
    """When direct path is fully clear, lookahead does not deflect.

    Sanity check: lookahead must not destabilize already-good paths.
    Agent at (5, 0) heading to (-15, 0).  No fires → direct 'left' wins.
    """
    agent = make_agent(position=(5, 0))
    target = {'name': 'left_bar', 'center_x': -15, 'center_y': 0}

    direction = agent._fire_aware_navigate(target, trusted=[])

    assert direction == 'left', f"Clear path should pick 'left', got '{direction}'"
    print(f"  ✅ Clear path: direction={direction}")


def test_lookahead_picks_correct_side_around_fire():
    """When two detour options exist, lookahead picks the one closer to target.

    Setup: agent at (0, 0), target at (-10, 0), fire at (-5, 0) r=2 exclusion=3.
    Both up-left and down-left detour around the fire.  Symmetric scenario,
    so either is acceptable, but the chosen direction must NOT be 'left'.
    """
    agent = make_agent(position=(0, 0))
    target = {'name': 'left_bar', 'center_x': -15, 'center_y': 0}
    trusted = [fire_dict("center_block", (-5, 0), radius=2)]

    direction = agent._fire_aware_navigate(target, trusted)

    assert direction != 'left', (
        f"Direct 'left' would head toward fire center, got: {direction}"
    )
    assert direction in ('up-left', 'down-left'), f"Got unexpected: {direction}"
    print(f"  ✅ Detour selected: {direction}")


# ─── Runner ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_lookahead_score_returns_one_for_safe_path,
        test_lookahead_score_zero_when_path_enters_exclusion,
        test_lookahead_score_intermediate_for_grazing_path,
        test_lookahead_score_handles_empty_trusted_fires,
        test_lookahead_score_at_target,
        test_lookahead_score_bounds_max_steps,
        test_lookahead_prefers_detour_when_direct_path_clips_fire,
        test_lookahead_does_not_override_immediate_safety,
        test_lookahead_no_change_when_path_already_clear,
        test_lookahead_picks_correct_side_around_fire,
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

"""Strict, full-state "second-best" action lookup for the plant agent.

For a given state, the *second-best* action is the action with the second-highest
Q-value **among actions that were actually observed at that exact state** (i.e.
have a real entry in ``expected_rewards``). Unobserved actions sit at the
Q-table init value and have no transition/reward data, so they are never eligible.

This is the "strict full-state" definition: no climate-cluster imputation. In the
current GMM × weight-band models only ~17% of states have a real second action,
so ``second_best_action`` returns ``(None, None)`` for most states — callers
should render those days as gaps, not zeros.
"""


from collections import defaultdict

import numpy as np


def build_observed_index(expected_rewards):
    """Map each state to the list of actions observed there (one O(N) pass).

    Build once per evaluation and reuse across all days to avoid rescanning the
    full ``expected_rewards`` dict for every (plant, day).
    """
    obs_by_state = defaultdict(list)
    for (s, a) in expected_rewards:
        obs_by_state[s].append(a)
    return obs_by_state


def second_best_action(q_table, expected_rewards, state, obs_by_state=None):
    """Return (action, expected_reward) for the strict full-state second-best.

    The best action is the highest-Q observed action (= the greedy policy at this
    state); the second-best is the next-highest-Q observed action. Returns
    (None, None) when ``state`` is unknown or has fewer than two observed actions.

    Args:
        q_table: {state: {action: q_value}}
        expected_rewards: {(state_tuple, action): avg_reward}
        state: the state tuple (or None).
        obs_by_state: optional precomputed index from ``build_observed_index``;
            built on the fly if omitted.
    """
    if state is None or state not in q_table:
        return None, None

    if obs_by_state is None:
        obs_by_state = build_observed_index(expected_rewards)
    observed = obs_by_state.get(tuple(state), [])
    if len(observed) < 2:
        return None, None

    q_row = q_table[state]
    ranked = sorted(observed, key=lambda a: q_row.get(a, 0.0), reverse=True)
    second = ranked[1]
    return second, expected_rewards.get((tuple(state), int(second)))


# ---------------------------------------------------------------------------
# Optional climate-neighbour fallback (imputed second-best)
# ---------------------------------------------------------------------------
def build_neighbour_index(expected_rewards, weight_idx, climate_dims=(0, 1, 2)):
    """Geometry of every state that has observed actions, for neighbour search.

    Returns (states, weights, climate) where ``states`` is the list of state
    tuples, ``weights`` is each state's weight value (at ``weight_idx``), and
    ``climate`` is the (temp, humidity, par) array of each. Built once and reused
    across days.
    """
    seen = []
    seen_set = set()
    for (s, _a) in expected_rewards:
        if s not in seen_set:
            seen_set.add(s)
            seen.append(s)
    if not seen:
        return [], np.empty(0), np.empty((0, len(climate_dims)))
    weight_vals = np.array([s[weight_idx] for s in seen], dtype=float)
    climate_vals = np.array([[s[d] for d in climate_dims] for s in seen], dtype=float)
    return seen, weight_vals, climate_vals


def climate_neighbour_second_best(state, exclude_action, q_table, expected_rewards,
                                  neighbour_index, weight_idx, obs_by_state,
                                  climate_dims=(0, 1, 2)):
    """Imputed second-best from the most similar *other* state.

    Neighbours are ranked by pnw (weight) closeness first, then by climate
    distance (temp, humidity, par) — "find a similar pnw before looking at other
    attributes." The first neighbour with an action other than ``exclude_action``
    donates its best such action (by Q) and that action's expected reward.

    Returns (action, reward) or (None, None) if no neighbour qualifies.
    """
    states, weights, climate = neighbour_index
    if not states:
        return None, None

    w = float(state[weight_idx])
    c = np.array([state[d] for d in climate_dims], dtype=float)
    dw = np.abs(weights - w)
    dc = ((climate - c) ** 2).sum(axis=1)
    # lexsort: last key is primary -> primary dw (similar pnw), secondary dc.
    order = np.lexsort((dc, dw))

    for i in order:
        s2 = states[i]
        if s2 == state:
            continue
        alts = [a for a in obs_by_state.get(s2, []) if a != exclude_action]
        if not alts:
            continue
        q2 = q_table.get(s2, {})
        best = max(alts, key=lambda a: q2.get(a, 0.0))
        return best, expected_rewards.get((tuple(s2), int(best)))

    return None, None

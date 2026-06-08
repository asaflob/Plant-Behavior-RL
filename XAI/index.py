"""Build a counterfactual index from a trained Q-table and observed transitions.

The index is a self-contained set of dictionaries that lets downstream tools
(walkers, decision DAGs, plots) reason about "what-if" trajectories without
needing access to the raw MDP transitions at inference time.

Index fields:
    optimal_successor[s]      = modal next state under the greedy policy
    alt_first_step[(s, a)]    = modal next state if the agent takes action `a`
    alt_actions[s]            = top-K actions by Q + the worst observed action
    advantage[s]              = {a: Q*(s) - Q(s, a)}  (>= 0)
"""


def _modal_next_state(next_state_counts):
    """Return the most-frequent next state from a {next_state: count} dict, or None."""
    if not next_state_counts:
        return None
    return max(next_state_counts.items(), key=lambda kv: kv[1])[0]


def build_counterfactual_index(q_table, transitions, top_k=3):
    """Build the 4-dict counterfactual index from Q-table and transitions.

    Args:
        q_table: {state: {action: q_value}}
        transitions: {state: {action: {next_state: count}}}
        top_k: number of top-Q actions to retain in alt_actions[s].

    Returns:
        dict with keys: optimal_successor, alt_first_step, alt_actions, advantage.
    """
    optimal_successor = {}
    alt_first_step = {}
    alt_actions = {}
    advantage = {}

    for s, q_per_a in q_table.items():
        if s not in transitions:
            continue

        sorted_a = sorted(q_per_a.items(), key=lambda kv: kv[1], reverse=True)
        best_a, best_q = sorted_a[0]

        optimal_successor[s] = _modal_next_state(transitions[s].get(best_a))

        picks = [a for a, _ in sorted_a[:top_k]]

        # Worst *observed* action: only actions with real transition data give
        # a meaningful rollout. Unobserved actions stay at the Q-init value and
        # have no successor to walk from.
        observed = list(transitions[s].keys())
        if observed:
            worst_observed = min(observed, key=lambda a: q_per_a.get(a, 0.0))
            if worst_observed not in picks:
                picks.append(worst_observed)
        alt_actions[s] = picks

        for a in picks:
            alt_first_step[(s, a)] = _modal_next_state(transitions[s].get(a))

        advantage[s] = {a: best_q - q for a, q in q_per_a.items()}

    return {
        "optimal_successor": optimal_successor,
        "alt_first_step": alt_first_step,
        "alt_actions": alt_actions,
        "advantage": advantage,
    }

"""Three plots that lean on the counterfactual index in a saved agent pkl:

  1. State-flow field   — for each climate cluster, arrow s -> optimal_successor[s]
                          aggregated across weight bands. Reveals attractors.
  2. Reward ribbons     — N starts walked under pi* via the index; cumulative
                          weight gain over T days.
  3. Advantage × visits — for each state, (visits to (s, best_a)) vs (best Q
                          minus 2nd-best Q). Flags high-stakes, sparse-data calls.
"""

import os
import sys
import pickle
from collections import defaultdict

# Allow running this file directly (IDE Run button), not just `python -m XAI.model_overview`.
# When launched as a script, the file's directory (XAI/) ends up on sys.path but the
# project root does not, so `from XAI.counterfactual import ...` would fail otherwise.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np

from XAI.counterfactual import trajectory_and_actions, cumulative_reward


CLIMATE_DIMS = (0, 1)  # (avg_temp, avg_humidity) — for the projection plots


def load_agent(path):
    with open(path, "rb") as f:
        agent = pickle.load(f)
    required = ("optimal_successor", "alt_first_step", "alt_actions", "advantage")
    missing = [k for k in required if k not in agent]
    if missing:
        raise ValueError(
            f"Model file missing counterfactual-index keys {missing}. "
            "Retrain with the current train_agent_with_GMM.py."
        )
    return agent


# -----------------------------------------------------------------------------
# #8 — State-flow field on the climate plane
# -----------------------------------------------------------------------------
def plot_state_flow(agent, out_path):
    """Aggregate s -> optimal_successor[s] by climate cluster, then quiver-plot."""
    tx, hx = CLIMATE_DIMS

    # Group successor arrows by source climate cluster (temp, humidity), since
    # multiple weight bins share the same climate state.
    bucket = defaultdict(list)
    for s, ns in agent["optimal_successor"].items():
        if ns is None or ns == s:
            continue
        climate = (s[tx], s[hx])
        bucket[climate].append((ns[tx], ns[hx]))

    if not bucket:
        print("[#8] No optimal_successor arrows to draw. Skipping.")
        return

    xs, ys, us, vs = [], [], [], []
    for (t, h), succs in bucket.items():
        nt = float(np.mean([p[0] for p in succs]))
        nh = float(np.mean([p[1] for p in succs]))
        xs.append(t)
        ys.append(h)
        us.append(nt - t)
        vs.append(nh - h)

    fig, ax = plt.subplots(figsize=(11, 8))
    magnitudes = np.hypot(us, vs)
    ax.quiver(
        xs, ys, us, vs, magnitudes,
        angles="xy", scale_units="xy", scale=1.0,
        cmap="viridis", width=0.003, alpha=0.85,
    )
    ax.scatter(xs, ys, c="black", s=8, alpha=0.4, zorder=3)
    ax.set_xlabel("avg_temp (°C)")
    ax.set_ylabel("avg_humidity (%)")
    ax.set_title("Optimal-policy state flow on the climate plane\n"
                 "(arrow = expected next-state offset under π*)")
    ax.grid(True, alpha=0.3, linestyle="--")

    cbar = plt.colorbar(ax.collections[0], ax=ax)
    cbar.set_label("|Δ climate| (units of one step)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[#8] Saved state-flow field to {out_path}")


# -----------------------------------------------------------------------------
# #9 — Cumulative-reward ribbons under the optimal policy
# -----------------------------------------------------------------------------
def plot_reward_ribbons(agent, out_path, n_starts=30, T=60, seed=0):
    weight_idx = agent.get("weight_idx", 0)

    # Pick starting states with the lowest weight (early-growth bias) — same
    # filter used by the trainer to seed iterations.
    candidates = [s for s in agent["alt_actions"].keys()]
    candidates.sort(key=lambda s: s[weight_idx])
    pool = candidates[: max(n_starts * 5, n_starts)]  # bottom 5x weights

    rng = np.random.default_rng(seed)
    if len(pool) > n_starts:
        idx = rng.choice(len(pool), size=n_starts, replace=False)
        starts = [pool[i] for i in idx]
    else:
        starts = pool

    if not starts:
        print("[#9] No starts available. Skipping.")
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    all_curves = []
    for s0 in starts:
        states, _actions = trajectory_and_actions(s0, agent, max_steps=T)
        if len(states) < 2:
            continue
        y = cumulative_reward(states, weight_idx=weight_idx)
        ax.plot(range(len(y)), y, color="#2e7d32", alpha=0.25, lw=1.2)
        all_curves.append(np.asarray(y))

    # Mean curve (pad short trajectories with NaN so they're ignored)
    if all_curves:
        max_len = max(c.shape[0] for c in all_curves)
        padded = np.full((len(all_curves), max_len), np.nan)
        for i, c in enumerate(all_curves):
            padded[i, : c.shape[0]] = c
        mean_curve = np.nanmean(padded, axis=0)
        ax.plot(range(max_len), mean_curve, color="#1b5e20", lw=2.5, label="mean")

    ax.axhline(0, color="grey", alpha=0.4, linestyle=":")
    ax.set_xlabel("day")
    ax.set_ylabel("cumulative weight gain (g)")
    ax.set_title(f"Cumulative reward under π* — {len(all_curves)} starts × {T} days")
    ax.grid(True, alpha=0.3, linestyle="--")
    if all_curves:
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[#9] Saved reward ribbons to {out_path}")


# -----------------------------------------------------------------------------
# #10 — Advantage gap vs visit count (trust diagnostic)
# -----------------------------------------------------------------------------
def plot_advantage_vs_visits(agent, out_path):
    advantage = agent["advantage"]
    alt_actions = agent["alt_actions"]
    visit_counts = agent.get("visit_counts")

    use_proxy = visit_counts is None
    if use_proxy:
        print("[#10] visit_counts missing from model; using "
              "len(alt_actions[s]) as a proxy for data density.")

    xs, ys = [], []
    for s, adv_per_a in advantage.items():
        if not adv_per_a:
            continue
        sorted_adv = sorted(adv_per_a.values())
        if len(sorted_adv) < 2:
            continue
        # smallest advantage is 0 (best action itself); next smallest is the
        # gap from best to 2nd-best.
        gap = sorted_adv[1]
        if gap < 0:
            continue  # numerical noise

        best_a = alt_actions.get(s, [None])[0]
        if use_proxy:
            x = len(alt_actions.get(s, []))
        else:
            x = visit_counts.get((s, best_a), 0)

        xs.append(x)
        ys.append(gap)

    if not xs:
        print("[#10] No data points to plot. Skipping.")
        return

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(xs, ys, s=14, alpha=0.45, c="#1565c0", edgecolors="none")

    # Highlight the "risky" quadrant: high stakes (large gap) + low data.
    if not use_proxy and xs.max() > 0:
        x_thresh = np.quantile(xs, 0.20)  # bottom 20% visit count
        y_thresh = np.quantile(ys, 0.80)  # top 20% advantage gap
        risky = (xs <= x_thresh) & (ys >= y_thresh)
        if risky.any():
            ax.scatter(xs[risky], ys[risky], s=28, alpha=0.9,
                       c="#c62828", edgecolors="black", linewidth=0.4,
                       label=f"high-stakes, data-sparse (n={int(risky.sum())})")
            ax.axvline(x_thresh, color="#c62828", alpha=0.25, linestyle="--")
            ax.axhline(y_thresh, color="#c62828", alpha=0.25, linestyle="--")
            ax.legend(loc="best")

    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel(
        "visit count for (s, best_a)" if not use_proxy
        else "actions observed from s  (proxy)"
    )
    ax.set_ylabel("advantage of best over 2nd-best action  (Q* − Q₂)")
    ax.set_title("Per-state decision confidence vs data density")
    ax.grid(True, alpha=0.3, which="both", linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[#10] Saved advantage × visits scatter to {out_path}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
def run_model_overview(model_path, out_dir="model_overview", n_starts=30, days=60):
    agent = load_agent(model_path)
    os.makedirs(out_dir, exist_ok=True)
    soil = agent.get("soil_type", "model")

    plot_state_flow(agent, os.path.join(out_dir, f"state_flow_{soil}.png"))
    plot_reward_ribbons(
        agent, os.path.join(out_dir, f"reward_ribbons_{soil}.png"),
        n_starts=n_starts, T=days,
    )
    plot_advantage_vs_visits(agent, os.path.join(out_dir, f"advantage_vs_visits_{soil}.png"))


if __name__ == "__main__":
    MODEL_PATH = "q_agent_sand_gmm_500_act_50_DT_GRANULARITY_new_state.pkl"
    OUT_DIR = "model_overview"
    N_STARTS = 30
    DAYS = 60

    run_model_overview(MODEL_PATH, OUT_DIR, N_STARTS, DAYS)

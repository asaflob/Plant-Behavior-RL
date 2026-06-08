import pandas as pd
import numpy as np
import os
from MDP_cluster import PlantMDPCluster
import pickle
import matplotlib.pyplot as plt
from q_learning_algo import q_learning
from sklearn.preprocessing import MinMaxScaler
from sklearn.mixture import GaussianMixture  # <--- ייבוא ה-GMM
from XAI.index import build_counterfactual_index

#todo fix this visualize
def visualize_clustering_process(df, state_cols, num_states, soil_type):
    """
    מייצר גרף 'לפני ואחרי' של תהליך ה-GMM על טמפרטורה ולחות.
    """
    print("Generating Clustering Visualization (Before vs. After)...")

    # 1. נרמול (כמו באימון האמיתי)
    scaler = MinMaxScaler()
    df_normalized = pd.DataFrame(scaler.fit_transform(df[state_cols]), columns=state_cols)

    # 2. הרצת GMM
    gmm = GaussianMixture(n_components=num_states, random_state=42, n_init=5)
    cluster_labels = gmm.fit_predict(df_normalized)

    # חילוץ מרכזי הכובד והמרתם חזרה ליחידות המקוריות (מעלות ואחוזים)
    centroids_real = scaler.inverse_transform(gmm.means_)

    # 3. ציור הגרפים
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # גרף 1: לפני (נתונים גולמיים)
    ax1.scatter(df['avg_temp'], df['avg_humidity'], c='gray', alpha=0.5, edgecolors='w', s=40)
    ax1.set_title(f'Before GMM: Raw Climate Data ({soil_type})', fontsize=16)
    ax1.set_xlabel('Average Temperature (°C)', fontsize=12)
    ax1.set_ylabel('Average Humidity (%)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # גרף 2: אחרי (צבוע לפי קלאסטרים + סימון מרכזים)
    # משתמשים במפת צבעים (cmap) כדי לתת צבע שונה לכל קלאסטר
    scatter = ax2.scatter(df['avg_temp'], df['avg_humidity'], c=cluster_labels, cmap='tab20', alpha=0.6, s=40)

    # מוסיפים את מרכזי הכובד (Centroids) - ניקח רק את העמודות של טמפ' ולחות
    # נניח ש-state_cols מסודר ככה: ['avg_temp', 'avg_humidity', 'avg_par']
    temp_idx = state_cols.index('avg_temp')
    humid_idx = state_cols.index('avg_humidity')

    ax2.scatter(centroids_real[:, temp_idx], centroids_real[:, humid_idx],
                c='red', marker='*', s=150, edgecolor='black', linewidth=1, label='Cluster Centroids (States)')

    ax2.set_title(f'After GMM: {num_states} Climate States Assigned', fontsize=16)
    ax2.set_xlabel('Average Temperature (°C)', fontsize=12)
    ax2.set_ylabel('Average Humidity (%)', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plot_filename = f"gmm_clustering_visual_{soil_type}_{num_states}.png"
    plt.savefig(plot_filename, dpi=300)
    print(f"Saved clustering visualization as '{plot_filename}'")
    plt.show()
    plt.close()

def train_plant_agent():
    # ==============================================================================
    # 0. הגדרות (Configuration)
    # ==============================================================================

    NUM_ACTIONS = 50 #todo change

    # --- Weight source configuration --------------------------------------
    # Which physical quantity feeds the *state* weight dimension and the *reward*.
    #   'pnw'          = plant net weight: clean, monotonic growth signal.
    #   'start_weight' = total pot weight at 4am: directly measured but noisy
    #                    (water flux dominates; ~7.5% of days the pot loses
    #                    weight on days the plant actually grew — see analysis).
    # Set either back to 'start_weight' to reproduce the original model.
    STATE_WEIGHT_COL = 'pnw'
    REWARD_WEIGHT_COL = 'pnw'

    # שם הקובץ הסופי שיצרנו ב-Pipeline
    input_file = os.path.join("data", "mdp_with_pnw.parquet")

    # ==============================================================================
    # 1. הכנת הנתונים (Data Preprocessing)
    # ==============================================================================
    print(f"Loading data from {input_file}...")
    try:
        df = pd.read_parquet(input_file)
    except FileNotFoundError:
        print("Error: Input file not found. Run the data_execution pipeline first.")
        return

    # --- סינון לפי סוג קרקע ---
    ACTION_CALC_METHOD = 'DT_GRANULARITY' #EVAPORATION_PERCENTAGE, DT_NORMALIZED, DT_GRANULARITY
    target_soil = 'sand'  # todo change to soil/sand
    print(f"Filtering data for soil type: '{target_soil}'...")

    if 'soil_type' in df.columns:
        df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    if df.empty:
        print("CRITICAL: No data found.")
        return

    # ============================================================
    # === Action Calculation Logic ===
    # ============================================================
    _required_non_null = ['dt', 'start_weight', 'end_weight', 'avg_temp', 'avg_humidity', 'avg_par']
    _required_non_null += [c for c in (STATE_WEIGHT_COL, REWARD_WEIGHT_COL) if c not in _required_non_null]
    df = df.dropna(subset=_required_non_null)

    # Defensive: drop physically-impossible negative transpiration (sensor glitch).
    # The data pipeline already filters these, but the pipeline file is untracked
    # and has regressed before — so guard here too. dt<0 rows would otherwise land
    # in a spurious low action bin and shift the pd.cut edges for every row.
    _neg_dt = int((df['dt'] < 0).sum())
    if _neg_dt:
        print(f"  Dropping {_neg_dt} rows with dt < 0 (sensor glitch).")
        df = df[df['dt'] >= 0].copy()

    print(f"Calculating Actions using method: {ACTION_CALC_METHOD}")

    if ACTION_CALC_METHOD == 'DT_NORMALIZED':
        min_dt = df['dt'].min()
        max_dt = df['dt'].max()
        df['stomatal_opening'] = (df['dt'] - min_dt) / (max_dt - min_dt)
        df['action_discrete'] = pd.cut(df['stomatal_opening'], bins=NUM_ACTIONS, labels=False)

    elif ACTION_CALC_METHOD == 'EVAPORATION_PERCENTAGE':
        # Drop rows where pnw is non-positive — otherwise 100*dt/pnw explodes
        # (we saw ~287 such rows with pnw<=0 producing E% in the ±40,000% range).
        PNW_MIN = 1.0  # grams
        bad_pnw = (df['pnw'].isna()) | (df['pnw'] <= PNW_MIN)
        if bad_pnw.any():
            print(f"  Dropping {int(bad_pnw.sum())} rows with pnw <= {PNW_MIN}")
            df = df[~bad_pnw].copy()

        df['evap_pct'] = (df['dt'] / df['pnw']) * 100
        df['evap_pct'] = df['evap_pct'].replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['evap_pct'])
        df['action_discrete'] = pd.cut(df['evap_pct'], bins=NUM_ACTIONS, labels=False)

    elif ACTION_CALC_METHOD == 'DT_GRANULARITY':
        df['action_discrete'] = pd.cut(df['dt'], bins=NUM_ACTIONS, labels=False)

    # ============================================================
    # === Normalization + GMM ===
    # ============================================================

    print("Normalizing data and applying GMM...")

    state_cols = ['avg_temp', 'avg_humidity', 'avg_par']

    scaler = MinMaxScaler()
    df_normalized = pd.DataFrame(scaler.fit_transform(df[state_cols]), columns=state_cols)

    NUM_STATES = 500 #todo #sand 500 #soil 116
    print(f"Running final GMM with {NUM_STATES} components...")

    gmm = GaussianMixture(n_components=NUM_STATES, random_state=42, n_init=5)
    cluster_labels = gmm.fit_predict(df_normalized)
    centroids_real = scaler.inverse_transform(gmm.means_)

    df[state_cols] = centroids_real[cluster_labels]

    WEIGHT_GRAN_FOR_STATE = 5
    df['weight_state'] = (df[STATE_WEIGHT_COL] / WEIGHT_GRAN_FOR_STATE).round() * WEIGHT_GRAN_FOR_STATE

    temp_file = "temp_data_for_training.parquet"
    df.to_parquet(temp_file)

    # ==============================================================================
    # 2. בניית המודל (MDP Construction)
    # ==============================================================================
    print("Building MDP directly from GMM states X Weight...")

    mdp_state_cols = state_cols + ['weight_state']

    mdp_model = PlantMDPCluster(
        data_path=temp_file,
        state_cols=mdp_state_cols,
        action_col='action_discrete',
        weight_col=REWARD_WEIGHT_COL
    )
    mdp_model.process_data()
    mdp_model.print_occupancy_stats()

    # ==============================================================================
    # 3. הגדרת הסביבה
    # ==============================================================================
    def get_env_step(state, action):
        # q_learning masks invalid actions, so this should never fire.
        # Assert loudly if it does — a silent poison reward (-1e6) used to set a
        # ~10,000 floor on the convergence delta.
        assert state in mdp_model.transitions and action in mdp_model.transitions[state], (
            f"Invalid (state, action) reached env: ({state}, {action}). "
            "Action masking in q_learning is broken."
        )

        next_states_dict = mdp_model.transitions[state][action]
        candidates = list(next_states_dict.keys())
        counts = list(next_states_dict.values())
        probs = np.array(counts) / sum(counts)

        next_state_idx = np.random.choice(len(candidates), p=probs)
        next_state = candidates[next_state_idx]

        # --- התיקון הקריטי כאן! מורידים את ה-str() ---
        reward = mdp_model.expected_rewards.get((state, action), 0)

        return next_state, reward

    # ==============================================================================
    # Q-Learning
    # ==============================================================================
    print(f"\nStarting Q-Learning Execution for {target_soil}...")

    THRESHOLD = 0.2 #todo 1e-4
    Q_table, convergence_history = q_learning(
        mdp_model=mdp_model,
        env_step_func=get_env_step,
        num_actions=NUM_ACTIONS,
        threshold=THRESHOLD
    )

    if os.path.exists(temp_file):
        os.remove(temp_file)

    # ==============================================================================
    # 5. יצירת גרף התכנסות (Convergence Plot)
    # ==============================================================================
    print("Generating convergence plot...")

    # Two-panel plot: left shows the full history (early instability dominates
    # the scale and hides the threshold crossing); right zooms into the tail
    # so the threshold line and converged values are actually distinguishable.
    fig, (ax_full, ax_tail) = plt.subplots(1, 2, figsize=(16, 6))

    ax_full.plot(convergence_history, color='blue', alpha=0.5, label='Max Q-value Change (Delta)')
    ax_full.axhline(y=THRESHOLD, color='red', linestyle='--', label=f'Convergence Threshold ({THRESHOLD})')
    ax_full.set_title(f'Q-Learning Convergence — Full History ({target_soil})', fontsize=13)
    ax_full.set_xlabel('iteration', fontsize=12)
    ax_full.set_ylabel('Max Delta (Change) in Q-values', fontsize=12)
    ax_full.grid(True, which="both", ls="--", alpha=0.5)
    ax_full.legend()

    tail_n = min(500, len(convergence_history))
    tail_start = len(convergence_history) - tail_n
    tail_x = range(tail_start, len(convergence_history))
    tail_y = convergence_history[tail_start:]

    ax_tail.plot(tail_x, tail_y, color='blue', alpha=0.7, label='Max Q-value Change (Delta)')
    ax_tail.axhline(y=THRESHOLD, color='red', linestyle='--', label=f'Convergence Threshold ({THRESHOLD})')
    ax_tail.set_title(f'Last {tail_n} Iterations (Zoomed)', fontsize=13)
    ax_tail.set_xlabel('iteration', fontsize=12)
    ax_tail.set_ylabel('Max Delta (Change) in Q-values', fontsize=12)
    ax_tail.grid(True, which="both", ls="--", alpha=0.5)
    ax_tail.legend()

    plt.tight_layout()

    plot_filename = f"convergence_plot_{target_soil}_gmm.png"
    plt.savefig(plot_filename, dpi=300)
    print(f"Plot saved as {plot_filename}")

    # ==============================================================================
    # 6. בניית אינדקס "מה היה אם" (Counterfactual Index) ושמירת המודל
    # ==============================================================================
    print("Building counterfactual index for XAI...")
    # Convert defaultdict-of-defaultdicts to plain dicts so the index (and any
    # downstream reader) doesn't accidentally mutate the MDP on lookup.
    transitions_plain = {
        s: {a: dict(ns) for a, ns in acts.items()}
        for s, acts in mdp_model.transitions.items()
    }
    cf_index = build_counterfactual_index(Q_table, transitions_plain, top_k=3)

    # Per-(state, action) visit count, summed across observed next states.
    # Used by XAI diagnostics (e.g. advantage × visits scatter) to flag
    # high-stakes decisions made on sparse data.
    visit_counts = {
        (s, a): sum(ns_counts.values())
        for s, acts in transitions_plain.items()
        for a, ns_counts in acts.items()
    }

    model_filename = f"q_agent_{target_soil}_gmm_{NUM_STATES}_act_{NUM_ACTIONS}_{ACTION_CALC_METHOD}_w-{STATE_WEIGHT_COL}_new_state.pkl"
    print(f"\nSaving model to {model_filename}...")

    model_data = {
        "q_table": Q_table,
        "soil_type": target_soil,
        "num_actions": NUM_ACTIONS,
        "action_method": ACTION_CALC_METHOD,
        "clustering_method": "GMM",
        "num_states": NUM_STATES,
        "optimal_policy": {s: max(Q_table[s], key=Q_table[s].get) for s in mdp_model.states if Q_table[s]},
        "expected_rewards": mdp_model.expected_rewards,
        # State schema metadata for the counterfactual walkers/plotters:
        # state = (avg_temp, avg_humidity, avg_par, weight_state), so weight
        # lives at the LAST tuple position. cumulative_reward / plot_experiment
        # need this index to read the weight dimension correctly.
        "state_cols": mdp_state_cols,
        "weight_idx": len(mdp_state_cols) - 1,
        # Which data column the state weight dim and the reward were built from.
        # Lets the evaluation/XAI code match the real plant on the right quantity
        # (state weight) while reading rewards from the right one too.
        "state_weight_col": STATE_WEIGHT_COL,
        "reward_weight_col": REWARD_WEIGHT_COL,
        # Counterfactual index (XAI):
        "optimal_successor": cf_index["optimal_successor"],
        "alt_first_step":    cf_index["alt_first_step"],
        "alt_actions":       cf_index["alt_actions"],
        "advantage":         cf_index["advantage"],
        "visit_counts":      visit_counts,
    }

    with open(model_filename, "wb") as f:
        pickle.dump(model_data, f)

    print("Model saved successfully!")

if __name__ == "__main__":
    train_plant_agent()
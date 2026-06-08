import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import random
import ast
from collections import defaultdict

from XAI.second_best import (build_observed_index, second_best_action,
                             build_neighbour_index, climate_neighbour_second_best)


def _draw_second_best(ax, days, values, sources, label):
    """Overlay the second-best series with source-aware markers and segments.

    - filled black dots: real full-state second-best ('real')
    - hollow black dots: climate-neighbour imputed second-best ('imputed')
    - connecting segment is solid when both endpoints are real, dotted if either
      endpoint is imputed.
    """
    days = np.asarray(days, dtype=float)
    values = np.asarray(values, dtype=float)
    sources = list(sources)

    idx = [i for i in range(len(values)) if not np.isnan(values[i])]
    for k in range(len(idx) - 1):
        i, j = idx[k], idx[k + 1]
        # Only connect dots on consecutive days; gaps stay unconnected.
        if days[j] - days[i] != 1:
            continue
        both_real = sources[i] == 'real' and sources[j] == 'real'
        ax.plot([days[i], days[j]], [values[i], values[j]], color='black',
                linestyle='-' if both_real else ':', linewidth=1.5, zorder=4)

    real = [i for i in idx if sources[i] == 'real']
    imp = [i for i in idx if sources[i] == 'imputed']
    if real:
        ax.scatter(days[real], values[real], facecolors='black', edgecolors='black',
                   s=42, zorder=6, label=f'{label} (observed, {len(real)})')
    if imp:
        ax.scatter(days[imp], values[imp], facecolors='none', edgecolors='black',
                   s=46, linewidths=1.4, zorder=6, label=f'{label} (climate-neighbour, {len(imp)})')


# =====================================================================
# State-matching helpers (shared by all GMM cluster-model evaluators)
# =====================================================================
def build_climate_index(known_states):
    """Group known states by their climate centroid (first 3 dims).

    Returns (climate_keys, climate_array, by_climate) so a real plant row can be
    matched to its nearest climate cluster in one vectorized argmin instead of a
    per-row Python scan over every state.
    """
    by_climate = defaultdict(list)
    for s in known_states:
        by_climate[(s[0], s[1], s[2])].append(s)
    climate_keys = list(by_climate.keys())
    climate_array = np.array(climate_keys, dtype=float)
    return climate_keys, climate_array, by_climate


def resolve_cluster_state(row, climate_index, state_weight_col, weight_idx):
    """Closest GMM cluster state to a real plant row.

    Nearest climate centroid (temp, humidity, par), then the nearest weight band
    *on the column the state was actually built from* (``state_weight_col`` →
    e.g. 'pnw'), compared at ``weight_idx`` in the state tuple. This is the
    config-aware replacement for the hard-coded ``abs(s[3] - start_weight)``.
    """
    climate_keys, climate_array, by_climate = climate_index
    current = np.array([row['avg_temp'], row['avg_humidity'], row['avg_par']], dtype=float)
    nearest = int(np.argmin(((climate_array - current) ** 2).sum(axis=1)))
    candidates = by_climate[climate_keys[nearest]]
    w_real = row[state_weight_col]
    return min(candidates, key=lambda s: abs(s[weight_idx] - w_real))
#q_agent_sand_w5_t2_h10_actions_10
#q_agent_soil_w5_t2_h10_actions_10


#q_agent_soil_w5_t2_h10_p100_actions_50
#q_agent_soil_w5_t2_h10_p100_actions_10
#q_agent_sand_w5_t2_h10_p100_actions_50
#q_agent_sand_w5_t2_h10_p100_actions_10

def normalize_real_action(val, min_val, max_val, num_actions):
    """ממיר את ה-dt האמיתי למספר פעולה בדיד (0-9 או 0-49)"""
    if val < min_val: val = min_val
    if val > max_val: val = max_val

    # נרמול ל-0 עד 1
    norm = (val - min_val) / (max_val - min_val)

    # המרה ל-Bin (למשל 0 עד 49)
    action = int(norm * num_actions)
    if action >= num_actions: action = num_actions - 1
    return action


def compare_real_vs_agent():
    # NOTE: LEGACY / DEAD. Reads a data file that no longer exists and uses the
    # pre-GMM (w_grid/temp_grid) state encoding. Not updated for the pnw weight
    # switch. The live evaluators are analyze_experiment_prediction_per_experiment
    # and analyze_experiment_prediction_random_plant.
    # ==========================================
    # 1. הגדרות וטעינה
    # ==========================================
    # וודא שאתה טוען את המודל הנכון (עם 10 או 50 פעולות)
    model_path = "q_agent_sand_w5_t2_h10_p100_actions_10.pkl"  # <--- עדכן לשם הקובץ שיצרת
    data_path = os.path.join("data", "tomato_mdp_ready_with_temp_humidity.parquet")

    if not os.path.exists(model_path) or not os.path.exists(data_path):
        print("Error: Files not found.")
        return

    # טעינת המודל
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    policy = model_data['optimal_policy']
    gran = model_data['granularities']

    # אם לא שמרנו במודל את מספר הפעולות, ננחש לפי המקסימום בטבלה
    max_policy_action = max(policy.values())
    NUM_ACTIONS = max_policy_action + 1  # (אם המקסימום הוא 9, אז יש 10 פעולות)
    print(f"Model loaded. Granularities: {gran}, Actions detected: {NUM_ACTIONS}")

    # טעינת הדאטה
    df = pd.read_parquet(data_path)
    # סינון לפי סוג האדמה של המודל
    target_soil = model_data.get('soil_type', 'soil')
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    # חישוב גבולות גלובליים (כדי לתרגם את ה-dt לפעולה)
    global_min_dt = df['dt'].min()
    global_max_dt = df['dt'].max()

    # ==========================================
    # 2. בחירת ניסוי (Experiment) להשוואה
    # ==========================================
    # נבחר את הצמח עם הכי הרבה ימים, שיהיה מעניין
    plant_counts = df['unique_id'].value_counts()
    best_plant_id = plant_counts.idxmax()

    print(f"Analyzing Plant ID: {best_plant_id} ({plant_counts.max()} days)")

    plant_data = df[df['unique_id'] == best_plant_id].sort_values('date')

    # ==========================================
    # 3. הרצת הסימולציה יום אחרי יום
    # ==========================================
    days = []
    real_actions = []
    agent_actions = []
    temps = []

    misses = 0  # כמה פעמים לסוכן לא הייתה תשובה

    for _, row in plant_data.iterrows():
        # א. נתונים גולמיים
        w_raw = row['start_weight']
        t_raw = row['avg_temp']
        h_raw = row['avg_humidity']
        dt_raw = row['dt']

        # ב. חישוב הפעולה שהצמח האמיתי עשה
        real_act = normalize_real_action(dt_raw, global_min_dt, global_max_dt, NUM_ACTIONS)

        # ג. הכנת המצב לסוכן (עיגול לפי הגרנולריות של המודל)
        w_grid = round(w_raw / gran['weight']) * gran['weight']
        t_grid = round(t_raw / gran['temp']) * gran['temp']
        h_grid = round(h_raw / gran['humid']) * gran['humid']

        state = (w_grid, t_grid, h_grid)

        # ד. שאלת הסוכן
        if state in policy:
            agent_act = policy[state]
        else:
            # אם המצב לא מוכר, נסמן כ-NaN (כדי שיופיע כחור בגרף)
            agent_act = None
            misses += 1

        days.append(row['day_num'])
        real_actions.append(real_act)
        agent_actions.append(agent_act)
        temps.append(t_raw)

    print(f"Simulation done. Agent didn't know what to do in {misses}/{len(days)} days.")

    # ==========================================
    # 4. ציור הגרף
    # ==========================================
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # ציר Y שמאלי - הפעולות
    ax1.set_xlabel('Day in Experiment')
    ax1.set_ylabel('Stomatal Opening (Action Level)', color='black')

    # קו כחול - צמח אמיתי
    line1, = ax1.plot(days, real_actions, label='Real Plant Behavior', color='blue', linewidth=2, marker='o', alpha=0.6)

    # קו אדום - סוכן
    line2, = ax1.plot(days, agent_actions, label='Agent Recommendation', color='red', linewidth=2, linestyle='--',
                      marker='x')

    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_ylim(-0.5, NUM_ACTIONS + 0.5)
    ax1.grid(True, alpha=0.3)

    # (אופציונלי) ציר Y ימני - טמפרטורה, כדי להבין הקשר
    ax2 = ax1.twinx()
    ax2.set_ylabel('Temperature (°C)', color='gray')
    line3, = ax2.plot(days, temps, label='Temperature', color='gray', linestyle=':', alpha=0.5)
    ax2.tick_params(axis='y', labelcolor='gray')

    # כותרת ומקרא
    plt.title(f'Real Plant vs. Agent Strategy\n(Plant ID: {best_plant_id})', fontsize=16)

    # איחוד מקרא (Legend)
    lines = [line1, line2, line3]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')

    plt.tight_layout()
    plt.show()

#################################

def get_real_action_from_dt(dt_val, min_dt, max_dt, num_actions):
    """ממיר את ה-dt האמיתי למספר פעולה בדיד (0-9)"""
    if pd.isna(dt_val): return None

    # נרמול ל-0 עד 1
    if max_dt == min_dt:
        normalized = 0
    else:
        normalized = (dt_val - min_dt) / (max_dt - min_dt)

    normalized = max(0.0, min(1.0, normalized))
    action = int(normalized * num_actions)
    if action >= num_actions: action = num_actions - 1
    return action


def analyze_experiment_prediction():
    # NOTE: LEGACY / DEAD. Input parquet (tomato_mdp_final_filtered) is missing and
    # this predates the GMM cluster state + pnw weight switch. Use the live
    # analyze_experiment_prediction_per_experiment instead.
    # ==========================================
    # 1. הגדרות וטעינה
    # ==========================================
    model_file = "q_agent_soil_w5_t2_h10_p100_actions_50_21-3-2026.pkl"
    data_file = os.path.join("data", "tomato_mdp_final_filtered.parquet")

    if not os.path.exists(model_file):
        print(f"Error: Model file '{model_file}' not found.")
        return
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return

    # טעינת המודל
    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    policy = agent_data['optimal_policy']
    gran = agent_data['granularities']

    max_act_in_policy = max(policy.values())
    NUM_ACTIONS = max_act_in_policy + 1
    print(f"Agent Config -> Granularities: {gran}, Actions: {NUM_ACTIONS}")

    # טעינת הדאטה
    print("Loading Data...")
    df = pd.read_parquet(data_file)
    target_soil = agent_data.get('soil_type', 'soil')
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    GLOBAL_MIN_DT = df['dt'].min()
    GLOBAL_MAX_DT = df['dt'].max()

    # ==========================================
    # 2. בחירת צמח (ניסוי) לבדיקה
    # ==========================================
    # כאן אפשר להחליף לבחירה רנדומלית אם רוצים
    best_plant = df['unique_id'].value_counts().idxmax()
    print(f"\nAnalyzing Prediction for Plant ID: {best_plant}")

    plant_df = df[df['unique_id'] == best_plant].sort_values('day_num')
    # import random
    #
    # # סופרים כמה ימים יש לכל צמח
    # plant_counts = df['unique_id'].value_counts()
    #
    # # מסננים רק צמחים שיש להם לפחות 15 יום (כדי לא ליפול על ניסוי שהופסק באמצע)
    # valid_plants = plant_counts[plant_counts > 15].index.tolist()
    #
    # if not valid_plants:
    #     print("No plants with enough data found.")
    #     return
    #
    # # בוחרים אחד רנדומלי מתוך הרשימה הטובה
    # best_plant = random.choice(valid_plants)
    #
    # print(f"\nAnalyzing RANDOM Plant ID: {best_plant} (Total days: {plant_counts[best_plant]})")
    #
    # plant_df = df[df['unique_id'] == best_plant].sort_values('day_num')

    # ==========================================
    # 3. הריצה: יום אחרי יום
    # ==========================================
    results = []
    correct_predictions = 0
    total_known_states = 0

    for _, row in plant_df.iterrows():
        w_real = row['start_weight']
        t_real = row['avg_temp']
        h_real = row['avg_humidity']
        dt_real = row['dt']

        real_action = get_real_action_from_dt(dt_real, GLOBAL_MIN_DT, GLOBAL_MAX_DT, NUM_ACTIONS)

        w_grid = round(w_real / gran['weight']) * gran['weight']
        t_grid = round(t_raw / gran['temp']) * gran['temp'] if 't_raw' in locals() else round(t_real / gran['temp']) * \
                                                                                        gran['temp']
        h_grid = round(h_real / gran['humid']) * gran['humid']

        state = (w_grid, t_grid, h_grid)

        if state in policy:
            agent_action = policy[state]
            status = "Hit"
            total_known_states += 1
            if agent_action == real_action:
                correct_predictions += 1
        else:
            agent_action = np.nan
            status = "Unknown"

        results.append({
            'Day': row['day_num'],
            'Real_Action': real_action,
            'Agent_Action': agent_action,
            'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None
        })

    res_df = pd.DataFrame(results)

    # ==========================================
    # 4. חישוב סטטיסטיקה להצגה
    # ==========================================
    valid_rows = res_df.dropna(subset=['Agent_Action'])

    if len(valid_rows) == 0:
        print("CRITICAL: The Agent recognized NONE of the states.")
        return

    accuracy = correct_predictions / total_known_states
    mae = valid_rows['Diff'].mean()
    recognition_rate = len(valid_rows) / len(res_df)

    # יצירת הטקסט לתיבה בגרף
    stats_text = (
        f"Plant ID: {best_plant}\n"
        f"Total Days: {len(res_df)}\n"
        f"Recognized States: {recognition_rate:.1%}\n"
        f"Exact Accuracy: {accuracy:.1%}\n"
        f"Mean Error (MAE): {mae:.2f}"
    )

    print(f"\n=== RESULTS ===\n{stats_text}")

    # ==========================================
    # 5. ויזואליזציה מעודכנת
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})

    # גרף עליון
    ax1.plot(res_df['Day'], res_df['Real_Action'], label='Real Plant (Observed)',
             color='blue', marker='o', alpha=0.6, linewidth=2)
    ax1.plot(res_df['Day'], res_df['Agent_Action'], label='Agent Policy (Predicted)',
             color='red', marker='x', linestyle='--', linewidth=2)

    ax1.set_title(f'Generalization Test: Real Plant vs. Agent Strategy', fontsize=16)
    ax1.set_ylabel(f'Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # === הוספת תיבת הטקסט כאן ===
    # transform=ax1.transAxes אומר שהמיקום (0.02, 0.05) הוא יחסי לגודל הגרף (0 עד 1)
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)

    ax1.text(0.25, 0.95, stats_text, transform=ax1.transAxes, fontsize=11,
             verticalalignment='top', bbox=props)

    # גרף תחתון (שגיאות)
    ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)
    ax2.set_title('Prediction Error per Day (0 = Perfect Match)', fontsize=14)
    ax2.set_xlabel('Day in Experiment')
    ax2.set_ylabel('Absolute Difference')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

###########################
def analyze_experiment_prediction_final(model_file):
    # NOTE: LEGACY / DEAD. Input parquet (tomato_mdp_final_filtered) is missing.
    # Not updated for the GMM cluster state or the pnw weight switch.
    # ==========================================
    # 1. הגדרות וטעינה
    # ==========================================
    # שימוש בקובץ הדאטה החדש והמסונן
    data_file = os.path.join("data", "tomato_mdp_final_filtered.parquet")

    if not os.path.exists(model_file):
        print(f"Error: Model file '{model_file}' not found.")
        return
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return

    # טעינת המודל
    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    policy = agent_data['optimal_policy']
    NUM_ACTIONS = agent_data['num_actions']
    target_soil = agent_data.get('soil_type', 'sand')  # ברירת מחדל

    # בדיקה האם זה מודל מבוסס קלאסטרים (GMM/K-Means) או רשת ישנה (Granularities)
    is_cluster_model = 'clustering_method' in agent_data
    print(f"Agent Config -> Soil: {target_soil}, Actions: {NUM_ACTIONS}, Is Cluster Model: {is_cluster_model}")

    # טעינת הדאטה
    print("Loading Data...")
    df = pd.read_parquet(data_file)
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    GLOBAL_MIN_DT = df['dt'].min()
    GLOBAL_MAX_DT = df['dt'].max()

    # ==========================================
    # 2. בחירת צמח (ניסוי) לבדיקה
    # ==========================================
    plant_counts = df['unique_id'].value_counts()

    # מסננים רק צמחים שיש להם לפחות 10 ימים
    valid_plants = plant_counts[plant_counts >= 10].index.tolist()

    if not valid_plants:
        print("No plants with enough data (>10 days) found.")
        return

    chosen_plant_id = df['unique_id'].value_counts().idxmax()
    print(f"\nAnalyzing Prediction for Plant ID: {chosen_plant_id}")

    plant_df = df[df['unique_id'] == chosen_plant_id].sort_values('day_num')

    # ==========================================
    # 3. הריצה: יום אחרי יום
    # ==========================================
    results = []
    correct_predictions = 0
    total_known_states = 0

    # שליפת כל המצבים המוכרים כדי למצוא את הקרוב ביותר (עבור מודל קלאסטרים)
    known_states = list(policy.keys())

    for _, row in plant_df.iterrows():
        # א. נתונים גולמיים
        w_real = row['start_weight']
        t_real = row['avg_temp']
        h_real = row['avg_humidity']
        dt_real = row['dt']
        p_real = row.get('avg_par', 0)

        # ב. המרה לפעולה אמיתית
        real_action = get_real_action_from_dt(dt_real, GLOBAL_MIN_DT, GLOBAL_MAX_DT, NUM_ACTIONS)

        # ג. יצירת ה-State
        if is_cluster_model:
            # במודל החדש ה-State הוא רק 3 ערכים: (טמפרטורה, לחות, אור)
            current_env = np.array([t_real, h_real, p_real])

            # מציאת קלאסטר האקלים הקרוב ביותר מתוך אלו שהסוכן למד
            # משתמשים במרחק אוקלידי למציאת המרכז הקרוב
            closest_state = min(known_states, key=lambda s: np.sum((np.array(s) - current_env) ** 2))
            state = closest_state
        else:
            # תמיכה לאחור במודל הרשת הישן
            gran = agent_data['granularities']
            w_grid = round(w_real / gran['weight']) * gran['weight']
            t_grid = round(t_real / gran['temp']) * gran['temp']
            h_grid = round(h_real / gran['humid']) * gran['humid']

            if 'par' in gran:
                p_grid = round(p_real / gran['par']) * gran['par']
                state = (w_grid, t_grid, h_grid, p_grid)
            else:
                state = (w_grid, t_grid, h_grid)

        # ד. בדיקה מול המדיניות
        if state in policy:
            agent_action = policy[state]
            total_known_states += 1
            if agent_action == real_action:
                correct_predictions += 1
        else:
            agent_action = np.nan

        results.append({
            'Day': row['day_num'],
            'Real_Action': real_action,
            'Agent_Action': agent_action,
            'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None
        })

    res_df = pd.DataFrame(results)

    # ==========================================
    # 4. ויזואליזציה וסטטיסטיקה
    # ==========================================
    valid_rows = res_df.dropna(subset=['Agent_Action'])

    if len(valid_rows) == 0:
        print("CRITICAL: The Agent recognized NONE of the states. Check Granularity match!")
        return

    # --- חישובים סטטיסטיים ---
    accuracy = correct_predictions / total_known_states
    mae = valid_rows['Diff'].mean()
    mse = (valid_rows['Diff'] ** 2).mean()
    recognition_rate = len(valid_rows) / len(res_df)

    # עדכון הטקסט בתיבה
    stats_text = (
        f"Plant ID: {chosen_plant_id}\n"
        f"Total Days: {len(res_df)}\n"
        f"Recognized States: {recognition_rate:.1%}\n"
        f"Exact Accuracy: {accuracy:.1%}\n"
        f"MAE (Avg Error): {mae:.2f}\n"
        f"MSE (Loss): {mse:.2f}"
    )

    print(f"\n=== RESULTS ===\n{stats_text}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})

    # גרף עליון
    ax1.plot(res_df['Day'], res_df['Real_Action'], label='Real Plant (Observed)',
             color='blue', marker='o', alpha=0.6, linewidth=2)
    ax1.plot(res_df['Day'], res_df['Agent_Action'], label='Agent Policy (Predicted)',
             color='red', marker='x', linestyle='--', linewidth=2)

    ax1.set_title(f'Generalization Test: Real Plant vs. Agent Strategy', fontsize=16)
    ax1.set_ylabel(f'Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)

    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11,
             verticalalignment='top', bbox=props)

    # גרף תחתון (שגיאות)
    ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)
    ax2.set_title('Prediction Error per Day', fontsize=14)
    ax2.set_xlabel('Day in Experiment')
    ax2.set_ylabel('Diff (Abs Error)')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()

###########################
def analyze_experiment_prediction_final_evaporation_percentage(model_file):
    # NOTE: LEGACY / DEAD. Input parquet (tomato_mdp_final_with_pnw) is missing.
    # Uses the GMM cluster state format but still matches on start_weight (s[3])
    # and is NOT config-aware. If the data is restored, port the matching to
    # resolve_cluster_state + load_and_preprocess_data's weight_cfg before use.
    data_file = os.path.join("data", "tomato_mdp_final_with_pnw.parquet")

    if not os.path.exists(model_file):
        print(f"Error: Model file '{model_file}' not found.")
        return
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return

    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    policy = agent_data['optimal_policy']
    NUM_ACTIONS = agent_data['num_actions']
    target_soil = agent_data.get('soil_type', 'sand')
    action_method = agent_data.get('action_method', 'DT_NORMALIZED')

    # המילון עכשיו נקי לחלוטין (Tuple -> Float)
    expected_rewards = agent_data.get('expected_rewards', {})

    is_cluster_model = 'clustering_method' in agent_data
    print(f"Agent Config -> Soil: {target_soil}, Actions: {NUM_ACTIONS}, Method: {action_method}")

    print("Loading Data...")
    df = pd.read_parquet(data_file)
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    if action_method == 'DT_NORMALIZED' or action_method == 'DT_GRANULARITY':
        min_dt = df['dt'].min()
        max_dt = df['dt'].max()
        df['stomatal_opening'] = (df['dt'] - min_dt) / (max_dt - min_dt)
        df['real_action_discrete'] = pd.cut(df['stomatal_opening'], bins=NUM_ACTIONS, labels=False)

    elif action_method == 'EVAPORATION_PERCENTAGE':
        df['evap_pct'] = (df['dt'] / df['pnw']) * 100
        df['evap_pct'] = df['evap_pct'].replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['evap_pct'])
        df['real_action_discrete'] = pd.cut(df['evap_pct'], bins=NUM_ACTIONS, labels=False)
    else:
        print("Error: Unknown action method.")
        return

    df = df.dropna(subset=['real_action_discrete'])

    plant_counts = df['unique_id'].value_counts()
    valid_plants = plant_counts[plant_counts >= 10].index.tolist()

    if not valid_plants:
        print("No plants with enough data (>10 days) found.")
        return

    chosen_plant_id = df['unique_id'].value_counts().idxmax()
    print(f"\nAnalyzing Prediction for Plant ID: {chosen_plant_id}")

    plant_df = df[df['unique_id'] == chosen_plant_id].sort_values('day_num').copy()
    plant_df['Real_Reward_Daily'] = plant_df['start_weight'].shift(-1) - plant_df['start_weight']
    plant_df['Real_Reward_Daily'] = plant_df['Real_Reward_Daily'].fillna(0)

    results = []
    correct_predictions = 0
    total_known_states = 0
    known_states = list(policy.keys())

    for _, row in plant_df.iterrows():
        w_real = row['start_weight']
        t_real = row['avg_temp']
        h_real = row['avg_humidity']
        p_real = row.get('avg_par', 0)

        real_reward_daily = row['Real_Reward_Daily']
        real_action = int(row['real_action_discrete'])

        if is_cluster_model:
            current_climate = np.array([t_real, h_real, p_real])
            unique_climates = list(set([(s[0], s[1], s[2]) for s in known_states]))
            closest_climate = min(unique_climates, key=lambda c: np.sum((np.array(c) - current_climate) ** 2))
            states_with_this_climate = [s for s in known_states if (s[0], s[1], s[2]) == closest_climate]
            closest_state = min(states_with_this_climate, key=lambda s: abs(s[3] - w_real))
            state = closest_state
        else:
            state = None

        if state in policy:
            agent_action = policy[state]
            total_known_states += 1
            if agent_action == real_action:
                correct_predictions += 1

            # --- שליפה טהורה וישירה מהמילון! ---
            search_key = (tuple(state), int(agent_action))
            agent_reward_daily = expected_rewards.get(search_key, 0)
        else:
            agent_action = np.nan
            agent_reward_daily = 0

        results.append({
            'Day': row['day_num'],
            'Real_Action': real_action,
            'Agent_Action': agent_action,
            'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None,
            'Real_Reward': real_reward_daily,
            'Agent_Reward': agent_reward_daily
        })

    res_df = pd.DataFrame(results)
    res_df['Real_Accumulated'] = res_df['Real_Reward'].cumsum()
    res_df['Agent_Accumulated'] = res_df['Agent_Reward'].cumsum()

    valid_rows = res_df.dropna(subset=['Agent_Action'])

    if len(valid_rows) == 0:
        print("CRITICAL: The Agent recognized NONE of the states.")
        return

    accuracy = correct_predictions / total_known_states
    mae = valid_rows['Diff'].mean()
    mse = (valid_rows['Diff'] ** 2).mean()
    recognition_rate = len(valid_rows) / len(res_df)

    stats_text = (
        f"Plant ID: {chosen_plant_id}\n"
        f"Method: {action_method}\n"
        f"Total Days: {len(res_df)}\n"
        f"Recognized States: {recognition_rate:.1%}\n"
        f"Exact Accuracy: {accuracy:.1%}\n"
        f"MAE (Avg Error): {mae:.2f}\n"
        f"Total Plant Gain: {res_df['Real_Accumulated'].iloc[-1]:.1f}g\n"
        f"Total Agent Expected Gain: {res_df['Agent_Accumulated'].iloc[-1]:.1f}g"
    )

    print(f"\n=== RESULTS ===\n{stats_text}")

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    ax1.plot(res_df['Day'], res_df['Real_Action'], label='Real Plant (Observed)', color='blue', marker='o', alpha=0.6, linewidth=2)
    ax1.plot(res_df['Day'], res_df['Agent_Action'], label='Agent Policy (Predicted)', color='red', marker='x', linestyle='--', linewidth=2)
    ax1.set_title('Generalization Test: Real Plant vs. Agent Strategy', fontsize=16)
    ax1.set_ylabel(f'Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11, verticalalignment='top', bbox=props)

    ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)
    ax2.set_title('Prediction Error per Day', fontsize=14)
    ax2.set_ylabel('Diff (Abs Error)')
    ax2.grid(axis='y', alpha=0.3)
    fig1.tight_layout()

    fig2, ax3 = plt.subplots(figsize=(14, 6))
    ax3.plot(res_df['Day'], res_df['Real_Accumulated'], label='Real Plant Growth (Actual)', color='dodgerblue', marker='o', linewidth=3)
    ax3.plot(res_df['Day'], res_df['Agent_Accumulated'], label='Agent Policy Growth (Expected)', color='forestgreen', marker='^', linestyle='-', linewidth=3)
    ax3.set_title(f'Accumulated Reward (Weight Gain) over {len(res_df)} Days', fontsize=16)
    ax3.set_xlabel('Day in Experiment', fontsize=12)
    ax3.set_ylabel('Accumulated Weight Gain (grams)', fontsize=12)
    ax3.legend(loc='upper left', fontsize=12)
    ax3.grid(True, alpha=0.4)
    fig2.tight_layout()

    plt.show()


def analyze_experiment_prediction_final_evaporation_percentage_new(model_file):
    # NOTE: LEGACY / DEAD. Input parquet (tomato_mdp_final_with_pnw) is missing.
    # Uses the GMM cluster state format but still matches on start_weight (s[3])
    # and is NOT config-aware. If the data is restored, port the matching to
    # resolve_cluster_state + load_and_preprocess_data's weight_cfg before use.
    # ==========================================
    # 1. הגדרות וטעינה
    # ==========================================
    data_file = os.path.join("data", "tomato_mdp_final_with_pnw.parquet")
    raw_data_file = os.path.join("data", "tomato_raw_data_v2.parquet")

    if not os.path.exists(model_file):
        print(f"Error: Model file '{model_file}' not found.")
        return
    if not os.path.exists(data_file):
        print(f"Error: Data file '{data_file}' not found.")
        return
    if not os.path.exists(raw_data_file):
        print(f"Error: Raw Data file '{raw_data_file}' not found.")
        return

    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    policy = agent_data['optimal_policy']
    NUM_ACTIONS = agent_data['num_actions']
    target_soil = agent_data.get('soil_type', 'sand')
    action_method = agent_data.get('action_method', 'DT_NORMALIZED')
    expected_rewards = agent_data.get('expected_rewards', {})
    is_cluster_model = 'clustering_method' in agent_data

    print(f"Agent Config -> Soil: {target_soil}, Actions: {NUM_ACTIONS}, Method: {action_method}")

    print("Loading Data...")
    df = pd.read_parquet(data_file)
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    # ============================================================
    # --- הוספת עמודת exp_ID מתוך הקובץ המקורי (מיזוג חכם ובטוח) ---
    # ============================================================
    print("Ensuring exp_ID is in the data...")

    # נבדוק אם כבר קיים exp_ID או exp_id בקובץ הנוכחי
    if 'exp_ID' not in df.columns and 'exp_id' not in df.columns:
        print("Merging experiment data from processed data...")
        df_raw = pd.read_parquet(raw_data_file)

        # מחפש את השם המדויק בקובץ ה-RAW (מתגבר על בעיות אותיות גדולות/קטנות)
        raw_col_name = None
        if 'exp_ID' in df_raw.columns:
            raw_col_name = 'exp_ID'
        elif 'exp_id' in df_raw.columns:
            raw_col_name = 'exp_id'

        if raw_col_name is None:
            print("CRITICAL ERROR: Neither 'exp_ID' nor 'exp_id' found in the raw data file.")
            return

        df_raw = df_raw[['unique_id', raw_col_name]].drop_duplicates()
        df = df.merge(df_raw, on='unique_id', how='inner')

        # תמיד ננרמל את השם ל-exp_ID
        if raw_col_name == 'exp_id':
            df = df.rename(columns={'exp_id': 'exp_ID'})

    elif 'exp_id' in df.columns:
        # אם זה קיים באותיות קטנות, נשנה לגדולות
        df = df.rename(columns={'exp_id': 'exp_ID'})

    # ============================================================
    # === יצירת הפעולות האמיתיות ===
    # ============================================================
    if action_method == 'DT_NORMALIZED' or action_method == 'DT_GRANULARITY':
        min_dt = df['dt'].min()
        max_dt = df['dt'].max()
        df['stomatal_opening'] = (df['dt'] - min_dt) / (max_dt - min_dt)
        df['real_action_discrete'] = pd.cut(df['stomatal_opening'], bins=NUM_ACTIONS, labels=False)

    elif action_method == 'EVAPORATION_PERCENTAGE':
        df['evap_pct'] = (df['dt'] / df['pnw']) * 100
        df['evap_pct'] = df['evap_pct'].replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['evap_pct'])
        df['real_action_discrete'] = pd.cut(df['evap_pct'], bins=NUM_ACTIONS, labels=False)
    else:
        print("Error: Unknown action method.")
        return

    df = df.dropna(subset=['real_action_discrete'])

    # ==========================================
    # 2. בחירת נציג אחד (צמח) מכל ניסוי (exp_ID)
    # ==========================================
    selected_plants = []

    for exp_id_val, group in df.groupby('exp_ID'):
        plant_counts = group['unique_id'].value_counts()
        valid_plants = plant_counts[plant_counts >= 10]

        if not valid_plants.empty:
            best_plant_for_exp = valid_plants.idxmax()
            selected_plants.append(best_plant_for_exp)

    if not selected_plants:
        print("No valid plants found across experiments.")
        return

    print(f"\nSelected {len(selected_plants)} representative plants (one from each valid experiment):")
    for p in selected_plants:
        print(f" - {p}")

    # ==========================================
    # 3. הריצה יום אחרי יום (על כל הצמחים שנבחרו)
    # ==========================================
    all_results = []
    correct_predictions = 0
    total_known_states = 0
    known_states = list(policy.keys())

    for pid in selected_plants:
        plant_df = df[df['unique_id'] == pid].sort_values('day_num').copy()
        plant_df['Real_Reward_Daily'] = plant_df['start_weight'].shift(-1) - plant_df['start_weight']
        plant_df['Real_Reward_Daily'] = plant_df['Real_Reward_Daily'].fillna(0)

        for _, row in plant_df.iterrows():
            w_real = row['start_weight']
            t_real = row['avg_temp']
            h_real = row['avg_humidity']
            p_real = row.get('avg_par', 0)

            real_reward_daily = row['Real_Reward_Daily']
            real_action = int(row['real_action_discrete'])

            if is_cluster_model:
                current_climate = np.array([t_real, h_real, p_real])
                unique_climates = list(set([(s[0], s[1], s[2]) for s in known_states]))
                closest_climate = min(unique_climates, key=lambda c: np.sum((np.array(c) - current_climate) ** 2))
                states_with_this_climate = [s for s in known_states if (s[0], s[1], s[2]) == closest_climate]
                closest_state = min(states_with_this_climate, key=lambda s: abs(s[3] - w_real))
                state = closest_state
            else:
                state = None

            if state in policy:
                agent_action = policy[state]
                total_known_states += 1
                if agent_action == real_action:
                    correct_predictions += 1

                search_key = (tuple(state), int(agent_action))
                agent_reward_daily = expected_rewards.get(search_key, 0)
            else:
                agent_action = np.nan
                agent_reward_daily = 0

            all_results.append({
                'Plant_ID': pid,
                'Day': row['day_num'],
                'Real_Action': real_action,
                'Agent_Action': agent_action,
                'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None,
                'Real_Reward': real_reward_daily,
                'Agent_Reward': agent_reward_daily
            })

    # ==========================================
    # סכימה וממוצע לפי ימים
    # ==========================================
    full_res_df = pd.DataFrame(all_results)

    avg_res_df = full_res_df.groupby('Day').agg({
        'Real_Action': 'mean',
        'Agent_Action': 'mean',
        'Diff': 'mean',
        'Real_Reward': 'mean',
        'Agent_Reward': 'mean'
    }).reset_index()

    avg_res_df['Real_Accumulated'] = avg_res_df['Real_Reward'].cumsum()
    avg_res_df['Agent_Accumulated'] = avg_res_df['Agent_Reward'].cumsum()

    valid_rows = avg_res_df.dropna(subset=['Agent_Action'])

    if len(valid_rows) == 0:
        print("CRITICAL: The Agent recognized NONE of the states.")
        return

    accuracy = correct_predictions / total_known_states if total_known_states > 0 else 0
    mae = valid_rows['Diff'].mean()
    mse = (valid_rows['Diff'] ** 2).mean()

    stats_text = (
        f"Averaged across {len(selected_plants)} Experiments\n"
        f"Method: {action_method}\n"
        f"Total Avg Days: {len(avg_res_df)}\n"
        f"Overall Accuracy: {accuracy:.1%}\n"
        f"MAE (Avg Error): {mae:.2f}\n"
        f"Total Plant Avg Gain: {avg_res_df['Real_Accumulated'].iloc[-1]:.1f}g\n"
        f"Total Agent Avg Gain: {avg_res_df['Agent_Accumulated'].iloc[-1]:.1f}g"
    )

    print(f"\n=== AVERAGE RESULTS ===\n{stats_text}")

    # ==========================================
    # 4. ויזואליזציה של הממוצעים הנפרדת
    # ==========================================
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(avg_res_df['Day'], avg_res_df['Real_Action'], label='Average Real Plant', color='blue', marker='o',
             alpha=0.6, linewidth=2)
    ax1.plot(avg_res_df['Day'], avg_res_df['Agent_Action'], label='Average Agent Policy', color='red', marker='x',
             linestyle='--', linewidth=2)
    ax1.set_title(f'Generalization Test: Averaged Over {len(selected_plants)} Plants/Experiments', fontsize=16)
    ax1.set_ylabel(f'Avg Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11, verticalalignment='top', bbox=props)

    ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)
    ax2.set_title('Average Prediction Error per Day', fontsize=14)
    ax2.set_ylabel('Avg Diff (Error)')
    ax2.grid(axis='y', alpha=0.3)
    fig1.tight_layout()

    fig2, ax3 = plt.subplots(figsize=(14, 6))
    ax3.plot(avg_res_df['Day'], avg_res_df['Real_Accumulated'], label='Avg Real Plant Growth', color='dodgerblue',
             marker='o', linewidth=3)
    ax3.plot(avg_res_df['Day'], avg_res_df['Agent_Accumulated'], label='Avg Agent Policy Growth', color='forestgreen',
             marker='^', linestyle='-', linewidth=3)
    ax3.set_title(f'Average Accumulated Reward over {len(avg_res_df)} Days', fontsize=16)
    ax3.set_xlabel('Day in Experiment', fontsize=12)
    ax3.set_ylabel('Average Accumulated Gain (grams)', fontsize=12)
    ax3.legend(loc='upper left', fontsize=12)
    ax3.grid(True, alpha=0.4)
    fig2.tight_layout()

    plt.show()


# =====================================================================
# 1. פונקציית טעינה ועיבוד נתונים
# =====================================================================
def load_and_preprocess_data(model_file):
    data_file = os.path.join("data", "mdp_with_pnw.parquet")
    raw_data_file = os.path.join("data", "tomato_clean_shani.parquet")

    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file '{model_file}' not found.")
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file '{data_file}' not found.")
    if not os.path.exists(raw_data_file):
        raise FileNotFoundError(f"Raw Data file '{raw_data_file}' not found.")

    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    policy = agent_data['optimal_policy']
    NUM_ACTIONS = agent_data['num_actions']
    target_soil = agent_data.get('soil_type', 'sand')
    action_method = agent_data.get('action_method', 'DT_NORMALIZED')
    expected_rewards = agent_data.get('expected_rewards', {})
    is_cluster_model = 'clustering_method' in agent_data

    # Which data column the state weight dim and the reward were built from, and
    # where the weight lives in the state tuple. Older models predate these keys,
    # so default to the original behaviour (start_weight at the last position).
    q_table = agent_data.get('q_table', {})
    state_weight_col = agent_data.get('state_weight_col', 'start_weight')
    reward_weight_col = agent_data.get('reward_weight_col', 'start_weight')
    _state_cols = agent_data.get('state_cols')
    weight_idx = agent_data.get('weight_idx', (len(_state_cols) - 1) if _state_cols else 3)

    weight_cfg = {
        'state_weight_col': state_weight_col,
        'reward_weight_col': reward_weight_col,
        'weight_idx': weight_idx,
    }

    print(f"Agent Config -> Soil: {target_soil}, Actions: {NUM_ACTIONS}, Method: {action_method}")
    print(f"Weight Config -> state dim: '{state_weight_col}' (idx {weight_idx}), "
          f"reward: '{reward_weight_col}'")

    print("Loading Data...")
    df = pd.read_parquet(data_file)
    df = df[df['soil_type'].astype(str).str.strip() == target_soil]

    print("Ensuring exp_ID is in the data...")
    if 'exp_ID' not in df.columns and 'exp_id' not in df.columns:
        df_raw = pd.read_parquet(raw_data_file)
        raw_col_name = 'exp_ID' if 'exp_ID' in df_raw.columns else 'exp_id'
        df_raw = df_raw[['unique_id', raw_col_name]].drop_duplicates()
        df = df.merge(df_raw, on='unique_id', how='inner')
        df = df.rename(columns={raw_col_name: 'exp_ID'})
    elif 'exp_id' in df.columns:
        df = df.rename(columns={'exp_id': 'exp_ID'})

    # יצירת פעולות (עם תיקון חריגים)
    if action_method == 'DT_NORMALIZED' or action_method == 'DT_GRANULARITY':
        min_dt = df['dt'].min()
        max_dt = df['dt'].max()
        df['stomatal_opening'] = (df['dt'] - min_dt) / (max_dt - min_dt)
        df['real_action_discrete'] = pd.cut(df['stomatal_opening'], bins=NUM_ACTIONS, labels=False)

    elif action_method == 'EVAPORATION_PERCENTAGE':
        df['evap_pct'] = (df['dt'] / df['pnw']) * 100
        df['evap_pct'] = df['evap_pct'].replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=['evap_pct'])
        upper_limit = df['evap_pct'].quantile(0.99)
        df['evap_pct'] = df['evap_pct'].clip(lower=0, upper=upper_limit)
        df['real_action_discrete'] = pd.cut(df['evap_pct'], bins=NUM_ACTIONS, labels=False)
    else:
        raise ValueError("Unknown action method.")

    df = df.dropna(subset=['real_action_discrete'])

    # Drop rows missing the weight columns we match on / reward from (pnw has a
    # handful of nulls), so state-matching and reward never see NaN.
    _weight_cols = list({state_weight_col, reward_weight_col})
    df = df.dropna(subset=_weight_cols)

    return (df, policy, expected_rewards, is_cluster_model, NUM_ACTIONS,
            target_soil, action_method, q_table, weight_cfg)

# =====================================================================
# 2. פונקציית יצירת צמח ממוצע והשוואה לאייג'נט (לכל ניסוי)
# =====================================================================
def evaluate_virtual_plant(exp_df, policy, expected_rewards, is_cluster_model, known_states,
                           q_table=None, weight_cfg=None, use_climate_neighbours=True):
    weight_cfg = weight_cfg or {'state_weight_col': 'start_weight',
                                'reward_weight_col': 'start_weight', 'weight_idx': 3}
    state_weight_col = weight_cfg['state_weight_col']
    reward_weight_col = weight_cfg['reward_weight_col']
    weight_idx = weight_cfg['weight_idx']
    q_table = q_table or {}

    # חישוב אקלים ממוצע לניסוי להדפסה
    exp_avg_temp = exp_df['avg_temp'].mean()
    exp_avg_hum = exp_df['avg_humidity'].mean()

    # Reward is the overnight diff of the *reward* weight column (e.g. start_weight),
    # which may differ from the column the state was built on (e.g. pnw).
    exp_df = exp_df.sort_values(['unique_id', 'day_num'])
    exp_df['Real_Reward_Daily'] = exp_df.groupby('unique_id')[reward_weight_col].shift(-1) - exp_df[reward_weight_col]
    exp_df['Real_Reward_Daily'] = exp_df['Real_Reward_Daily'].fillna(0)

    if 'avg_par' not in exp_df.columns:
        exp_df['avg_par'] = 0

    # "צמח ממוצע" ליום. Aggregate the state-weight column so we match the agent
    # state on the same quantity the state was built from.
    agg_spec = {'avg_temp': 'mean', 'avg_humidity': 'mean', 'avg_par': 'mean',
                'real_action_discrete': 'mean', 'Real_Reward_Daily': 'mean',
                state_weight_col: 'mean'}
    daily_avg_df = exp_df.groupby('day_num').agg(agg_spec).reset_index()

    # Build matching/observed indices once for the whole experiment.
    climate_index = build_climate_index(known_states) if is_cluster_model else None
    obs_index = build_observed_index(expected_rewards)
    nbr_index = build_neighbour_index(expected_rewards, weight_idx) if use_climate_neighbours else None

    all_results = []
    correct_predictions = 0
    total_known_states = 0

    for _, row in daily_avg_df.iterrows():
        day = int(row['day_num'])
        real_reward_daily = row['Real_Reward_Daily']
        real_action = row['real_action_discrete']

        if is_cluster_model:
            state = resolve_cluster_state(row, climate_index, state_weight_col, weight_idx)
        else:
            state = None

        sb_action, sb_reward, sb_source = (np.nan, np.nan, None)
        if state in policy:
            agent_action = policy[state]
            total_known_states += 1
            if agent_action == round(real_action):
                correct_predictions += 1
            agent_reward_daily = expected_rewards.get((tuple(state), int(agent_action)), 0)

            a2, r2 = second_best_action(q_table, expected_rewards, state, obs_index)
            if a2 is not None:
                sb_action, sb_reward, sb_source = a2, r2, 'real'
            elif use_climate_neighbours:
                a2, r2 = climate_neighbour_second_best(
                    state, agent_action, q_table, expected_rewards, nbr_index, weight_idx, obs_index)
                if a2 is not None:
                    sb_action, sb_reward, sb_source = a2, r2, 'imputed'
        else:
            agent_action = np.nan
            agent_reward_daily = 0

        all_results.append({
            'Day': day,
            'Real_Action': real_action,
            'Agent_Action': agent_action,
            'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None,
            'Real_Reward': real_reward_daily,
            'Agent_Reward': agent_reward_daily,
            'SecondBest_Action': sb_action,
            'SecondBest_Reward': sb_reward,
            'SecondBest_Source': sb_source,
        })

    avg_res_df = pd.DataFrame(all_results)
    if avg_res_df.empty:
        return None, None, 0, exp_avg_temp, exp_avg_hum

    avg_res_df['Real_Accumulated'] = avg_res_df['Real_Reward'].cumsum()
    avg_res_df['Agent_Accumulated'] = avg_res_df['Agent_Reward'].cumsum()

    # Single-deviation-per-day: accumulated reward if the ONLY deviation from the
    # optimal policy is taking the 2nd-best action on day d (optimal before/after).
    #   = (optimal accumulated through d-1) + (2nd-best reward on d)
    # NaN on days with no observed 2nd action -> rendered as a gap.
    prev_optimal = avg_res_df['Agent_Accumulated'].shift(1).fillna(0.0)
    avg_res_df['SecondBest_Accumulated'] = prev_optimal + avg_res_df['SecondBest_Reward']

    valid_rows = avg_res_df.dropna(subset=['Agent_Action'])
    accuracy = correct_predictions / total_known_states if total_known_states > 0 else 0

    return avg_res_df, valid_rows, accuracy, exp_avg_temp, exp_avg_hum

# =====================================================================
# 3. פונקציית ויזואליזציה (ציור הגרפים)
# =====================================================================
def plot_experiment_results(exp_id_val, avg_res_df, valid_rows, NUM_ACTIONS, median_day_value, num_plants, accuracy):
    mae = valid_rows['Diff'].mean() if not valid_rows.empty else 0

    stats_text = (
        f"Experiment: {exp_id_val}\n"
        f"Modeled as 1 Virtual Plant (from {num_plants} actual plants)\n"
        f"Total Days: {len(avg_res_df)}\n"
        f"Overall Accuracy: {accuracy:.1%}\n"
        f"MAE (Avg Error): {mae:.2f}\n"
        f"Total Plant Gain: {avg_res_df['Real_Accumulated'].iloc[-1]:.1f}g\n"
        f"Total Agent Gain: {avg_res_df['Agent_Accumulated'].iloc[-1]:.1f}g"
    )

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(avg_res_df['Day'], avg_res_df['Real_Action'], label='Average Real Plant', color='blue', marker='o',
             alpha=0.6, linewidth=2)
    ax1.plot(avg_res_df['Day'], avg_res_df['Agent_Action'], label='Agent Policy (on Average State)', color='red',
             marker='x', linestyle='--', linewidth=2)

    # 2nd-best action overlay: filled black = real full-state alternative,
    # hollow black = climate-neighbour imputed; solid/dotted connecting segments.
    if 'SecondBest_Action' in avg_res_df.columns:
        _draw_second_best(ax1, avg_res_df['Day'], avg_res_df['SecondBest_Action'],
                          avg_res_df.get('SecondBest_Source', [None] * len(avg_res_df)),
                          '2nd-best action')

    # קו חציון (הוספתי עיצוב g : כדי שמספרים כמו 14.5 יודפסו יפה)
    ax1.axvline(x=median_day_value, color='black', linestyle='--', linewidth=2, alpha=0.7,
                label=f'Exp Median ({median_day_value:g} Days)')
    ax1.text(median_day_value + 0.5, NUM_ACTIONS * 0.9, f'Median: {median_day_value:g}', color='black', fontsize=10,
             fontweight='bold', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    ax1.set_title(f'Experiment {exp_id_val}: Agent vs Virtual Average Plant (from {num_plants} plants)', fontsize=16)
    ax1.set_ylabel(f'Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11, verticalalignment='top', bbox=props)

    if not valid_rows.empty:
        ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)
    ax2.axvline(x=median_day_value, color='black', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_title(f'Experiment {exp_id_val}: Prediction Error per Day', fontsize=14)
    ax2.set_ylabel('Abs Diff (Error)')
    ax2.grid(axis='y', alpha=0.3)
    fig1.tight_layout()

    fig2, ax3 = plt.subplots(figsize=(14, 6))
    ax3.plot(avg_res_df['Day'], avg_res_df['Real_Accumulated'], label='Virtual Average Plant Growth',
             color='dodgerblue', marker='o', linewidth=3)
    ax3.plot(avg_res_df['Day'], avg_res_df['Agent_Accumulated'], label='Agent Policy Expected Growth',
             color='forestgreen', marker='^', linestyle='-', linewidth=3)

    # 2nd-best, single-deviation-per-day: at day d, optimal-accumulated through
    # d-1 plus the 2nd-best reward on d. Filled/hollow + solid/dotted as above.
    if 'SecondBest_Accumulated' in avg_res_df.columns and avg_res_df['SecondBest_Accumulated'].notna().any():
        _draw_second_best(ax3, avg_res_df['Day'], avg_res_df['SecondBest_Accumulated'],
                          avg_res_df.get('SecondBest_Source', [None] * len(avg_res_df)),
                          '2nd-best (single-day deviation)')

    ax3.axvline(x=median_day_value, color='black', linestyle='--', linewidth=2, alpha=0.7,
                label=f'Exp Median ({median_day_value:g} Days)')
    ax3.text(median_day_value + 0.5, ax3.get_ylim()[1] * 0.9, f'Median: {median_day_value:g}', color='black',
             fontsize=10, fontweight='bold', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    ax3.set_title(f'Experiment {exp_id_val}: Accumulated Reward over {len(avg_res_df)} Days', fontsize=16)
    ax3.set_xlabel('Day in Experiment', fontsize=12)
    ax3.set_ylabel('Accumulated Gain (grams)', fontsize=12)
    ax3.legend(loc='upper left', fontsize=12)
    ax3.grid(True, alpha=0.4)
    fig2.tight_layout()

    plt.show()


# =====================================================================
# 4. הפונקציה הראשית ("המנצח")
# =====================================================================
def analyze_experiment_prediction_per_experiment(model_file, use_climate_neighbours=True):
    # טעינה והכנה
    (df, policy, expected_rewards, is_cluster_model, NUM_ACTIONS, target_soil,
     action_method, q_table, weight_cfg) = load_and_preprocess_data(model_file)

    known_states = list(policy.keys())

    # --- הגדרת סובלנות (Tolerance) לדיוק ---
    TOLERANCE = 2

    # --- משתנים לאיסוף נתונים גלובליים ---
    global_all_errors = []

    # ריצה על כל הניסויים
    for exp_id_val, exp_group in df.groupby('exp_ID'):
        num_plants = exp_group['unique_id'].nunique()

        if num_plants == 0:
            continue

        # חישוב החציון הספציפי לניסוי הנוכחי
        plant_durations = exp_group.groupby('unique_id')['day_num'].nunique()
        experiment_median_days = plant_durations.median()

        print(f"\n{'=' * 50}")
        print(
            f"Processing Experiment: {exp_id_val} | Valid Plants: {num_plants} | Median Days: {experiment_median_days:g}")

        # הרצת הניסוי והשוואה
        # שים לב: אנחנו כבר לא משתמשים במשתנה accuracy הישן שחוזר, כי נחשב אותו חכם יותר כאן
        avg_res_df, valid_rows, _, exp_avg_temp, exp_avg_hum = evaluate_virtual_plant(
            exp_group, policy, expected_rewards, is_cluster_model, known_states,
            q_table=q_table, weight_cfg=weight_cfg, use_climate_neighbours=use_climate_neighbours
        )

        if avg_res_df is None or valid_rows.empty:
            print(f"CRITICAL: Agent recognized NONE of the states in Experiment {exp_id_val}.")
            print(f"{'=' * 50}")
            continue

        # --- חישוב נתוני השגיאה והדיוק מתוך ה-Diff הקיים ---
        current_exp_mae = valid_rows['Diff'].mean()
        exp_total_preds = len(valid_rows)

        # דיוק נוקשה (בדיוק אותה פעולה, קטן מ-0.5 בגלל עיגולי ממוצעים)
        exp_strict_acc = (valid_rows['Diff'] < 0.5).mean() if exp_total_preds > 0 else 0

        # דיוק גמיש (סטייה של עד X מדרגות פעולה)
        exp_relaxed_acc = (valid_rows['Diff'] <= TOLERANCE).mean() if exp_total_preds > 0 else 0

        # איסוף השגיאות לחישוב הגלובלי בסוף
        global_all_errors.extend(valid_rows['Diff'].tolist())

        # הדפסת האקלים, הדיוקים והשגיאה לניסוי הנוכחי
        print(f"Climate Averages -> Temp: {exp_avg_temp:.1f}°C | Humidity: {exp_avg_hum:.1f}%")
        print(f"--> Strict Accuracy (Exact): {exp_strict_acc:.1%}")
        print(f"--> Relaxed Accuracy (+/- {TOLERANCE} levels): {exp_relaxed_acc:.1%}")
        print(f"--> Model Average Error (MAE): {current_exp_mae:.2f} action levels")
        print(f"{'=' * 50}")

        # ציור הגרפים (מעבירים את הדיוק הגמיש כדי שהוא זה שיוצג בתיבת הטקסט בגרף)
        plot_experiment_results(exp_id_val, avg_res_df, valid_rows, NUM_ACTIONS, experiment_median_days, num_plants,
                                exp_relaxed_acc)

    # =====================================================================
    # --- סיכום גלובלי בסיום כל הניסויים ---
    # =====================================================================
    print(f"\n{'#' * 50}")
    print("=== GLOBAL AGENT PERFORMANCE SUMMARY ===")
    if global_all_errors:
        global_mae = sum(global_all_errors) / len(global_all_errors)

        # חישוב אחוזים גלובליים
        global_strict_acc = sum(1 for e in global_all_errors if e < 0.5) / len(global_all_errors)
        global_relaxed_acc = sum(1 for e in global_all_errors if e <= TOLERANCE) / len(global_all_errors)

        print(f"Overall Strict Accuracy (Exact): {global_strict_acc:.1%}")
        print(f"Overall Relaxed Accuracy (+/- {TOLERANCE} levels): {global_relaxed_acc:.1%}")
        print(f"Overall Average Error (MAE) across ALL experiments: {global_mae:.2f} action levels")
        print(f"Total valid daily predictions evaluated: {len(global_all_errors)}")
    else:
        print("No valid predictions were made across any experiment.")
    print(f"{'#' * 50}\n")


###########random plant############
# =====================================================================
# 2b. פונקציית השוואה לצמח יחיד אמיתי
# =====================================================================
def evaluate_single_plant(plant_df, policy, expected_rewards, is_cluster_model, known_states,
                          q_table=None, weight_cfg=None, use_climate_neighbours=True):
    weight_cfg = weight_cfg or {'state_weight_col': 'start_weight',
                                'reward_weight_col': 'start_weight', 'weight_idx': 3}
    state_weight_col = weight_cfg['state_weight_col']
    reward_weight_col = weight_cfg['reward_weight_col']
    weight_idx = weight_cfg['weight_idx']
    q_table = q_table or {}

    # חישוב אקלים ממוצע של הצמח להדפסה
    exp_avg_temp = plant_df['avg_temp'].mean()
    exp_avg_hum = plant_df['avg_humidity'].mean()

    # Reward = overnight diff of the reward weight column (may differ from the
    # column the state was built on).
    plant_df = plant_df.sort_values('day_num').copy()
    plant_df['Real_Reward_Daily'] = plant_df[reward_weight_col].shift(-1) - plant_df[reward_weight_col]
    plant_df['Real_Reward_Daily'] = plant_df['Real_Reward_Daily'].fillna(0)

    if 'avg_par' not in plant_df.columns:
        plant_df['avg_par'] = 0

    climate_index = build_climate_index(known_states) if is_cluster_model else None
    obs_index = build_observed_index(expected_rewards)
    nbr_index = build_neighbour_index(expected_rewards, weight_idx) if use_climate_neighbours else None

    all_results = []
    correct_predictions = 0
    total_known_states = 0

    for _, row in plant_df.iterrows():
        day = int(row['day_num'])
        real_reward_daily = row['Real_Reward_Daily']
        real_action = int(row['real_action_discrete'])  # פעולה אמיתית ושלמה (לא ממוצעת)

        if is_cluster_model:
            state = resolve_cluster_state(row, climate_index, state_weight_col, weight_idx)
        else:
            state = None

        sb_action, sb_reward, sb_source = (np.nan, np.nan, None)
        if state in policy:
            agent_action = policy[state]
            total_known_states += 1

            if agent_action == real_action:
                correct_predictions += 1

            agent_reward_daily = expected_rewards.get((tuple(state), int(agent_action)), 0)

            a2, r2 = second_best_action(q_table, expected_rewards, state, obs_index)
            if a2 is not None:
                sb_action, sb_reward, sb_source = a2, r2, 'real'
            elif use_climate_neighbours:
                a2, r2 = climate_neighbour_second_best(
                    state, agent_action, q_table, expected_rewards, nbr_index, weight_idx, obs_index)
                if a2 is not None:
                    sb_action, sb_reward, sb_source = a2, r2, 'imputed'
        else:
            agent_action = np.nan
            agent_reward_daily = 0

        all_results.append({
            'Day': day,
            'Real_Action': real_action,
            'Agent_Action': agent_action,
            'Diff': abs(real_action - agent_action) if not pd.isna(agent_action) else None,
            'Real_Reward': real_reward_daily,
            'Agent_Reward': agent_reward_daily,
            'SecondBest_Action': sb_action,
            'SecondBest_Reward': sb_reward,
            'SecondBest_Source': sb_source,
        })

    res_df = pd.DataFrame(all_results)
    if res_df.empty:
        return None, None, 0, exp_avg_temp, exp_avg_hum

    res_df['Real_Accumulated'] = res_df['Real_Reward'].cumsum()
    res_df['Agent_Accumulated'] = res_df['Agent_Reward'].cumsum()

    # Single-deviation-per-day 2nd-best accumulated (see evaluate_virtual_plant).
    prev_optimal = res_df['Agent_Accumulated'].shift(1).fillna(0.0)
    res_df['SecondBest_Accumulated'] = prev_optimal + res_df['SecondBest_Reward']

    valid_rows = res_df.dropna(subset=['Agent_Action'])
    accuracy = correct_predictions / total_known_states if total_known_states > 0 else 0

    return res_df, valid_rows, accuracy, exp_avg_temp, exp_avg_hum

# =====================================================================
# 3b. פונקציית ויזואליזציה לצמח רנדומלי
# =====================================================================
def plot_random_plant_results(exp_id_val, plant_id, res_df, valid_rows, NUM_ACTIONS, accuracy):
    mae = valid_rows['Diff'].mean() if not valid_rows.empty else 0

    stats_text = (
        f"Experiment: {exp_id_val}\n"
        f"Random Plant ID: {plant_id}\n"
        f"Total Days: {len(res_df)}\n"
        f"Overall Accuracy: {accuracy:.1%}\n"
        f"MAE (Avg Error): {mae:.2f}\n"
        f"Total Plant Gain: {res_df['Real_Accumulated'].iloc[-1]:.1f}g\n"
        f"Total Agent Gain: {res_df['Agent_Accumulated'].iloc[-1]:.1f}g"
    )

    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(res_df['Day'], res_df['Real_Action'], label='Real Plant Action', color='blue', marker='o', alpha=0.6,
             linewidth=2)
    ax1.plot(res_df['Day'], res_df['Agent_Action'], label='Agent Policy Action', color='red', marker='x',
             linestyle='--', linewidth=2)

    if 'SecondBest_Action' in res_df.columns:
        _draw_second_best(ax1, res_df['Day'], res_df['SecondBest_Action'],
                          res_df.get('SecondBest_Source', [None] * len(res_df)),
                          '2nd-best action')

    ax1.set_title(f'Experiment {exp_id_val}: Agent vs Random Plant (ID: {plant_id})', fontsize=16)
    ax1.set_ylabel(f'Action Level (0-{NUM_ACTIONS - 1})', fontsize=12)
    ax1.set_ylim(-0.5, NUM_ACTIONS - 0.5)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11, verticalalignment='top', bbox=props)

    if not valid_rows.empty:
        ax2.bar(valid_rows['Day'], valid_rows['Diff'], color='purple', alpha=0.7)

    ax2.set_title(f'Experiment {exp_id_val}: Prediction Error per Day', fontsize=14)
    ax2.set_ylabel('Abs Diff (Error)')
    ax2.grid(axis='y', alpha=0.3)
    fig1.tight_layout()

    fig2, ax3 = plt.subplots(figsize=(14, 6))
    ax3.plot(res_df['Day'], res_df['Real_Accumulated'], label='Real Plant Growth', color='dodgerblue', marker='o',
             linewidth=3)
    ax3.plot(res_df['Day'], res_df['Agent_Accumulated'], label='Agent Expected Growth', color='forestgreen', marker='^',
             linestyle='-', linewidth=3)

    if 'SecondBest_Accumulated' in res_df.columns and res_df['SecondBest_Accumulated'].notna().any():
        _draw_second_best(ax3, res_df['Day'], res_df['SecondBest_Accumulated'],
                          res_df.get('SecondBest_Source', [None] * len(res_df)),
                          '2nd-best (single-day deviation)')

    ax3.set_title(f'Experiment {exp_id_val}: Accumulated Reward for Plant {plant_id}', fontsize=16)
    ax3.set_xlabel('Day in Experiment', fontsize=12)
    ax3.set_ylabel('Accumulated Gain (grams)', fontsize=12)
    ax3.legend(loc='upper left', fontsize=12)
    ax3.grid(True, alpha=0.4)
    fig2.tight_layout()

    plt.show()

# =====================================================================
# 4b. הפונקציה הראשית (המגרילה צמח מכל ניסוי)
# =====================================================================
def analyze_experiment_prediction_random_plant(model_file, use_climate_neighbours=True):
    # שימוש באותה פונקציית טעינה שכתבנו קודם!
    (df, policy, expected_rewards, is_cluster_model, NUM_ACTIONS, target_soil,
     action_method, q_table, weight_cfg) = load_and_preprocess_data(model_file)

    known_states = list(policy.keys())

    # ריצה על כל הניסויים
    for exp_id_val, exp_group in df.groupby('exp_ID'):
        # אוספים את כל ה-ID הייחודיים של הצמחים בניסוי הזה
        unique_plants = exp_group['unique_id'].unique()

        if len(unique_plants) == 0:
            continue

        # --- מגרילים צמח אחד מתוך הניסוי ---
        random_plant_id = random.choice(unique_plants)
        plant_df = exp_group[exp_group['unique_id'] == random_plant_id]

        print(f"\n{'=' * 50}")
        print(
            f"Processing Experiment: {exp_id_val} | Randomly Selected Plant: {random_plant_id} (out of {len(unique_plants)} plants)")

        # הרצת ההשוואה לצמח האקראי שנבחר
        res_df, valid_rows, accuracy, exp_avg_temp, exp_avg_hum = evaluate_single_plant(
            plant_df, policy, expected_rewards, is_cluster_model, known_states,
            q_table=q_table, weight_cfg=weight_cfg, use_climate_neighbours=use_climate_neighbours
        )

        # הדפסת האקלים
        print(f"Climate Averages -> Temp: {exp_avg_temp:.1f}°C | Humidity: {exp_avg_hum:.1f}%")
        print(f"{'=' * 50}")

        if res_df is None or valid_rows.empty:
            print(
                f"CRITICAL: Agent recognized NONE of the states for Plant {random_plant_id} in Experiment {exp_id_val}.")
            continue

        # ציור הגרפים (מעבירים את ה-ID של הצמח כדי שיופיע בכותרת)
        plot_random_plant_results(exp_id_val, random_plant_id, res_df, valid_rows, NUM_ACTIONS, accuracy)

def check_state_action_coverage(model_file):
    if not os.path.exists(model_file):
        print(f"Error: Model file '{model_file}' not found.")
        return

    print(f"Loading Agent: {model_file}...")
    with open(model_file, 'rb') as f:
        agent_data = pickle.load(f)

    # שליפת הנתונים מתוך המודל
    stored_num_states = agent_data.get('num_states', 700)
    num_actions = agent_data.get('num_actions', 50)
    expected_rewards = agent_data.get('expected_rewards', {})
    q_table = agent_data.get('q_table', {})
    is_cluster_model = 'clustering_method' in agent_data

    def get_meta_state(state):
        # במודלי GMM החדשים ה-state הוא: climate cluster + weight_state.
        # עבור כיסוי meta-state סופרים רק את רכיבי הקלאסטר, בלי המשקל.
        if is_cluster_model and isinstance(state, tuple) and len(state) > 3:
            return state[:-1]
        return state

    # חישוב הצירופים ברמת ה-meta-state (למשל 500 clusters X actions)
    total_theoretical_combinations = stored_num_states * num_actions
    valid_meta_combinations = set()
    active_meta_states = set()

    for key in expected_rewards:
        if isinstance(key, str):
            try:
                key = ast.literal_eval(key)
            except (SyntaxError, ValueError):
                continue
        if isinstance(key, tuple) and len(key) == 2:
            state, action = key
            meta_state = get_meta_state(state)
            active_meta_states.add(meta_state)
            valid_meta_combinations.add((meta_state, action))

    valid_combinations = len(valid_meta_combinations)
    coverage_percentage = (valid_combinations / total_theoretical_combinations) * 100 if total_theoretical_combinations > 0 else 0
    active_states = len(active_meta_states)
    states_coverage = (active_states / stored_num_states) * 100 if stored_num_states > 0 else 0

    print("\n" + "="*50)
    print("=== State-Action Coverage Analysis ===")
    print("="*50)
    print(f"Total Meta States (stored num_states): {stored_num_states}")
    if q_table:
        print(f"Expanded Q-table States: {len(q_table)}")
    print(f"Total Actions (Stomatal/Evap): {num_actions}")
    print("-" * 50)
    print(f"Theoretical Max Combinations: {total_theoretical_combinations:,}")
    print(f"Actual VALID Meta Combinations (with Reward): {valid_combinations:,}")
    print(f"Matrix Coverage (Density): {coverage_percentage:.2f}%")
    print("-" * 50)
    print(f"Meta States with AT LEAST ONE valid action: {active_states} out of {stored_num_states} ({states_coverage:.1f}%)")
    print("="*50 + "\n")
#q_agent_soil_kmeans_400_actions_50.pkl
#q_agent_sand_kmeans_1400_actions_50.pkl

#q_agent_soil_gmm_121_act_50_DT_GRANULARITY.pkl
#q_agent_sand_gmm_500_act_50_DT_GRANULARITY.pkl
#q_agent_soil_gmm_121_act_50_EVAPORATION_PERCENTAGE.pkl
#q_agent_sand_gmm_500_act_50_EVAPORATION_PERCENTAGE.pkl
#q_agent_sand_gmm_500_actions_50.pkl this is with 3 elements in the state
#q_agent_soil_gmm_121_actions_50.pkl this is with 3 elements in the state

#q_agent_sand_gmm_500_act_50_DT_GRANULARITY_new_state.pkl
#q_agent_sand_gmm_500_act_50_EVAPORATION_PERCENTAGE_new_state.pkl

#q_agent_soil_gmm_116_act_50_DT_GRANULARITY_new_state.pkl
#q_agent_soil_gmm_116_act_50_EVAPORATION_PERCENTAGE_new_state.pkl
if __name__ == "__main__":
    # pnw-based model (state = pnw growth band, reward = pnw overnight diff).
    # Swap to the "..._new_state.pkl" file to evaluate the old start_weight model.
    target_model = "q_agent_sand_gmm_500_act_50_DT_GRANULARITY_w-pnw_new_state.pkl"

    # use_climate_neighbours=True  -> fill the 2nd-best line with imputed (hollow)
    #                                 points where no same-state alternative exists.
    # use_climate_neighbours=False -> strict: only real (filled) 2nd-best points.
    # check_state_action_coverage(target_model)
    analyze_experiment_prediction_per_experiment(target_model, use_climate_neighbours=True)
    # analyze_experiment_prediction_random_plant(target_model, use_climate_neighbours=True)

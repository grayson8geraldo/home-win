"""
HOME WIN PREDICTION SYSTEM
===========================
Final production script for predicting football home wins.
Uses trained model + rule-based strategy filters.

Usage:
    python predict_home_win.py

Input: Enter match parameters when prompted.
Output: Prediction with confidence level and strategy recommendation.
"""

import pandas as pd
import numpy as np
import pickle
import os
import re
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')

MODEL_FILE = 'home_win_model.pkl'
SCALER_FILE = 'home_win_scaler.pkl'
FEATURES_FILE = 'model_features.pkl'

# The 19 features used by the model (pre-match only)
FEATURE_NAMES = [
    'Team Rating (Home)', 'Team Rating (Away)',
    'Team Form (Home)', 'Team Form (Away)',
    'XG_Predictability_Home', 'XG_Predictability_Away',
    'Match Score Prediction (Home)', 'Match Score Prediction (Away)',
    'rating_diff', 'form_diff', 'pred_score_diff',
    'predictability_diff', 'strength_diff',
    'rating_form_interaction', 'pred_dominance',
    'pred_score_home', 'pred_score_away',
    'pred_cs_diff', 'pred_bts'
]

# Input features the user needs to provide
INPUT_FEATURES = [
    'Team Rating (Home)',
    'Team Rating (Away)',
    'Team Form (Home)',
    'Team Form (Away)',
    'XG Predictability (Home) %',
    'XG Predictability (Away) %',
    'Match Score Prediction (Home)',
    'Match Score Prediction (Away)',
    'Correct Score Prediction Home goals',
    'Correct Score Prediction Away goals',
    'Both To Score (1=Yes, 0=No)',
]


def build_features(input_dict):
    """Build all 19 model features from raw user input."""
    d = {}
    d['Team Rating (Home)'] = input_dict['Team Rating (Home)']
    d['Team Rating (Away)'] = input_dict['Team Rating (Away)']
    d['Team Form (Home)'] = input_dict['Team Form (Home)']
    d['Team Form (Away)'] = input_dict['Team Form (Away)']
    d['XG_Predictability_Home'] = input_dict['XG Predictability (Home) %']
    d['XG_Predictability_Away'] = input_dict['XG Predictability (Away) %']
    d['Match Score Prediction (Home)'] = input_dict['Match Score Prediction (Home)']
    d['Match Score Prediction (Away)'] = input_dict['Match Score Prediction (Away)']
    d['pred_score_home'] = input_dict['Correct Score Prediction Home goals']
    d['pred_score_away'] = input_dict['Correct Score Prediction Away goals']
    d['pred_bts'] = input_dict['Both To Score (1=Yes, 0=No)']

    # Derived features
    d['rating_diff'] = d['Team Rating (Home)'] - d['Team Rating (Away)']
    d['form_diff'] = d['Team Form (Home)'] - d['Team Form (Away)']
    d['pred_score_diff'] = d['Match Score Prediction (Home)'] - d['Match Score Prediction (Away)']
    d['predictability_diff'] = d['XG_Predictability_Home'] - d['XG_Predictability_Away']
    d['strength_diff'] = (d['Team Rating (Home)'] + d['Team Form (Home)']) - \
                         (d['Team Rating (Away)'] + d['Team Form (Away)'])
    d['rating_form_interaction'] = (d['Team Rating (Home)'] * d['Team Form (Home)']) - \
                                   (d['Team Rating (Away)'] * d['Team Form (Away)'])

    total = d['Match Score Prediction (Home)'] + d['Match Score Prediction (Away)']
    d['pred_dominance'] = d['Match Score Prediction (Home)'] / total if total > 0 else 0.5

    d['pred_cs_diff'] = d['pred_score_home'] - d['pred_score_away']

    return d


def apply_rule_strategy(features):
    """
    Apply rule-based strategy filters.
    Returns tier classification and description.
    """
    rd = features['rating_diff']
    fd = features['form_diff']
    psd = features['pred_score_diff']
    sd = features['strength_diff']

    strategies_hit = []

    # Tier 1: Very High Confidence (win rate ~75-80%)
    if rd >= 2.5:
        strategies_hit.append(('TIER_1', f'Rating diff >= 2.5 ({rd:.1f})', 0.78))
    if psd >= 1.5:
        strategies_hit.append(('TIER_1', f'Pred score diff >= 1.5 ({psd:.1f})', 0.80))

    # Tier 2: High Confidence (win rate ~70-75%)
    if rd >= 1.5 and fd >= 1.5 and psd >= 0.4:
        strategies_hit.append(('TIER_2', f'RD>={rd:.1f} & FD>={fd:.1f} & PSD>={psd:.1f}', 0.73))
    if rd >= 2.0:
        strategies_hit.append(('TIER_2', f'Rating diff >= 2.0 ({rd:.1f})', 0.75))
    if rd >= 1.5 and psd >= 0.4:
        strategies_hit.append(('TIER_2', f'RD>={rd:.1f} & PSD>={psd:.1f}', 0.73))

    # Tier 3: Medium-High Confidence (win rate ~65-70%)
    if rd >= 1.5:
        strategies_hit.append(('TIER_3', f'Rating diff >= 1.5 ({rd:.1f})', 0.72))
    if psd >= 1.0:
        strategies_hit.append(('TIER_3', f'Pred score diff >= 1.0 ({psd:.1f})', 0.72))
    if rd >= 1.0 and fd >= 1.0 and psd >= 0.4:
        strategies_hit.append(('TIER_3', f'RD>={rd:.1f} & FD>={fd:.1f} & PSD>={psd:.1f}', 0.69))
    if sd >= 5:
        strategies_hit.append(('TIER_3', f'Strength diff >= 5 ({sd:.1f})', 0.72))

    # Tier 4: Moderate Confidence (win rate ~60-65%)
    if rd >= 1.0:
        strategies_hit.append(('TIER_4', f'Rating diff >= 1.0 ({rd:.1f})', 0.66))
    if psd >= 0.6:
        strategies_hit.append(('TIER_4', f'Pred score diff >= 0.6 ({psd:.1f})', 0.65))
    if sd >= 3:
        strategies_hit.append(('TIER_4', f'Strength diff >= 3 ({sd:.1f})', 0.68))

    # Tier 5: Low Confidence (win rate ~50-60%)
    if rd >= 0 and psd >= 0:
        strategies_hit.append(('TIER_5', f'Slight home advantage (RD={rd:.1f}, PSD={psd:.1f})', 0.59))

    return strategies_hit


def train_and_save_model():
    """Train the model on all available data and save it."""
    print("Training model on full dataset...")

    df1 = pd.read_excel("All 1ligi (1).xlsx", sheet_name="Sheet1")
    df2 = pd.read_excel("football_statistics.xlsx", sheet_name="Football Statistics")

    def parse_percentage(val):
        if pd.isna(val):
            return np.nan
        s = str(val).replace('%', '').strip()
        try:
            return float(s)
        except ValueError:
            return np.nan

    def parse_both_to_score(val):
        s = str(val)
        if 'Yes' in s:
            return 1
        elif 'No' in s:
            return 0
        return np.nan

    def parse_correct_score(val):
        s = str(val)
        match = re.search(r'(\d+)-(\d+)', s)
        if match:
            return int(match.group(1)), int(match.group(2))
        return np.nan, np.nan

    # Process File 1
    df1['XG_Predictability_Home'] = df1['XG Predictability (Home)'].apply(parse_percentage)
    df1['XG_Predictability_Away'] = df1['XG Predictability (Away)'].apply(parse_percentage)
    df1['source'] = 'file1'

    # Process File 2
    df2['XG_Predictability_Home'] = df2['XG Predictability (Home)'].apply(parse_percentage)
    df2['XG_Predictability_Away'] = df2['XG Predictability (Away)'].apply(parse_percentage)
    df2['source'] = 'file2'

    common_cols = [
        'Team (Home)', 'Team (Away)',
        'Team Rating (Home)', 'Team Rating (Away)',
        'Team Form (Home)', 'Team Form (Away)',
        'XG_Predictability_Home', 'XG_Predictability_Away',
        'Match Score Prediction (Home)', 'Match Score Prediction (Away)',
        'Correct Score', 'Both To Score',
        'Goals (Home)', 'Goals (Away)',
        'source'
    ]

    df = pd.concat([df1[common_cols], df2[common_cols]], ignore_index=True)

    # Dedup
    df['dedup_key'] = (
        df['Team (Home)'].str.strip().str.lower() + '|' +
        df['Team (Away)'].str.strip().str.lower() + '|' +
        df['Team Rating (Home)'].astype(str) + '|' +
        df['Team Rating (Away)'].astype(str) + '|' +
        df['Team Form (Home)'].astype(str) + '|' +
        df['Team Form (Away)'].astype(str) + '|' +
        df['Match Score Prediction (Home)'].astype(str) + '|' +
        df['Match Score Prediction (Away)'].astype(str)
    )
    df = df.sort_values('source', ascending=False)
    df = df.drop_duplicates(subset='dedup_key', keep='first')

    # Target
    df['home_win'] = (df['Goals (Home)'] > df['Goals (Away)']).astype(int)

    # Features
    df['pred_bts'] = df['Both To Score'].apply(parse_both_to_score)
    cs = df['Correct Score'].apply(parse_correct_score)
    df['pred_score_home'] = cs.apply(lambda x: x[0])
    df['pred_score_away'] = cs.apply(lambda x: x[1])

    df['rating_diff'] = df['Team Rating (Home)'] - df['Team Rating (Away)']
    df['form_diff'] = df['Team Form (Home)'] - df['Team Form (Away)']
    df['pred_score_diff'] = df['Match Score Prediction (Home)'] - df['Match Score Prediction (Away)']
    df['predictability_diff'] = df['XG_Predictability_Home'] - df['XG_Predictability_Away']
    df['strength_diff'] = (df['Team Rating (Home)'] + df['Team Form (Home)']) - \
                          (df['Team Rating (Away)'] + df['Team Form (Away)'])
    df['rating_form_interaction'] = (df['Team Rating (Home)'] * df['Team Form (Home)']) - \
                                    (df['Team Rating (Away)'] * df['Team Form (Away)'])
    total = df['Match Score Prediction (Home)'] + df['Match Score Prediction (Away)']
    df['pred_dominance'] = df['Match Score Prediction (Home)'] / total.replace(0, np.nan)
    df['pred_cs_diff'] = df['pred_score_home'] - df['pred_score_away']

    # Prepare training data
    model_data = df[FEATURE_NAMES + ['home_win']].dropna()
    X = model_data[FEATURE_NAMES]
    y = model_data['home_win']

    print(f"Training on {len(X)} matches...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
    model.fit(X_scaled, y)

    # Save
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
    with open(FEATURES_FILE, 'wb') as f:
        pickle.dump(FEATURE_NAMES, f)

    print(f"Model saved to {MODEL_FILE}")
    print(f"Scaler saved to {SCALER_FILE}")
    return model, scaler


def load_model():
    """Load trained model and scaler."""
    if not os.path.exists(MODEL_FILE):
        return train_and_save_model()

    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def predict_single_match(model, scaler, input_dict):
    """Make prediction for a single match."""
    features = build_features(input_dict)
    X = pd.DataFrame([features])[FEATURE_NAMES]
    X_scaled = scaler.transform(X)

    prob = model.predict_proba(X_scaled)[0][1]

    # Apply rule-based strategies
    strategies = apply_rule_strategy(features)
    best_tier = strategies[0] if strategies else ('TIER_5', 'No strong signal', 0.5)

    return prob, features, strategies, best_tier


def format_prediction(prob, features, strategies, best_tier, home_team='Home', away_team='Away'):
    """Format prediction output."""
    output = []
    output.append("=" * 70)
    output.append(f"  PREDICTION: {home_team} vs {away_team}")
    output.append("=" * 70)

    # ML Model prediction
    output.append(f"\n  ML Model Probability (Home Win): {prob:.1%}")

    if prob >= 0.70:
        ml_signal = "STRONG BET"
    elif prob >= 0.60:
        ml_signal = "MODERATE BET"
    elif prob >= 0.50:
        ml_signal = "WEAK BET"
    elif prob >= 0.45:
        ml_signal = "SKIP (borderline)"
    else:
        ml_signal = "SKIP (low probability)"

    output.append(f"  ML Signal: {ml_signal}")

    # Rule-based analysis
    output.append(f"\n  --- Rule-Based Strategy Analysis ---")

    tier_descriptions = {
        'TIER_1': 'VERY HIGH confidence (historical win rate 75-80%)',
        'TIER_2': 'HIGH confidence (historical win rate 70-75%)',
        'TIER_3': 'MEDIUM-HIGH confidence (historical win rate 65-70%)',
        'TIER_4': 'MODERATE confidence (historical win rate 60-65%)',
        'TIER_5': 'LOW confidence (historical win rate 50-60%)',
    }

    seen_tiers = set()
    for tier, desc, wr in strategies[:8]:
        if tier not in seen_tiers:
            output.append(f"\n  [{tier}] {tier_descriptions.get(tier, '')}")
            seen_tiers.add(tier)
        output.append(f"    - {desc} (hist. WR: {wr:.0%})")

    # Key metrics
    output.append(f"\n  --- Key Metrics ---")
    output.append(f"  Rating Diff:     {features['rating_diff']:+.1f}")
    output.append(f"  Form Diff:       {features['form_diff']:+.1f}")
    output.append(f"  Pred Score Diff: {features['pred_score_diff']:+.1f}")
    output.append(f"  Strength Diff:   {features['strength_diff']:+.1f}")
    output.append(f"  Pred Dominance:  {features['pred_dominance']:.3f}")

    # Final recommendation
    output.append(f"\n  {'=' * 50}")

    # Combined signal
    best_tier_name = best_tier[0]
    best_tier_wr = best_tier[2]

    if prob >= 0.65 and best_tier_name in ('TIER_1', 'TIER_2'):
        recommendation = "STRONG RECOMMENDATION: BET HOME WIN"
        confidence = "HIGH"
    elif prob >= 0.55 and best_tier_name in ('TIER_1', 'TIER_2', 'TIER_3'):
        recommendation = "MODERATE RECOMMENDATION: BET HOME WIN"
        confidence = "MEDIUM-HIGH"
    elif prob >= 0.50 and best_tier_name in ('TIER_1', 'TIER_2', 'TIER_3', 'TIER_4'):
        recommendation = "CAUTIOUS RECOMMENDATION: CONSIDER HOME WIN"
        confidence = "MEDIUM"
    elif prob >= 0.45:
        recommendation = "WEAK SIGNAL: RISKY BET"
        confidence = "LOW"
    else:
        recommendation = "NO BET: SKIP THIS MATCH"
        confidence = "NONE"

    output.append(f"  FINAL: {recommendation}")
    output.append(f"  Confidence Level: {confidence}")
    output.append(f"  ML Probability: {prob:.1%} | Best Rule WR: {best_tier_wr:.0%}")
    output.append("=" * 70)

    return '\n'.join(output)


def interactive_mode():
    """Interactive prediction mode."""
    model, scaler = load_model()

    while True:
        print("\n" + "=" * 70)
        print("  HOME WIN PREDICTION SYSTEM")
        print("  Enter match data (or 'q' to quit)")
        print("=" * 70)

        try:
            home_team = input("\n  Home Team Name: ").strip()
            if home_team.lower() == 'q':
                break
            away_team = input("  Away Team Name: ").strip()
            if away_team.lower() == 'q':
                break

            input_dict = {}
            prompts = [
                ('Team Rating (Home)', f'  Team Rating ({home_team}): '),
                ('Team Rating (Away)', f'  Team Rating ({away_team}): '),
                ('Team Form (Home)', f'  Team Form ({home_team}): '),
                ('Team Form (Away)', f'  Team Form ({away_team}): '),
                ('XG Predictability (Home) %', f'  XG Predictability ({home_team}) %: '),
                ('XG Predictability (Away) %', f'  XG Predictability ({away_team}) %: '),
                ('Match Score Prediction (Home)', f'  Match Score Prediction ({home_team}): '),
                ('Match Score Prediction (Away)', f'  Match Score Prediction ({away_team}): '),
                ('Correct Score Prediction Home goals', f'  Correct Score Prediction - {home_team} goals: '),
                ('Correct Score Prediction Away goals', f'  Correct Score Prediction - {away_team} goals: '),
                ('Both To Score (1=Yes, 0=No)', '  Both To Score (1=Yes, 0=No): '),
            ]

            for key, prompt in prompts:
                val = input(prompt).strip()
                if val.lower() == 'q':
                    return
                input_dict[key] = float(val)

            prob, features, strategies, best_tier = predict_single_match(
                model, scaler, input_dict
            )

            print(format_prediction(prob, features, strategies, best_tier, home_team, away_team))

        except ValueError as e:
            print(f"\n  Error: Invalid input - {e}")
            print("  Please enter numeric values.")
        except KeyboardInterrupt:
            print("\n  Exiting...")
            break

    print("\nGoodbye!")


def batch_predict(csv_path):
    """
    Batch prediction from CSV file.

    CSV must have columns:
    - home_team, away_team
    - team_rating_home, team_rating_away
    - team_form_home, team_form_away
    - xg_predictability_home, xg_predictability_away
    - match_score_pred_home, match_score_pred_away
    - correct_score_home, correct_score_away
    - both_to_score (1/0)
    """
    model, scaler = load_model()
    df = pd.read_csv(csv_path)

    results = []
    for _, row in df.iterrows():
        input_dict = {
            'Team Rating (Home)': row['team_rating_home'],
            'Team Rating (Away)': row['team_rating_away'],
            'Team Form (Home)': row['team_form_home'],
            'Team Form (Away)': row['team_form_away'],
            'XG Predictability (Home) %': row['xg_predictability_home'],
            'XG Predictability (Away) %': row['xg_predictability_away'],
            'Match Score Prediction (Home)': row['match_score_pred_home'],
            'Match Score Prediction (Away)': row['match_score_pred_away'],
            'Correct Score Prediction Home goals': row['correct_score_home'],
            'Correct Score Prediction Away goals': row['correct_score_away'],
            'Both To Score (1=Yes, 0=No)': row['both_to_score'],
        }

        prob, features, strategies, best_tier = predict_single_match(
            model, scaler, input_dict
        )

        results.append({
            'home_team': row.get('home_team', ''),
            'away_team': row.get('away_team', ''),
            'home_win_probability': round(prob, 4),
            'rating_diff': features['rating_diff'],
            'form_diff': features['form_diff'],
            'pred_score_diff': features['pred_score_diff'],
            'strength_diff': features['strength_diff'],
            'best_tier': best_tier[0],
            'best_tier_hist_wr': best_tier[2],
            'recommendation': 'BET' if prob >= 0.55 and best_tier[0] in ('TIER_1', 'TIER_2', 'TIER_3') else 'SKIP'
        })

    result_df = pd.DataFrame(results)
    output_path = csv_path.replace('.csv', '_predictions.csv')
    result_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return result_df


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == '--batch':
        if len(sys.argv) > 2:
            batch_predict(sys.argv[2])
        else:
            print("Usage: python predict_home_win.py --batch input.csv")
    elif len(sys.argv) > 1 and sys.argv[1] == '--train':
        train_and_save_model()
    else:
        interactive_mode()

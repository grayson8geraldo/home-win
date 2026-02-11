"""
Football Match Analysis & Home Win Prediction Strategy
=======================================================
Complete pipeline: data loading, cleaning, deduplication, EDA,
feature engineering, statistical testing, and model building.
"""

import pandas as pd
import numpy as np
import re
import warnings
import json
from itertools import combinations
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr, mannwhitneyu, kruskal
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, f1_score, accuracy_score, roc_curve
)
from sklearn.feature_selection import mutual_info_classif
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: LOAD AND PARSE DATA
# ============================================================
print("=" * 80)
print("STEP 1: LOADING AND PARSING DATA")
print("=" * 80)

df1 = pd.read_excel("All 1ligi (1).xlsx", sheet_name="Sheet1")
df2 = pd.read_excel("football_statistics.xlsx", sheet_name="Football Statistics")

print(f"File 1: {df1.shape[0]} rows, {df1.shape[1]} columns")
print(f"File 2: {df2.shape[0]} rows, {df2.shape[1]} columns")


# --- Parse string columns ---
def parse_percentage(val):
    """Convert percentage string like '71%' or '-2%' to float"""
    if pd.isna(val):
        return np.nan
    s = str(val).replace('%', '').strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_prediction_type(val):
    """Extract prediction type from 'Home Win (1.54)' -> 'Home Win'"""
    s = str(val)
    if 'Home Win' in s:
        return 'Home Win'
    elif 'Away Win' in s:
        return 'Away Win'
    elif 'Draw' in s:
        return 'Draw'
    elif 'Home' in s:
        return 'Home Advantage'
    elif 'Away' in s:
        return 'Away Advantage'
    return 'Other'


def parse_over_under(val):
    """Extract Over/Under from string"""
    s = str(val)
    if 'Over' in s:
        return 'Over'
    elif 'Under' in s:
        return 'Under'
    return 'Unknown'


def parse_both_to_score(val):
    """Extract Yes/No from Both To Score"""
    s = str(val)
    if 'Yes' in s:
        return 1
    elif 'No' in s:
        return 0
    return np.nan


def parse_correct_score(val):
    """Extract predicted score from Correct Score"""
    s = str(val)
    match = re.search(r'(\d+)-(\d+)', s)
    if match:
        return int(match.group(1)), int(match.group(2))
    return np.nan, np.nan


# Process File 1
df1['XG_Luckiness_Home'] = df1['XG Luckiness (Home)'].apply(parse_percentage)
df1['XG_Luckiness_Away'] = df1['XG Luckiness (Away)'].apply(parse_percentage)
df1['XG_Predictability_Home'] = df1['XG Predictability (Home)'].apply(parse_percentage)
df1['XG_Predictability_Away'] = df1['XG Predictability (Away)'].apply(parse_percentage)
df1['League'] = 'Unknown'
df1['Avg_XG_Scored_Home'] = np.nan
df1['Avg_XG_Scored_Away'] = np.nan
df1['Avg_XG_Conceded_Home'] = np.nan
df1['Avg_XG_Conceded_Away'] = np.nan
df1['source'] = 'file1'

# Process File 2 (XG Luckiness is actually Avg XG Scored - duplicate)
# In file 2, XG Predictability is still a percentage string
df2['XG_Predictability_Home'] = df2['XG Predictability (Home)'].apply(parse_percentage)
df2['XG_Predictability_Away'] = df2['XG Predictability (Away)'].apply(parse_percentage)
# File 2 has no real XG Luckiness data (it's same as Avg XG Scored)
df2['XG_Luckiness_Home'] = np.nan
df2['XG_Luckiness_Away'] = np.nan
df2['Avg_XG_Scored_Home'] = df2['Avg XG Scored (Home)']
df2['Avg_XG_Scored_Away'] = df2['Avg XG Scored (Away)']
df2['Avg_XG_Conceded_Home'] = df2['Avg XG Conceded (Home)']
df2['Avg_XG_Conceded_Away'] = df2['Avg XG Conceded (Away)']
df2['source'] = 'file2'

# Common columns for merging
common_cols = [
    'League', 'Team (Home)', 'Team (Away)',
    'Home / Away', 'Over / Under', 'Both To Score', 'Correct Score',
    'Team Rating (Home)', 'Team Rating (Away)',
    'Team Form (Home)', 'Team Form (Away)',
    'XG_Luckiness_Home', 'XG_Luckiness_Away',
    'XG_Predictability_Home', 'XG_Predictability_Away',
    'Avg_XG_Scored_Home', 'Avg_XG_Scored_Away',
    'Avg_XG_Conceded_Home', 'Avg_XG_Conceded_Away',
    'Match Score Prediction (Home)', 'Match Score Prediction (Away)',
    'Goals (Home)', 'Goals (Away)',
    'Expected Goals (Home)', 'Expected Goals (Away)',
    'source'
]

df = pd.concat([df1[common_cols], df2[common_cols]], ignore_index=True)
print(f"\nCombined dataset: {df.shape[0]} rows")

# ============================================================
# STEP 2: DEDUPLICATION
# ============================================================
print("\n" + "=" * 80)
print("STEP 2: DEDUPLICATION")
print("=" * 80)

# Create dedup key from multiple fields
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

dupes = df.duplicated(subset='dedup_key', keep=False)
n_dupes = dupes.sum()
print(f"Duplicate rows found: {n_dupes}")

if n_dupes > 0:
    # Keep the row with more data (prefer file2 which has Avg XG columns)
    df = df.sort_values('source', ascending=False)  # file2 first
    df = df.drop_duplicates(subset='dedup_key', keep='first')
    print(f"After dedup: {df.shape[0]} rows")
else:
    print("No duplicates found between files.")

# Also check for duplicates within each file
internal_dupes = df.duplicated(subset=[
    'Team (Home)', 'Team (Away)', 'Goals (Home)', 'Goals (Away)',
    'Team Rating (Home)', 'Team Rating (Away)'
], keep=False)
print(f"Internal duplicate pairs: {internal_dupes.sum()}")

# Remove internal duplicates
before = len(df)
df = df.drop_duplicates(subset=[
    'Team (Home)', 'Team (Away)', 'Goals (Home)', 'Goals (Away)',
    'Team Rating (Home)', 'Team Rating (Away)'
], keep='first')
print(f"Removed {before - len(df)} internal duplicates. Final: {len(df)} rows")

# ============================================================
# STEP 3: FEATURE ENGINEERING (excluding post-match stats & odds)
# ============================================================
print("\n" + "=" * 80)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 80)

# Target variable: Home Win
df['home_win'] = ((df['Goals (Home)'] > df['Goals (Away)'])).astype(int)
df['actual_result'] = np.where(
    df['Goals (Home)'] > df['Goals (Away)'], 'Home Win',
    np.where(df['Goals (Home)'] < df['Goals (Away)'], 'Away Win', 'Draw')
)

print(f"Target distribution:\n{df['actual_result'].value_counts().to_string()}")
print(f"Home Win rate: {df['home_win'].mean():.4f}")

# Extract features from string columns (direction only, no odds)
df['pred_over_under'] = df['Over / Under'].apply(parse_over_under)
df['pred_bts'] = df['Both To Score'].apply(parse_both_to_score)

cs_parsed = df['Correct Score'].apply(parse_correct_score)
df['pred_score_home'] = cs_parsed.apply(lambda x: x[0])
df['pred_score_away'] = cs_parsed.apply(lambda x: x[1])

# --- Core pre-match features ---
# Rating difference
df['rating_diff'] = df['Team Rating (Home)'] - df['Team Rating (Away)']
df['rating_ratio'] = df['Team Rating (Home)'] / df['Team Rating (Away)'].replace(0, np.nan)

# Form difference
df['form_diff'] = df['Team Form (Home)'] - df['Team Form (Away)']
df['form_ratio'] = df['Team Form (Home)'] / df['Team Form (Away)'].replace(0, np.nan)

# Prediction difference
df['pred_score_diff'] = df['Match Score Prediction (Home)'] - df['Match Score Prediction (Away)']
df['pred_total'] = df['Match Score Prediction (Home)'] + df['Match Score Prediction (Away)']

# XG Predictability
df['predictability_diff'] = df['XG_Predictability_Home'] - df['XG_Predictability_Away']
df['predictability_avg'] = (df['XG_Predictability_Home'] + df['XG_Predictability_Away']) / 2

# XG Luckiness (only from file1)
df['luckiness_diff'] = df['XG_Luckiness_Home'] - df['XG_Luckiness_Away']

# Avg XG features (only from file2)
df['avg_xg_scored_diff'] = df['Avg_XG_Scored_Home'] - df['Avg_XG_Scored_Away']
df['avg_xg_conceded_diff'] = df['Avg_XG_Conceded_Home'] - df['Avg_XG_Conceded_Away']
df['avg_xg_net_home'] = df['Avg_XG_Scored_Home'] - df['Avg_XG_Conceded_Home']
df['avg_xg_net_away'] = df['Avg_XG_Scored_Away'] - df['Avg_XG_Conceded_Away']
df['avg_xg_net_diff'] = df['avg_xg_net_home'] - df['avg_xg_net_away']

# Interaction features
df['rating_x_form_home'] = df['Team Rating (Home)'] * df['Team Form (Home)']
df['rating_x_form_away'] = df['Team Rating (Away)'] * df['Team Form (Away)']
df['rating_form_interaction'] = df['rating_x_form_home'] - df['rating_x_form_away']

# Home team strength indicator
df['home_strength'] = df['Team Rating (Home)'] + df['Team Form (Home)']
df['away_strength'] = df['Team Rating (Away)'] + df['Team Form (Away)']
df['strength_diff'] = df['home_strength'] - df['away_strength']

# Match Score Prediction dominance
df['pred_dominance'] = df['Match Score Prediction (Home)'] / (
    df['Match Score Prediction (Home)'] + df['Match Score Prediction (Away)']
).replace(0, np.nan)

# Predicted score from Correct Score column
df['pred_cs_diff'] = df['pred_score_home'] - df['pred_score_away']
df['pred_cs_total'] = df['pred_score_home'] + df['pred_score_away']

print(f"\nFeatures created. Total columns: {df.shape[1]}")

# ============================================================
# STEP 4: EXPLORATORY DATA ANALYSIS & PATTERN DISCOVERY
# ============================================================
print("\n" + "=" * 80)
print("STEP 4: EXPLORATORY DATA ANALYSIS & PATTERN DISCOVERY")
print("=" * 80)

# --- 4.1: Correlation Analysis ---
print("\n--- 4.1: Correlation with Home Win ---")
numeric_features = [
    'Team Rating (Home)', 'Team Rating (Away)',
    'Team Form (Home)', 'Team Form (Away)',
    'XG_Predictability_Home', 'XG_Predictability_Away',
    'Match Score Prediction (Home)', 'Match Score Prediction (Away)',
    'rating_diff', 'form_diff', 'pred_score_diff',
    'predictability_diff', 'predictability_avg',
    'rating_x_form_home', 'rating_x_form_away', 'rating_form_interaction',
    'home_strength', 'away_strength', 'strength_diff',
    'pred_dominance', 'pred_total',
    'pred_score_home', 'pred_score_away', 'pred_cs_diff', 'pred_cs_total',
    'pred_bts'
]

correlations = {}
for feat in numeric_features:
    valid = df[[feat, 'home_win']].dropna()
    if len(valid) > 30:
        corr, pval = pointbiserialr(valid['home_win'], valid[feat])
        correlations[feat] = {'correlation': corr, 'p_value': pval, 'n': len(valid)}

corr_df = pd.DataFrame(correlations).T.sort_values('correlation', ascending=False)
print(corr_df.to_string())

# --- 4.2: Mann-Whitney U tests ---
print("\n--- 4.2: Mann-Whitney U Tests (Home Win vs Not) ---")
home_win_mask = df['home_win'] == 1
mw_results = {}
for feat in numeric_features:
    valid = df[feat].dropna()
    group1 = df.loc[(home_win_mask) & (df[feat].notna()), feat]
    group2 = df.loc[(~home_win_mask) & (df[feat].notna()), feat]
    if len(group1) > 20 and len(group2) > 20:
        stat, pval = mannwhitneyu(group1, group2, alternative='two-sided')
        effect_size = stat / (len(group1) * len(group2))  # rank-biserial
        mw_results[feat] = {
            'U_stat': stat,
            'p_value': pval,
            'effect_size_r': 2 * effect_size - 1,
            'mean_hw': group1.mean(),
            'mean_not_hw': group2.mean()
        }

mw_df = pd.DataFrame(mw_results).T.sort_values('p_value')
print(mw_df.to_string())

# --- 4.3: Mutual Information ---
print("\n--- 4.3: Mutual Information Scores ---")
mi_features = [f for f in numeric_features if df[f].notna().sum() > 100]
valid_mask = df[mi_features + ['home_win']].notna().all(axis=1)
X_mi = df.loc[valid_mask, mi_features].values
y_mi = df.loc[valid_mask, 'home_win'].values

mi_scores = mutual_info_classif(X_mi, y_mi, random_state=42, n_neighbors=5)
mi_df = pd.DataFrame({'feature': mi_features, 'MI_score': mi_scores}).sort_values('MI_score', ascending=False)
print(mi_df.to_string(index=False))

# --- 4.4: Categorical features analysis ---
print("\n--- 4.4: Over/Under vs Home Win ---")
ct = pd.crosstab(df['pred_over_under'], df['home_win'])
print(ct)
if ct.shape[0] >= 2 and ct.shape[1] >= 2:
    chi2, p, dof, expected = chi2_contingency(ct)
    print(f"Chi2={chi2:.4f}, p={p:.6f}")

print("\n--- 4.5: BTS vs Home Win ---")
ct_bts = pd.crosstab(df['pred_bts'], df['home_win'])
print(ct_bts)
if ct_bts.shape[0] >= 2 and ct_bts.shape[1] >= 2:
    chi2, p, dof, expected = chi2_contingency(ct_bts)
    print(f"Chi2={chi2:.4f}, p={p:.6f}")

# --- 4.5: Hidden Patterns - Binned Analysis ---
print("\n--- 4.6: Home Win Rate by Rating Difference Bins ---")
df['rating_diff_bin'] = pd.cut(df['rating_diff'], bins=[-10, -3, -2, -1, 0, 1, 2, 3, 10])
hw_by_rd = df.groupby('rating_diff_bin', observed=True)['home_win'].agg(['mean', 'count'])
print(hw_by_rd.to_string())

print("\n--- 4.7: Home Win Rate by Form Difference Bins ---")
df['form_diff_bin'] = pd.cut(df['form_diff'], bins=[-10, -3, -2, -1, 0, 1, 2, 3, 10])
hw_by_fd = df.groupby('form_diff_bin', observed=True)['home_win'].agg(['mean', 'count'])
print(hw_by_fd.to_string())

print("\n--- 4.8: Home Win Rate by Pred Score Diff Bins ---")
df['pred_diff_bin'] = pd.cut(df['pred_score_diff'], bins=[-5, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 5])
hw_by_pd = df.groupby('pred_diff_bin', observed=True)['home_win'].agg(['mean', 'count'])
print(hw_by_pd.to_string())

print("\n--- 4.9: Home Win Rate by Predictability ---")
df['pred_home_bin'] = pd.cut(df['XG_Predictability_Home'], bins=[50, 65, 70, 75, 80, 85, 100])
hw_by_ph = df.groupby('pred_home_bin', observed=True)['home_win'].agg(['mean', 'count'])
print(hw_by_ph.to_string())

# --- 4.10: Combination Analysis ---
print("\n--- 4.10: Best Feature Combinations (2-way interactions) ---")
key_features = ['rating_diff', 'form_diff', 'pred_score_diff', 'predictability_diff', 'strength_diff']
for f1, f2 in combinations(key_features, 2):
    valid = df[[f1, f2, 'home_win']].dropna()
    med1, med2 = valid[f1].median(), valid[f2].median()
    valid['combo'] = (
        (valid[f1] > med1).astype(str) + '_' +
        (valid[f2] > med2).astype(str)
    )
    hw_rates = valid.groupby('combo')['home_win'].agg(['mean', 'count'])
    spread = hw_rates['mean'].max() - hw_rates['mean'].min()
    print(f"\n  {f1} x {f2} (spread={spread:.4f}):")
    print(f"  {hw_rates.to_string()}")


# ============================================================
# STEP 5: ALL STATISTICAL COMBINATIONS TESTING
# ============================================================
print("\n" + "=" * 80)
print("STEP 5: SYSTEMATIC FEATURE COMBINATION TESTING")
print("=" * 80)

# Define the feature pool (pre-match only)
feature_pool = [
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

# Filter to features with enough data
valid_features = [f for f in feature_pool if df[f].notna().sum() > len(df) * 0.5]
print(f"Features with >50% coverage: {len(valid_features)}")

# Prepare data
model_data = df[valid_features + ['home_win']].dropna()
X = model_data[valid_features]
y = model_data['home_win']
print(f"Modeling dataset: {len(model_data)} rows, {len(valid_features)} features")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test individual features
print("\n--- Individual Feature Performance (Logistic Regression AUC) ---")
individual_scores = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for i, feat in enumerate(valid_features):
    Xi = X_scaled[:, i:i+1]
    lr = LogisticRegression(random_state=42, max_iter=1000)
    scores = cross_val_score(lr, Xi, y, cv=cv, scoring='roc_auc')
    individual_scores[feat] = scores.mean()

ind_df = pd.DataFrame.from_dict(individual_scores, orient='index', columns=['AUC']).sort_values('AUC', ascending=False)
print(ind_df.to_string())

# Test feature combinations (pairs and triplets)
print("\n--- Top Feature Pairs (Logistic Regression AUC) ---")
pair_scores = {}
for f1, f2 in combinations(range(len(valid_features)), 2):
    Xi = X_scaled[:, [f1, f2]]
    lr = LogisticRegression(random_state=42, max_iter=1000)
    scores = cross_val_score(lr, Xi, y, cv=cv, scoring='roc_auc')
    pair_name = f"{valid_features[f1]} + {valid_features[f2]}"
    pair_scores[pair_name] = scores.mean()

pair_df = pd.DataFrame.from_dict(pair_scores, orient='index', columns=['AUC']).sort_values('AUC', ascending=False)
print(pair_df.head(20).to_string())

print("\n--- Top Feature Triplets (Logistic Regression AUC) ---")
triplet_scores = {}
for f1, f2, f3 in combinations(range(len(valid_features)), 3):
    Xi = X_scaled[:, [f1, f2, f3]]
    lr = LogisticRegression(random_state=42, max_iter=1000)
    scores = cross_val_score(lr, Xi, y, cv=cv, scoring='roc_auc')
    triplet_name = f"{valid_features[f1]} + {valid_features[f2]} + {valid_features[f3]}"
    triplet_scores[triplet_name] = scores.mean()

triplet_df = pd.DataFrame.from_dict(triplet_scores, orient='index', columns=['AUC']).sort_values('AUC', ascending=False)
print(triplet_df.head(20).to_string())

# ============================================================
# STEP 6: MODEL BUILDING AND COMPARISON
# ============================================================
print("\n" + "=" * 80)
print("STEP 6: MODEL BUILDING AND COMPARISON")
print("=" * 80)

# Use all valid features
models = {
    'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000, C=1.0),
    'RandomForest': RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=200, max_depth=4, min_samples_leaf=20, learning_rate=0.05, random_state=42),
    'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=4, min_child_weight=20, learning_rate=0.05, random_state=42, eval_metric='logloss', verbosity=0),
    'LightGBM': lgb.LGBMClassifier(n_estimators=200, max_depth=4, min_child_samples=20, learning_rate=0.05, random_state=42, verbose=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}
for name, model in models.items():
    auc_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    f1_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='f1')
    acc_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    prec_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='precision')
    rec_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='recall')

    results[name] = {
        'AUC': f"{auc_scores.mean():.4f} ± {auc_scores.std():.4f}",
        'F1': f"{f1_scores.mean():.4f} ± {f1_scores.std():.4f}",
        'Accuracy': f"{acc_scores.mean():.4f} ± {acc_scores.std():.4f}",
        'Precision': f"{prec_scores.mean():.4f} ± {prec_scores.std():.4f}",
        'Recall': f"{rec_scores.mean():.4f} ± {rec_scores.std():.4f}",
        'AUC_mean': auc_scores.mean()
    }
    print(f"\n{name}:")
    for k, v in results[name].items():
        if k != 'AUC_mean':
            print(f"  {k}: {v}")

# ============================================================
# STEP 7: FEATURE IMPORTANCE FROM BEST MODEL
# ============================================================
print("\n" + "=" * 80)
print("STEP 7: FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# Find best model
best_model_name = max(results, key=lambda x: results[x]['AUC_mean'])
print(f"Best model: {best_model_name}")

# Train best model on full data for feature importance
best_model = models[best_model_name]
best_model.fit(X_scaled, y)

if hasattr(best_model, 'feature_importances_'):
    importance = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    importance = np.abs(best_model.coef_[0])
else:
    importance = np.zeros(len(valid_features))

feat_imp = pd.DataFrame({
    'feature': valid_features,
    'importance': importance
}).sort_values('importance', ascending=False)
print("\nFeature Importance:")
print(feat_imp.to_string(index=False))

# ============================================================
# STEP 8: THRESHOLD OPTIMIZATION FOR HOME WIN STRATEGY
# ============================================================
print("\n" + "=" * 80)
print("STEP 8: STRATEGY DEVELOPMENT - THRESHOLD OPTIMIZATION")
print("=" * 80)

# Cross-validated predictions
from sklearn.model_selection import cross_val_predict

cv_probs = cross_val_predict(
    models[best_model_name], X_scaled, y, cv=cv, method='predict_proba'
)[:, 1]

# Find optimal thresholds
print("\n--- Threshold Analysis ---")
print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'N_preds':>10} {'Win_rate':>10}")
for threshold in np.arange(0.30, 0.85, 0.05):
    preds = (cv_probs >= threshold).astype(int)
    n_preds = preds.sum()
    if n_preds > 0:
        prec = (y[preds == 1] == 1).mean()
        rec = (preds[y == 1] == 1).mean()
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        print(f"{threshold:>10.2f} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {n_preds:>10d} {prec:>10.4f}")

# ============================================================
# STEP 9: RULE-BASED STRATEGY DISCOVERY
# ============================================================
print("\n" + "=" * 80)
print("STEP 9: RULE-BASED STRATEGY ANALYSIS")
print("=" * 80)

# Find best rule-based filters
print("\n--- Simple Rule Strategies ---")
strategies = []

# Strategy: Rating diff thresholds
for thresh in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    mask = df['rating_diff'] >= thresh
    n = mask.sum()
    if n > 30:
        wr = df.loc[mask, 'home_win'].mean()
        strategies.append({
            'rule': f'rating_diff >= {thresh}',
            'matches': n,
            'win_rate': wr,
            'wins': df.loc[mask, 'home_win'].sum()
        })

# Strategy: Form diff thresholds
for thresh in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    mask = df['form_diff'] >= thresh
    n = mask.sum()
    if n > 30:
        wr = df.loc[mask, 'home_win'].mean()
        strategies.append({
            'rule': f'form_diff >= {thresh}',
            'matches': n,
            'win_rate': wr,
            'wins': df.loc[mask, 'home_win'].sum()
        })

# Strategy: Pred score diff thresholds
for thresh in [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
    mask = df['pred_score_diff'] >= thresh
    n = mask.sum()
    if n > 30:
        wr = df.loc[mask, 'home_win'].mean()
        strategies.append({
            'rule': f'pred_score_diff >= {thresh}',
            'matches': n,
            'win_rate': wr,
            'wins': df.loc[mask, 'home_win'].sum()
        })

# Strategy: Strength diff thresholds
for thresh in [0, 1, 2, 3, 4, 5]:
    mask = df['strength_diff'] >= thresh
    n = mask.sum()
    if n > 30:
        wr = df.loc[mask, 'home_win'].mean()
        strategies.append({
            'rule': f'strength_diff >= {thresh}',
            'matches': n,
            'win_rate': wr,
            'wins': df.loc[mask, 'home_win'].sum()
        })

# Combination strategies
for rd in [0, 0.5, 1.0, 1.5]:
    for fd in [0, 0.5, 1.0, 1.5]:
        for pd_t in [0, 0.2, 0.4]:
            mask = (df['rating_diff'] >= rd) & (df['form_diff'] >= fd) & (df['pred_score_diff'] >= pd_t)
            n = mask.sum()
            if n > 30:
                wr = df.loc[mask, 'home_win'].mean()
                strategies.append({
                    'rule': f'RD>={rd} & FD>={fd} & PSD>={pd_t}',
                    'matches': n,
                    'win_rate': wr,
                    'wins': df.loc[mask, 'home_win'].sum()
                })

strat_df = pd.DataFrame(strategies).sort_values('win_rate', ascending=False)
print("\nTop 30 Strategies by Win Rate (min 30 matches):")
print(strat_df.head(30).to_string(index=False))

# Also show strategies with good balance of volume and accuracy
strat_df['score'] = strat_df['win_rate'] * np.log1p(strat_df['matches'])
strat_df_balanced = strat_df.sort_values('score', ascending=False)
print("\nTop 30 Balanced Strategies (win_rate * log(matches)):")
print(strat_df_balanced.head(30).to_string(index=False))


# ============================================================
# STEP 10: FINAL COMBINED STRATEGY
# ============================================================
print("\n" + "=" * 80)
print("STEP 10: FINAL COMBINED STRATEGY")
print("=" * 80)

# Train final model
final_model = models[best_model_name]
final_model.fit(X_scaled, y)

# Calibration analysis
from sklearn.calibration import calibration_curve
prob_true, prob_pred = calibration_curve(y, cv_probs, n_bins=10, strategy='quantile')
print("\nCalibration Analysis:")
print(f"{'Predicted Prob':>15} {'Actual Rate':>12} {'N matches':>10}")
for pt, pp in zip(prob_true, prob_pred):
    bin_mask = (cv_probs >= pp - 0.05) & (cv_probs < pp + 0.05)
    n = bin_mask.sum()
    print(f"{pp:>15.3f} {pt:>12.3f} {n:>10d}")

# ============================================================
# SAVE RESULTS
# ============================================================
print("\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Save cleaned dataset
df.to_csv('cleaned_football_data.csv', index=False)
print("Saved: cleaned_football_data.csv")

# Save feature importance
feat_imp.to_csv('feature_importance.csv', index=False)
print("Saved: feature_importance.csv")

# Save strategies
strat_df.to_csv('strategies_analysis.csv', index=False)
print("Saved: strategies_analysis.csv")

# Save model comparison
pd.DataFrame(results).T.to_csv('model_comparison.csv')
print("Saved: model_comparison.csv")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

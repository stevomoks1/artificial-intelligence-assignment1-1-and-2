"""
Feature Selection Script for Titanic Dataset
==============================================
This script performs:
1. Correlation analysis — remove highly correlated/redundant features
2. Feature importance — using Random Forest to rank features
3. Recursive Feature Elimination (RFE) — automated feature selection


"""

import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def correlation_analysis(df, target_col='Survived', threshold=0.85):
    """
    Analyze feature correlations to identify redundant features.
    
    Strategy:
    - Compute pairwise correlation matrix
    - Remove one feature from each pair with correlation > threshold
    - Keep the feature more correlated with the target (Survived)
    
    Args:
        df: DataFrame with features
        target_col: Name of the target variable
        threshold: Correlation threshold for removal
    
    Returns:
        list of features to drop
    """
    print("\n" + "=" * 60)
    print("CORRELATION ANALYSIS")
    print("=" * 60)

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])

    # Compute correlation matrix
    corr_matrix = numeric_df.corr().abs()

    # Show top correlations with target
    if target_col in corr_matrix.columns:
        target_corr = corr_matrix[target_col].sort_values(ascending=False)
        print(f"\nTop feature correlations with '{target_col}':")
        for feat, corr in target_corr.head(15).items():
            if feat != target_col:
                print(f"  {feat:35s}: {corr:.4f}")

    # Find highly correlated feature pairs
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Identify features to drop
    features_to_drop = set()
    high_corr_pairs = []

    for col in upper_tri.columns:
        for idx in upper_tri.index:
            if upper_tri.loc[idx, col] > threshold:
                high_corr_pairs.append((idx, col, upper_tri.loc[idx, col]))
                # Drop the feature less correlated with target
                if target_col in corr_matrix.columns:
                    corr_with_target_idx = abs(corr_matrix.loc[idx, target_col])
                    corr_with_target_col = abs(corr_matrix.loc[col, target_col])
                    if corr_with_target_idx > corr_with_target_col:
                        features_to_drop.add(col)
                    else:
                        features_to_drop.add(idx)
                else:
                    features_to_drop.add(col)

    print(f"\nHighly correlated pairs (threshold > {threshold}):")
    if high_corr_pairs:
        for feat1, feat2, corr in high_corr_pairs:
            drop_marker = " ← DROP" if feat1 in features_to_drop else ""
            drop_marker2 = " ← DROP" if feat2 in features_to_drop else ""
            print(f"  {feat1}{drop_marker} ↔ {feat2}{drop_marker2}: {corr:.4f}")
    else:
        print("  No highly correlated pairs found at this threshold.")

    print(f"\nFeatures recommended for removal: {list(features_to_drop)}")
    return list(features_to_drop)


def feature_importance_analysis(df, target_col='Survived', n_estimators=100):
    """
    Rank features using Random Forest feature importance.
    
    Random Forest's feature_importances_ attribute measures how much
    each feature contributes to reducing impurity across all trees.
    Features with higher importance are more predictive of survival.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of the target variable
        n_estimators: Number of trees in the forest
    
    Returns:
        DataFrame with feature importance rankings
    """
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (Random Forest)")
    print("=" * 60)

    # Prepare data
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c != target_col]
    X = df[feature_cols].fillna(0)
    y = df[target_col]

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # Get feature importances
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)

    print(f"\nFeature Importance Rankings (Random Forest with {n_estimators} trees):\n")
    for i, row in importance_df.iterrows():
        bar_len = int(row['Importance'] * 100)
        bar = '█' * bar_len
        print(f"  {row['Feature']:35s}: {row['Importance']:.4f} {bar}")

    # Identify low-importance features
    low_importance = importance_df[importance_df['Importance'] < 0.01]['Feature'].tolist()
    if low_importance:
        print(f"\nLow-importance features (< 0.01): {low_importance}")

    return importance_df


def recursive_feature_elimination(df, target_col='Survived', n_features_to_select=10):
    """
    Perform Recursive Feature Elimination (RFE) using Random Forest.
    
    RFE works by:
    1. Training a model with all features
    2. Removing the least important feature
    3. Repeating until desired number of features is reached
    
    This provides a more robust feature selection than single-pass importance
    because it accounts for feature interactions.
    
    Args:
        df: DataFrame with features and target
        target_col: Name of the target variable
        n_features_to_select: Number of features to keep
    
    Returns:
        List of selected features
    """
    print("\n" + "=" * 60)
    print("RECURSIVE FEATURE ELIMINATION (RFE)")
    print("=" * 60)

    # Prepare data
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c != target_col]
    X = df[feature_cols].fillna(0)
    y = df[target_col]

    # Don't select more features than available
    n_features = min(n_features_to_select, len(feature_cols))

    # RFE with Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=rf, n_features_to_select=n_features, step=1)
    rfe.fit(X, y)

    # Results
    rfe_results = pd.DataFrame({
        'Feature': feature_cols,
        'Selected': rfe.support_,
        'Ranking': rfe.ranking_
    }).sort_values('Ranking')

    selected_features = rfe_results[rfe_results['Selected']]['Feature'].tolist()
    eliminated_features = rfe_results[~rfe_results['Selected']]['Feature'].tolist()

    print(f"\nRFE selected {n_features} features:\n")
    print("SELECTED features:")
    for feat in selected_features:
        print(f"  ✓ {feat}")

    print(f"\nELIMINATED features (in order of elimination):")
    for _, row in rfe_results[~rfe_results['Selected']].sort_values('Ranking', ascending=False).iterrows():
        print(f"  ✗ {row['Feature']} (eliminated at step {row['Ranking']})")

    return selected_features


def select_features(input_path, output_path=None):
    """
    Run the complete feature selection process.
    """
    print("=" * 60)
    print("TITANIC FEATURE SELECTION PIPELINE")
    print("=" * 60)

    # Load engineered data
    df = pd.read_csv(input_path)
    print(f"\nLoaded engineered dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    target_col = 'Survived'

    # 1. Correlation Analysis
    features_to_drop = correlation_analysis(df, target_col)

    # 2. Feature Importance
    importance_df = feature_importance_analysis(df, target_col)

    # 3. Recursive Feature Elimination (Extra Credit)
    selected_rfe = recursive_feature_elimination(df, target_col)

    # Final Feature Selection Decision
    print("\n" + "=" * 60)
    print("FINAL FEATURE SELECTION")
    print("=" * 60)

    # Combine insights from all methods
    # Start with all numeric features
    all_features = [c for c in df.select_dtypes(include=[np.number]).columns 
                    if c != target_col]

    # Remove highly correlated features
    remaining = [f for f in all_features if f not in features_to_drop]

    # Keep features that are either high-importance or RFE-selected
    top_importance = importance_df.head(15)['Feature'].tolist()
    combined_selected = list(set(remaining) & (set(top_importance) | set(selected_rfe)))

    # Ensure we have a reasonable number
    if len(combined_selected) < 5:
        combined_selected = selected_rfe  # Fall back to RFE selection

    print(f"\nFinal selected features ({len(combined_selected)}):")
    for feat in combined_selected:
        imp = importance_df[importance_df['Feature'] == feat]['Importance'].values
        imp_str = f" (importance: {imp[0]:.4f})" if len(imp) > 0 else ""
        in_rfe = " [RFE selected]" if feat in selected_rfe else ""
        print(f"  • {feat}{imp_str}{in_rfe}")

    print(f"\nDropped features ({len(all_features) - len(combined_selected)}):")
    dropped = [f for f in all_features if f not in combined_selected]
    for feat in dropped:
        reasons = []
        if feat in features_to_drop:
            reasons.append("highly correlated")
        if feat not in top_importance:
            reasons.append("low importance")
        if feat not in selected_rfe:
            reasons.append("RFE eliminated")
        print(f"  ✗ {feat} — Reason: {', '.join(reasons) if reasons else 'combined criteria'}")

    # Save selected feature dataset
    if output_path:
        final_cols = [target_col] + combined_selected
        df_selected = df[final_cols]
        df_selected.to_csv(output_path, index=False)
        print(f"\nSelected features dataset saved to: {output_path}")

    return combined_selected


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    input_path = os.path.join(project_dir, "data", "train_engineered.csv")
    output_path = os.path.join(project_dir, "data", "train_selected.csv")

    selected_features = select_features(input_path, output_path)

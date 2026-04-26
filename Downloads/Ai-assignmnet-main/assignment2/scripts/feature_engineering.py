"""
Feature Engineering Script for Titanic Dataset
================================================
This script creates derived features, encodes categoricals,
creates interaction features, and applies transformations.


Features Created:
- FamilySize = SibSp + Parch + 1
- IsAlone = 1 if FamilySize == 1 else 0
- Title (extracted from Name)
- Deck (extracted from Cabin — uses HasCabin from cleaned data)
- AgeGroup (Child, Teen, Adult, Senior)
- FarePerPerson = Fare / FamilySize
- Categorical encodings (one-hot for Sex, Embarked, Title)
- Log-transformed features (Fare, Age)
- Standardized features

"""

import pandas as pd
import numpy as np
import os
import re


def extract_title(name):
    """Extract title from passenger name (e.g., 'Mr', 'Mrs', 'Miss')."""
    title_search = re.search(r' ([A-Za-z]+)\.', name)
    if title_search:
        return title_search.group(1)
    return "Unknown"


def simplify_title(title):
    """
    Simplify rare titles into common categories.
    Rationale: Many titles are very rare (e.g., 'Countess', 'Capt') 
    and would create sparse features. Grouping them preserves signal 
    while reducing dimensionality.
    """
    title_mapping = {
        'Mr': 'Mr',
        'Miss': 'Miss',
        'Mrs': 'Mrs',
        'Master': 'Master',
        'Dr': 'Rare',
        'Rev': 'Rare',
        'Col': 'Rare',
        'Major': 'Rare',
        'Mlle': 'Miss',
        'Countess': 'Rare',
        'Ms': 'Miss',
        'Lady': 'Rare',
        'Jonkheer': 'Rare',
        'Don': 'Rare',
        'Dona': 'Rare',
        'Mme': 'Mrs',
        'Capt': 'Rare',
        'Sir': 'Rare'
    }
    return title_mapping.get(title, 'Rare')


def create_age_group(age):
    """
    Categorize age into life-stage groups.
    Rationale: Age as a continuous variable may have non-linear effects
    on survival. Grouping captures the 'women and children first' policy.
    """
    if age <= 12:
        return 'Child'
    elif age <= 18:
        return 'Teen'
    elif age <= 60:
        return 'Adult'
    else:
        return 'Senior'


def create_derived_features(df):
    """
    Create new features from existing columns.
    
    Each derived feature is designed to capture survival-relevant information:
    - FamilySize: Larger families may have different survival patterns
    - IsAlone: Solo travelers may behave differently in emergencies
    - Title: Social status indicator
    - AgeGroup: Captures evacuation priority policies
    - FarePerPerson: Better proxy for wealth than raw fare (which is per ticket)
    """
    print("\n" + "=" * 60)
    print("CREATING DERIVED FEATURES")
    print("=" * 60)

    # 1. FamilySize
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print(f"\n1. FamilySize (SibSp + Parch + 1)")
    print(f"   Range: {df['FamilySize'].min()} to {df['FamilySize'].max()}")
    print(f"   Mean: {df['FamilySize'].mean():.2f}")

    # 2. IsAlone
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print(f"\n2. IsAlone (1 if FamilySize == 1)")
    print(f"   Alone: {df['IsAlone'].sum()} ({df['IsAlone'].mean()*100:.1f}%)")
    print(f"   Not alone: {(1-df['IsAlone']).sum()} ({(1-df['IsAlone']).mean()*100:.1f}%)")

    # 3. Title from Name
    if 'Name' in df.columns:
        df['Title'] = df['Name'].apply(extract_title)
        df['Title'] = df['Title'].apply(simplify_title)
        print(f"\n3. Title (extracted from Name)")
        print(f"   Distribution:\n{df['Title'].value_counts().to_string()}")
    else:
        print("\n3. Title: Name column not found, skipping title extraction")

    # 4. AgeGroup
    df['AgeGroup'] = df['Age'].apply(create_age_group)
    print(f"\n4. AgeGroup (Child/Teen/Adult/Senior)")
    print(f"   Distribution:\n{df['AgeGroup'].value_counts().to_string()}")

    # 5. FarePerPerson
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    print(f"\n5. FarePerPerson (Fare / FamilySize)")
    print(f"   Mean: {df['FarePerPerson'].mean():.2f}")
    print(f"   Median: {df['FarePerPerson'].median():.2f}")

    return df


def encode_categoricals(df):
    """
    Encode categorical features for model compatibility.
    
    Strategy:
    - One-hot encode nominal features: Sex, Embarked, Title, AgeGroup
    - Keep Pclass as-is (ordinal — 1st > 2nd > 3rd)
    """
    print("\n" + "=" * 60)
    print("CATEGORICAL ENCODING")
    print("=" * 60)

    # One-hot encode nominal features
    categorical_cols = []
    for col in ['Sex', 'Embarked', 'Title', 'AgeGroup']:
        if col in df.columns:
            categorical_cols.append(col)

    print(f"\nOne-hot encoding: {categorical_cols}")
    df_encoded = pd.get_dummies(df, columns=categorical_cols, prefix=categorical_cols,
                                 dtype=int)

    new_cols = [c for c in df_encoded.columns if c not in df.columns]
    print(f"New encoded columns ({len(new_cols)}):")
    for col in new_cols:
        print(f"  - {col}: {df_encoded[col].sum()} positive values")

    # Pclass stays as ordinal (1, 2, 3 already has meaning)
    print(f"\nPclass kept as ordinal (1=First, 2=Second, 3=Third)")

    return df_encoded


def create_interaction_features(df):
    """
    Create interaction features that capture combined effects.
    
    These features capture relationships between variables:
    - Pclass_Fare: Class-adjusted fare (captures within-class wealth variation)
    - Age_Pclass: Age-class interaction (young children in higher classes may have 
      had even better survival chances)
    """
    print("\n" + "=" * 60)
    print("INTERACTION FEATURES")
    print("=" * 60)

    # Pclass × Fare interaction
    df['Pclass_Fare'] = df['Pclass'] * df['Fare']
    print(f"\n1. Pclass_Fare (Pclass × Fare)")
    print(f"   Range: {df['Pclass_Fare'].min():.2f} to {df['Pclass_Fare'].max():.2f}")

    # Age × Pclass interaction
    df['Age_Pclass'] = df['Age'] * df['Pclass']
    print(f"\n2. Age_Pclass (Age × Pclass)")
    print(f"   Range: {df['Age_Pclass'].min():.2f} to {df['Age_Pclass'].max():.2f}")

    return df


def apply_transformations(df):
    """
    Apply feature transformations:
    - Log transform skewed features (Fare, FarePerPerson)
    - Standardize/scale numerical features
    
    Rationale:
    - Log transform: Fare is highly right-skewed; log transform 
      normalizes the distribution for better model performance
    - Standardization: Ensures all features are on the same scale,
      critical for distance-based models (KNN, SVM, etc.)
    """
    print("\n" + "=" * 60)
    print("FEATURE TRANSFORMATIONS")
    print("=" * 60)

    # Log transform skewed features
    # Add 1 to avoid log(0)
    print("\nLog Transformations:")
    for col in ['Fare', 'FarePerPerson']:
        if col in df.columns:
            new_col = f'{col}_Log'
            df[new_col] = np.log1p(df[col])
            skew_before = df[col].skew()
            skew_after = df[new_col].skew()
            print(f"  {col}: skewness {skew_before:.3f} → {new_col}: skewness {skew_after:.3f}")

    # Log transform Age
    df['Age_Log'] = np.log1p(df['Age'])
    print(f"  Age: skewness {df['Age'].skew():.3f} → Age_Log: skewness {df['Age_Log'].skew():.3f}")

    # Standardize numerical features
    print("\nStandardization (z-score):")
    numerical_cols = ['Age', 'Fare', 'FarePerPerson', 'FamilySize', 
                      'Age_Log', 'Fare_Log', 'FarePerPerson_Log']
    numerical_cols = [c for c in numerical_cols if c in df.columns]

    for col in numerical_cols:
        new_col = f'{col}_Scaled'
        mean_val = df[col].mean()
        std_val = df[col].std()
        if std_val > 0:
            df[new_col] = (df[col] - mean_val) / std_val
            print(f"  {col}: mean={mean_val:.3f}, std={std_val:.3f} → {new_col}")

    return df


def engineer_features(input_path, output_path=None):
    """
    Run the complete feature engineering process.
    """
    print("=" * 60)
    print("TITANIC FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Load cleaned data
    df = pd.read_csv(input_path)
    print(f"\nLoaded cleaned dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    # Create derived features
    df = create_derived_features(df)

    # Categorical encoding
    df = encode_categoricals(df)

    # Interaction features
    df = create_interaction_features(df)

    # Feature transformations
    df = apply_transformations(df)

    # Drop non-numeric / identifier columns for final model dataset
    cols_to_drop = ['Name', 'Ticket', 'PassengerId']
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    if existing_drops:
        print(f"\nDropping non-useful columns: {existing_drops}")
        df_model = df.drop(columns=existing_drops)
    else:
        df_model = df.copy()

    print(f"\nFinal engineered dataset: {df_model.shape[0]} rows × {df_model.shape[1]} columns")
    print(f"Columns: {list(df_model.columns)}")

    # Save
    if output_path:
        df_model.to_csv(output_path, index=False)
        print(f"\nEngineered dataset saved to: {output_path}")

    return df_model


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    input_path = os.path.join(project_dir, "data", "train_cleaned.csv")
    output_path = os.path.join(project_dir, "data", "train_engineered.csv")

    df_engineered = engineer_features(input_path, output_path)

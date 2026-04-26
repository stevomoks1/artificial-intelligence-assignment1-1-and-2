"""
Data Cleaning Script for Titanic Dataset
=========================================
This script handles:
1. Missing Value Handling (imputation, indicator columns, column drops)
2. Outlier Handling (detection and capping for Age and Fare)
3. Data Consistency (fixing inconsistencies, removing duplicates)
4. Outputs cleaned dataset as train_cleaned.csv

"""

import pandas as pd
import numpy as np
import os


def load_data(filepath):
    """Load the Titanic dataset from CSV."""
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def identify_missing_values(df):
    """Identify and report missing values in all columns."""
    print("\n" + "=" * 60)
    print("MISSING VALUE ANALYSIS")
    print("=" * 60)

    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100

    missing_summary = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': missing_pct.round(2)
    })
    missing_summary = missing_summary[missing_summary['Missing Count'] > 0]
    missing_summary = missing_summary.sort_values('Missing %', ascending=False)

    if len(missing_summary) > 0:
        print("\nColumns with missing values:")
        print(missing_summary.to_string())
    else:
        print("\nNo missing values found!")

    return missing_summary


def handle_missing_values(df):
    """
    Handle missing values with appropriate strategies:
    - Age: Impute with median (grouped by Pclass and Sex for better accuracy)
    - Cabin: Too many missing (~77%) — create indicator column, then drop original
    - Embarked: Impute with mode (only 2 missing values)
    """
    print("\n" + "-" * 50)
    print("HANDLING MISSING VALUES")
    print("-" * 50)

    # --- Age: Impute with median grouped by Pclass and Sex ---
    # Rationale: Age distribution varies by class and sex, so grouped median
    # is more accurate than overall median
    print("\n1. Age: Imputing with median grouped by (Pclass, Sex)")
    age_before = df['Age'].isnull().sum()
    df['Age'] = df.groupby(['Pclass', 'Sex'])['Age'].transform(
        lambda x: x.fillna(x.median())
    )
    # Fill any remaining with overall median
    df['Age'] = df['Age'].fillna(df['Age'].median())
    print(f"   Missing before: {age_before}, after: {df['Age'].isnull().sum()}")

    # --- Cabin: Create indicator column + drop original ---
    # Rationale: 77% missing — too many to impute meaningfully, but having
    # cabin info may itself be predictive (richer passengers more likely to have cabin recorded)
    print("\n2. Cabin: Creating 'HasCabin' indicator (0/1), dropping original")
    df['HasCabin'] = df['Cabin'].notna().astype(int)
    cabin_before = df['Cabin'].isnull().sum()
    df = df.drop('Cabin', axis=1)
    print(f"   Original Cabin missing count: {cabin_before}")
    print(f"   HasCabin distribution: {df['HasCabin'].value_counts().to_dict()}")

    # --- Embarked: Impute with mode ---
    # Rationale: Only 2 missing values — mode imputation is simple and appropriate
    print("\n3. Embarked: Imputing with mode")
    embarked_before = df['Embarked'].isnull().sum()
    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)
    print(f"   Missing before: {embarked_before}, after: {df['Embarked'].isnull().sum()}")
    print(f"   Mode used: '{embarked_mode}'")

    return df


def handle_outliers(df):
    """
    Detect and handle outliers in numerical columns (Age, Fare):
    - Use IQR method for detection
    - Cap extreme values at the whisker boundaries (winsorization)
    """
    print("\n" + "-" * 50)
    print("OUTLIER HANDLING")
    print("-" * 50)

    for col in ['Age', 'Fare']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers_before = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()

        print(f"\n{col}:")
        print(f"  Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
        print(f"  Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        print(f"  Outliers detected: {outliers_before}")

        # Cap outliers (winsorization)
        df[col] = df[col].clip(lower=max(0, lower_bound), upper=upper_bound)

        outliers_after = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        print(f"  Outliers after capping: {outliers_after}")
        print(f"  New range: [{df[col].min():.2f}, {df[col].max():.2f}]")

    return df


def ensure_data_consistency(df):
    """
    Fix data consistency issues:
    - Ensure Sex values are standardized (lowercase: male/female)
    - Ensure Embarked values are valid (S, C, Q)
    - Remove duplicate rows if any
    """
    print("\n" + "-" * 50)
    print("DATA CONSISTENCY")
    print("-" * 50)

    # Fix Sex values - ensure consistent lowercase
    print("\n1. Sex column — standardizing values:")
    df['Sex'] = df['Sex'].str.strip().str.lower()
    print(f"   Unique values: {df['Sex'].unique()}")
    assert set(df['Sex'].unique()) == {'male', 'female'}, "Unexpected Sex values!"

    # Fix Embarked values - ensure valid values
    print("\n2. Embarked column — checking valid values:")
    df['Embarked'] = df['Embarked'].str.strip().str.upper()
    print(f"   Unique values: {df['Embarked'].unique()}")
    valid_embarked = {'S', 'C', 'Q'}
    assert set(df['Embarked'].unique()).issubset(valid_embarked), "Unexpected Embarked values!"

    # Remove duplicates
    print("\n3. Checking for duplicates:")
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"   Found {dup_count} duplicate rows — removing...")
        df = df.drop_duplicates()
        print(f"   Rows after dedup: {len(df)}")
    else:
        print(f"   No duplicate rows found.")

    return df


def clean_data(input_path, output_path):
    """
    Run the complete data cleaning process.
    
    Steps:
    1. Load data
    2. Identify missing values
    3. Handle missing values (impute/indicator/drop)
    4. Handle outliers (detect and cap)
    5. Ensure data consistency
    6. Save cleaned data
    """
    print("=" * 60)
    print("TITANIC DATA CLEANING PIPELINE")
    print("=" * 60)

    # Load
    df = load_data(input_path)

    # Identify missing values
    identify_missing_values(df)

    # Handle missing values
    df = handle_missing_values(df)

    # Handle outliers
    df = handle_outliers(df)

    # Ensure consistency
    df = ensure_data_consistency(df)

    # Final validation
    print("\n" + "=" * 60)
    print("FINAL VALIDATION")
    print("=" * 60)
    print(f"\nCleaned dataset shape: {df.shape}")
    remaining_missing = df.isnull().sum().sum()
    print(f"Remaining missing values: {remaining_missing}")
    print(f"\nColumn types:\n{df.dtypes}")

    # Save
    df.to_csv(output_path, index=False)
    print(f"\nCleaned dataset saved to: {output_path}")

    return df


if __name__ == "__main__":
    # Determine paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    input_path = os.path.join(project_dir, "data", "train.csv")
    output_path = os.path.join(project_dir, "data", "train_cleaned.csv")

    df_cleaned = clean_data(input_path, output_path)

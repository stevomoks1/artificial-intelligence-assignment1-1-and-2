# Titanic Dataset Analysis - Assignment 2

## Objective
Build a predictive model for Titanic survival by performing **data cleaning**, **feature engineering**, and **feature selection**.

## Dataset
- **Source**: [Titanic - Machine Learning from Disaster (Kaggle)](https://www.kaggle.com/c/titanic)
- **Training Data**: `data/train.csv` (891 passengers, 12 features)

## Project Structure
```
titanic_assignment/
│
├── data/
│   ├── train.csv              # Original dataset
│   ├── train_cleaned.csv      # After data cleaning
│   ├── train_engineered.csv   # After feature engineering
│   └── train_selected.csv     # Final selected features
│
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb  # Main analysis notebook
│
├── scripts/
│   ├── data_cleaning.py       # Data cleaning pipeline
│   ├── feature_engineering.py # Feature engineering pipeline
│   └── feature_selection.py   # Feature selection pipeline
│
├── README.md
└── requirements.txt
```

## Approach

### Part 1: Data Cleaning
1. **Missing Values**:
   - **Age** (19.87% missing): Imputed with median grouped by `(Pclass, Sex)` — more accurate than a simple overall median since age distributions vary by class and gender.
   - **Cabin** (77.10% missing): Created binary indicator `HasCabin` — too many missing to impute, but presence of cabin info is itself predictive of wealth/status.
   - **Embarked** (0.22% missing): Imputed with mode ('S' — Southampton).

2. **Outliers**: Used IQR method to detect outliers in Age (33 outliers) and Fare (116 outliers). Applied winsorization (capping) at the IQR boundaries.

3. **Data Consistency**: Standardized Sex values to lowercase, Embarked values validated against known ports (S, C, Q). No duplicate rows found.

### Part 2: Feature Engineering
1. **Derived Features**:
   - `FamilySize = SibSp + Parch + 1` — family dynamics affect survival
   - `IsAlone = 1 if FamilySize == 1` — solo travelers may behave differently
   - `Title` — extracted from Name (Mr, Mrs, Miss, Master, Rare) — social status proxy
   - `AgeGroup` — Child/Teen/Adult/Senior — captures evacuation priorities
   - `FarePerPerson = Fare / FamilySize` — better wealth indicator

2. **Categorical Encoding**: One-hot encoded Sex, Embarked, Title, AgeGroup (13 new binary features). Pclass kept as ordinal.

3. **Interaction Features**: `Pclass × Fare` and `Age × Pclass` to capture combined effects.

4. **Transformations**: Log transform reduced skewness (Fare: 1.08 → -0.24). Z-score standardization applied for model compatibility.

### Part 3: Feature Selection
1. **Correlation Analysis**: Identified 13 redundant features (r > 0.85) — e.g., Sex_male/Sex_female (perfectly anti-correlated), Fare/Fare_Scaled.
2. **Random Forest Importance**: Top features — Title_Mr (0.088), Sex_female (0.089), Age_Pclass (0.069).
3. **Recursive Feature Elimination (RFE)**: Selected 10 optimal features from 34 candidates.
4. **Final Selection**: 5 non-redundant features combining insights from all methods.

## Key Findings
- **Gender/Title** is the strongest survival predictor — "Mr" title strongly predicts death
- **Home advantage**: Class and fare strongly correlate with survival (first-class passengers survived more)
- **Age matters**: Children had higher survival rates, especially in higher classes
- **Family effect**: Medium-sized families survived more than solo travelers or very large families

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run Scripts
```bash
# Step 1: Clean the data
python scripts/data_cleaning.py

# Step 2: Engineer features
python scripts/feature_engineering.py

# Step 3: Select features
python scripts/feature_selection.py
```

### Run Notebook
```bash
jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb
```

## Requirements
See `requirements.txt` for exact package versions.

"""
Script to generate sample credit data for testing.
Run: python scripts/generate_sample_data.py
"""

import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

# Set seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 1000

print("=" * 50)
print("GENERATING SAMPLE CREDIT DATA")
print("=" * 50)

# Generate sample data
print("\n[1] Generating features...")

data = {
    # Identifiers
    "application_id": [f"APP_{i:06d}" for i in range(n_samples)],
    "customer_id": [f"CUST_{i:05d}" for i in range(n_samples)],
    
    # Demographics
    "age": np.random.randint(21, 70, n_samples),
    "gender": np.random.choice(["M", "F"], n_samples),
    "marital_status": np.random.choice(
        ["Single", "Married", "Divorced", "Widowed"], 
        n_samples, 
        p=[0.3, 0.5, 0.15, 0.05]
    ),
    "dependents": np.random.randint(0, 5, n_samples),
    "education_level": np.random.choice(
        ["High School", "Bachelors", "Masters", "Doctorate"],
        n_samples,
        p=[0.3, 0.45, 0.2, 0.05]
    ),
    "employment_type": np.random.choice(
        ["Salaried", "Self-Employed", "Business", "Other"],
        n_samples,
        p=[0.6, 0.2, 0.15, 0.05]
    ),
    "years_at_current_job": np.random.exponential(5, n_samples).clip(0, 30).round(1),
    
    # Financial
    "annual_income": np.random.lognormal(10.5, 0.5, n_samples).round(2),
    "monthly_expenses": np.random.lognormal(8, 0.5, n_samples).round(2),
    "existing_liabilities": np.random.exponential(20000, n_samples).round(2),
    
    # Credit Bureau
    "credit_score": np.random.normal(680, 80, n_samples).clip(300, 850).astype(int),
    "num_credit_accounts": np.random.poisson(5, n_samples),
    "num_active_accounts": np.random.poisson(3, n_samples),
    "credit_utilization": np.random.beta(2, 5, n_samples).round(3),
    "num_inquiries_6m": np.random.poisson(2, n_samples),
    "num_delinquencies_12m": np.random.poisson(0.5, n_samples),
    
    # Loan Details
    "loan_amount": np.random.lognormal(9, 0.8, n_samples).round(2),
    "loan_term_months": np.random.choice([12, 24, 36, 48, 60], n_samples),
    "interest_rate": np.random.uniform(0.05, 0.25, n_samples).round(4),
    "loan_purpose": np.random.choice(
        ["Home", "Auto", "Education", "Personal", "Debt Consolidation"],
        n_samples,
        p=[0.25, 0.2, 0.1, 0.3, 0.15]
    ),
}

df = pd.DataFrame(data)
print(f"    ✓ Base features generated: {df.shape}")

# Calculate derived features
print("\n[2] Creating derived features...")

df["monthly_income"] = (df["annual_income"] / 12).round(2)
df["debt_to_income_ratio"] = (
    df["existing_liabilities"] / df["annual_income"]
).clip(0, 2).round(4)
df["loan_to_income_ratio"] = (
    df["loan_amount"] / df["annual_income"]
).clip(0, 5).round(4)

print(f"    ✓ Derived features created: monthly_income, debt_to_income_ratio, loan_to_income_ratio")

# Generate target variable (default_flag)
print("\n[3] Generating target variable...")

default_prob = (
    0.05 +  # Base rate ~5%
    0.15 * (df["credit_score"] < 600).astype(float) +
    0.10 * (df["debt_to_income_ratio"] > 0.5).astype(float) +
    0.15 * (df["num_delinquencies_12m"] > 0).astype(float) +
    0.05 * (df["annual_income"] < 40000).astype(float) +
    0.05 * (df["credit_utilization"] > 0.7).astype(float)
).clip(0, 0.9)

df["default_flag"] = (np.random.random(n_samples) < default_prob).astype(int)

print(f"    ✓ Default rate: {df['default_flag'].mean():.2%}")
print(f"    ✓ Defaults: {df['default_flag'].sum()}")
print(f"    ✓ Non-defaults: {(1 - df['default_flag']).sum()}")

# Add some missing values (realistic pattern)
print("\n[4] Adding realistic missing values...")

missing_config = {
    "years_at_current_job": 0.05,   # 5% missing
    "credit_utilization": 0.05,     # 5% missing
    "monthly_expenses": 0.03,       # 3% missing
}

for col, missing_rate in missing_config.items():
    mask = np.random.random(n_samples) < missing_rate
    df.loc[mask, col] = np.nan
    actual_missing = df[col].isnull().sum()
    print(f"    ✓ {col}: {actual_missing} missing ({actual_missing/n_samples:.1%})")

# Add application date
print("\n[5] Adding application dates...")

df["application_date"] = pd.date_range(
    start="2023-01-01", 
    periods=n_samples, 
    freq="4h"
).strftime("%Y-%m-%d")

print(f"    ✓ Date range: {df['application_date'].iloc[0]} to {df['application_date'].iloc[-1]}")

# Save to CSV
print("\n[6] Saving data...")

output_path = Path(PROJECT_ROOT) / "data" / "raw" / "sample_credit_data.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print(f"    ✓ Saved to: {output_path}")

# Print summary
print(f"\n{'=' * 50}")
print(f"DATA GENERATION COMPLETE")
print(f"{'=' * 50}")
print(f"\n  Shape: {df.shape}")
print(f"  Columns ({len(df.columns)}):")

for i, col in enumerate(df.columns, 1):
    dtype = df[col].dtype
    missing = df[col].isnull().sum()
    missing_str = f" ({missing} missing)" if missing > 0 else ""
    print(f"    {i:2d}. {col:<25} {str(dtype):<10}{missing_str}")

print(f"\n  Target Distribution:")
print(f"    0 (Non-default): {(df['default_flag'] == 0).sum():,}")
print(f"    1 (Default):     {(df['default_flag'] == 1).sum():,}")
print(f"    Default Rate:    {df['default_flag'].mean():.2%}")

print(f"\n  Key Statistics:")
print(f"    Mean Credit Score:      {df['credit_score'].mean():.0f}")
print(f"    Mean Annual Income:     ${df['annual_income'].mean():,.0f}")
print(f"    Mean Loan Amount:       ${df['loan_amount'].mean():,.0f}")
print(f"    Mean DTI Ratio:         {df['debt_to_income_ratio'].mean():.2%}")
print(f"    Mean Credit Utilization: {df['credit_utilization'].mean():.2%}")
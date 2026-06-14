# =============================================================================
# PHASE 1: DATA LOADING & PROFILING
# Script: 01_load_and_profile.py
# Purpose: Load the public_transport_delays.csv dataset, inspect structure,
#          and generate a comprehensive data profiling report.
# =============================================================================

import pandas as pd
import numpy as np
import os

print("=== PHASE 1: DATA LOADING & PROFILING ===\n")

# --- 1.1 Load the dataset ----------------------------------------------------
print("Step 1.1: Loading dataset...")

data_file = "../data/public_transport_delays.csv"
if not os.path.exists(data_file):
    print(f"Error: {data_file} not found.")
    exit(1)

# Read the CSV, enforcing types where appropriate
dtype_dict = {
    'trip_id': str,
    'route_id': str
}
df = pd.read_csv(data_file, dtype=dtype_dict, parse_dates=['date'])

print(f"  Loaded {df.shape[0]} rows x {df.shape[1]} columns\n")

# --- 1.2 Inspect structure ---------------------------------------------------
print("Step 1.2: Dataset structure")
print("--- df.info() ---")
df.info()

print("\n--- df.head() ---")
print(df.head())

# --- 1.3 Data profiling report -----------------------------------------------
print("\nStep 1.3: Generating profiling report...\n")

missing_counts = df.isnull().sum()
missing_pct = round(100 * missing_counts / len(df), 2)
missing_df = pd.DataFrame({
    'Column': missing_counts.index,
    'Missing_Count': missing_counts.values,
    'Missing_Percent': missing_pct.values
})

print("  Missing values per column:\n")
print(missing_df.to_string(index=False))

unique_counts = df.nunique()
unique_df = pd.DataFrame({
    'Column': unique_counts.index,
    'Unique_Values': unique_counts.values
})

print("\n  Unique values per column:\n")
print(unique_df.to_string(index=False))

# Date range
print(f"\n  Date range: {df['date'].min()} to {df['date'].max()}\n")

# --- 1.5 Save profiling outputs ----------------------------------------------
print("\nStep 1.5: Saving profiling outputs...")

missing_df['Section'] = "Missing Values"
unique_df['Section'] = "Unique Values"
profile_report = pd.concat([missing_df, unique_df], ignore_index=True)

report_path = "../output/reports/data_profile.csv"
profile_report.to_csv(report_path, index=False)
print(f"  Saved: {report_path}")

rds_equiv_path = "../output/cleaned/raw_loaded.pkl"
df.to_pickle(rds_equiv_path)
print(f"  Saved: {rds_equiv_path}")

print("\n=== PHASE 1 COMPLETE ===")

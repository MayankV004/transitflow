# =============================================================================
# PHASE 2: DATA CLEANING (CRITICAL PHASE)
# Script: 02_data_cleaning.py
# Purpose: Handle missing values, remove duplicates, correct data types,
#          detect and handle outliers, validate logical consistency.
# =============================================================================

import pandas as pd
import numpy as np

print("=== PHASE 2: DATA CLEANING ===\n")

# --- Load raw data from Phase 1 ----------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/raw_loaded.pkl")
except FileNotFoundError:
    print("Error: Could not find raw_loaded.pkl. Run 01_load_and_profile.py first.")
    exit(1)

initial_rows = len(df)
print(f"Loaded {initial_rows} rows x {df.shape[1]} columns\n")

# Initialize cleaning log
cleaning_log = []

def add_log(step, before, after, method):
    cleaning_log.append({
        'Step': step,
        'Records_Before': before,
        'Records_After': after,
        'Records_Changed': before - after,
        'Method': method
    })

add_log("Raw data loaded", initial_rows, initial_rows, "—")

# =============================================================================
# Step 2.1: Handle Missing Values
# =============================================================================
print("Step 2.1: Handling missing values...")

missing_summary = pd.DataFrame({
    'Column': df.columns,
    'Missing_Before': df.isnull().sum()
})

before_rows = len(df)

# --- Drop rows where trip_id is NA (critical key) ---
trip_na_count = df['trip_id'].isnull().sum()
if trip_na_count > 0:
    df = df.dropna(subset=['trip_id'])
    print(f"  Dropped {trip_na_count} rows with missing trip_id")

# --- Drop rows where BOTH delay columns are NA ---
if 'actual_departure_delay_min' in df.columns and 'actual_arrival_delay_min' in df.columns:
    both_na = df['actual_departure_delay_min'].isnull() & df['actual_arrival_delay_min'].isnull()
    both_na_count = both_na.sum()
    if both_na_count > 0:
        df = df[~both_na]
        print(f"  Dropped {both_na_count} rows with both delay columns NA")

# --- Impute numeric weather columns with median ---
numeric_impute_cols = [
    "temperature_C", "humidity_percent", "wind_speed_kmh",
    "precipitation_mm", "event_attendance_est", "traffic_congestion_index"
]

for col in numeric_impute_cols:
    if col in df.columns:
        na_count = df[col].isnull().sum()
        if na_count > 0:
            med_val = df[col].median(skipna=True)
            df[col] = df[col].fillna(med_val)
            print(f"  Imputed {na_count} missing values in '{col}' with median = {med_val:.2f}")

# --- Impute delay columns individually with median ---
for col in ["actual_departure_delay_min", "actual_arrival_delay_min"]:
    if col in df.columns:
        na_count = df[col].isnull().sum()
        if na_count > 0:
            med_val = df[col].median(skipna=True)
            df[col] = df[col].fillna(med_val)
            print(f"  Imputed {na_count} missing values in '{col}' with median = {med_val:.2f}")

# --- Impute categorical columns with mode ---
def get_mode(series):
    return series.mode()[0] if not series.mode().empty else np.nan

cat_impute_cols = [
    "transport_type", "weather_condition", "event_type",
    "season", "route_id", "origin_station", "destination_station"
]

for col in cat_impute_cols:
    if col in df.columns:
        na_count = df[col].isnull().sum()
        if na_count > 0:
            mode_val = get_mode(df[col])
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {na_count} missing values in '{col}' with mode = '{mode_val}'")

# --- Impute binary flags with mode ---
binary_cols = ["holiday", "peak_hour", "delayed"]
for col in binary_cols:
    if col in df.columns:
        na_count = df[col].isnull().sum()
        if na_count > 0:
            mode_val = get_mode(df[col])
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {na_count} missing values in '{col}' with mode = {mode_val}")

# --- Impute weekday with mode ---
if 'weekday' in df.columns:
    na_count = df['weekday'].isnull().sum()
    if na_count > 0:
        mode_val = get_mode(df['weekday'])
        df['weekday'] = df['weekday'].fillna(mode_val)

# --- Impute date and time columns ---
if 'date' in df.columns:
    date_na_count = df['date'].isnull().sum()
    if date_na_count > 0:
        df = df.dropna(subset=['date'])
        print(f"  Dropped {date_na_count} rows with missing date")

for col in ["time", "scheduled_departure", "scheduled_arrival"]:
    if col in df.columns:
        na_count = df[col].isnull().sum()
        if na_count > 0:
            mode_val = get_mode(df[col])
            df[col] = df[col].fillna(mode_val)
            print(f"  Imputed {na_count} missing values in '{col}' with mode")

# Verify no NA remains
remaining_na = df.isnull().sum()
if remaining_na.sum() == 0:
    print("  ✓ All missing values handled — zero NAs remaining.")
else:
    print("  WARNING: Remaining NAs:")
    print(remaining_na[remaining_na > 0])

missing_summary['Missing_After'] = df.isnull().sum().values
missing_summary.to_csv("../output/reports/missing_value_summary.csv", index=False)
print("  Saved: ../output/reports/missing_value_summary.csv")

add_log("Missing values handled", before_rows, len(df), "Median/Mode imputation + Drop")

# =============================================================================
# Step 2.2: Remove Duplicate Records
# =============================================================================
print("\nStep 2.2: Removing duplicates...")
before_rows = len(df)

# Full-row duplicates
full_dups = df.duplicated().sum()
if full_dups > 0:
    df = df.drop_duplicates()
    print(f"  Removed {full_dups} full-row duplicates")

# Logical duplicates: same trip_id appearing more than once
if 'trip_id' in df.columns:
    trip_dups = df.duplicated(subset=['trip_id']).sum()
    if trip_dups > 0:
        df = df.drop_duplicates(subset=['trip_id'], keep='first')
        print(f"  Removed {trip_dups} duplicate trip_id entries (kept first occurrence)")
    else:
        print("  No duplicate trip_ids found.")
        trip_dups = 0
else:
    trip_dups = 0

print(f"  Duplicates check: {full_dups} full-row, {trip_dups} trip_id duplicates")
add_log("Duplicates removed", before_rows, len(df), "drop_duplicates + first occurrence")

# =============================================================================
# Step 2.3: Validate & Correct Data Types
# =============================================================================
print("\nStep 2.3: Validating and correcting data types...")

# Ensure date column is datetime type
if 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])

# Time formatting -> string for simplicity or datetime time objects
time_cols = ["time", "scheduled_departure", "scheduled_arrival"]
for col in time_cols:
    if col in df.columns:
        df[col] = pd.to_timedelta(df[col].astype(str).str.strip(), errors='coerce') 

# Factor conversions - equivalent: categories in pandas
cat_cols = ["transport_type", "weather_condition", "event_type", "season", "delayed"]
for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].astype('category')

print("  ✓ Data types corrected to numeric/datetime/timedelta/category where appropriate.")

# =============================================================================
# Step 2.4: Outlier Detection and Handling
# =============================================================================
print("\nStep 2.4: Outlier detection and handling...")
before_rows = len(df)
outlier_log = []

# Simple IQR based capping for numerical columns used in previous imputation
for col in numeric_impute_cols + ["actual_departure_delay_min", "actual_arrival_delay_min"]:
    if col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Identify outliers
        outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        num_outliers = outliers.sum()
        
        if num_outliers > 0:
            df.loc[df[col] < lower_bound, col] = lower_bound
            df.loc[df[col] > upper_bound, col] = upper_bound
            outlier_log.append({
                'Column': col,
                'Outliers_Capped': num_outliers,
                'Lower_Bound': lower_bound,
                'Upper_Bound': upper_bound
            })
            print(f"  Capped {num_outliers} outliers in '{col}'")

pd.DataFrame(outlier_log).to_csv("../output/reports/outlier_detection_log.csv", index=False)
print("  Saved: ../output/reports/outlier_detection_log.csv")
add_log("Outliers capped", before_rows, len(df), "IQR capping")

# =============================================================================
# Step 2.5: Logical Consistency Validation
# =============================================================================
print("\nStep 2.5: Logical consistency validation...")
before_rows = len(df)

# Check route id format if applicable, ensure no negative speeds/weather metrics
numeric_positive_cols = ["humidity_percent", "wind_speed_kmh", "precipitation_mm", "event_attendance_est"]
for col in numeric_positive_cols:
    if col in df.columns:
        neg_mask = df[col] < 0
        neg_count = neg_mask.sum()
        if neg_count > 0:
            df.loc[neg_mask, col] = 0
            print(f"  Corrected {neg_count} negative values in {col} to 0")

add_log("Logical checks", before_rows, len(df), "Negative to zero")

# =============================================================================
# Summary and Save
# =============================================================================
print("\nStep 2.6: Saving cleaned data...")

# Save log
pd.DataFrame(cleaning_log).to_csv("../output/reports/cleaning_log.csv", index=False)
print("  Saved: ../output/reports/cleaning_log.csv")

# Save cleaned output
df.to_csv("../output/cleaned/transport_delays_cleaned.csv", index=False)
df.to_pickle("../output/cleaned/transport_delays_cleaned.pkl")
print("  Saved: ../output/cleaned/transport_delays_cleaned.csv")
print("  Saved: ../output/cleaned/transport_delays_cleaned.pkl")

print(f"\nCleaning complete. Final dataset size: {len(df)} rows x {df.shape[1]} columns")
print("=== PHASE 2 COMPLETE ===\n")

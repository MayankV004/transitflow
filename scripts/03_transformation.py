# =============================================================================
# PHASE 3: FEATURE ENGINEERING & TRANSFORMATION
# Script: 03_transformation.py
# Purpose: Create derived features, normalize data, one-hot encode categoricals,
#          and prepare final analysis-ready dataset.
# =============================================================================

import pandas as pd
import numpy as np

print("=== PHASE 3: FEATURE ENGINEERING & TRANSFORMATION ===\n")

# --- Load cleaned data from Phase 2 -------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_cleaned.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_cleaned.pkl. Run 02_data_cleaning.py first.")
    exit(1)

initial_cols = df.shape[1]
print(f"Loaded cleaned data: {len(df)} rows x {initial_cols} columns\n")

# =============================================================================
# Step 3.1: Temporal Feature Engineering
# =============================================================================
print("Step 3.1: Temporal Feature Engineering...")

if 'date' in df.columns:
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.day_name()
    df['is_weekend'] = df['date'].dt.dayofweek >= 5

if 'scheduled_departure' in df.columns:
    df['hour_of_day'] = df['scheduled_departure'].dt.components.hours
    
    conditions = [
        (df['hour_of_day'] >= 6) & (df['hour_of_day'] < 12),
        (df['hour_of_day'] >= 12) & (df['hour_of_day'] < 18),
        (df['hour_of_day'] >= 18) & (df['hour_of_day'] < 24)
    ]
    choices = ['Morning', 'Afternoon', 'Evening']
    df['time_block'] = np.select(conditions, choices, default='Night')
    
    print("  Created time_block variable.")

# =============================================================================
# Step 3.2: Domain-Specific Features
# =============================================================================
print("\nStep 3.2: Domain-Specific Features...")

if 'actual_departure_delay_min' in df.columns and 'actual_arrival_delay_min' in df.columns:
    df['total_delay_min'] = df['actual_departure_delay_min'] + df['actual_arrival_delay_min']
    print("  Created 'total_delay_min'")

if 'precipitation_mm' in df.columns and 'wind_speed_kmh' in df.columns:
    df['extreme_weather'] = ((df['precipitation_mm'] > 50) | (df['wind_speed_kmh'] > 80)).astype(int)
    print("  Created 'extreme_weather' binary flag")

if 'event_attendance_est' in df.columns:
    attendance_thresh = df['event_attendance_est'].quantile(0.90)
    df['high_attendance_event'] = (df['event_attendance_est'] > attendance_thresh).astype(int)
    print("  Created 'high_attendance_event' binary flag")

# =============================================================================
# Step 3.3: Encoding
# =============================================================================
print("\nStep 3.3: Categorical Encoding...")

cat_to_encode = ['transport_type', 'weather_condition', 'event_type', 'season', 'time_block', 'day_of_week']
encoded_dfs = []
for col in cat_to_encode:
    if col in df.columns:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
        encoded_dfs.append(dummies)
        print(f"  One-hot encoded '{col}'")

if encoded_dfs:
    df = pd.concat([df] + encoded_dfs, axis=1)

if 'delayed' in df.columns:
    if df['delayed'].dtype.name == 'category' or df['delayed'].dtype == object:
        df['delayed'] = df['delayed'].astype(str).str.lower().map({'true': 1, 'false': 0, '1': 1, '0': 0, 'yes': 1, 'no': 0})
        df['delayed'] = df['delayed'].fillna(0).astype(int)

# =============================================================================
# Step 3.4: Scaling / Normalization
# =============================================================================
print("\nStep 3.4: Scaling / Normalization...")

from sklearn.preprocessing import StandardScaler

scale_cols = [
    'temperature_C', 'humidity_percent', 'wind_speed_kmh', 'precipitation_mm',
    'traffic_congestion_index', 'event_attendance_est'
]

scaler = StandardScaler()
scale_cols_present = [col for col in scale_cols if col in df.columns]

if scale_cols_present:
    scaled_data = scaler.fit_transform(df[scale_cols_present])
    scaled_df = pd.DataFrame(scaled_data, columns=[f"{col}_scaled" for col in scale_cols_present], index=df.index)
    df = pd.concat([df, scaled_df], axis=1)
    print(f"  Scaled numeric features: {', '.join(scale_cols_present)}")
    
    scaling_params = pd.DataFrame({
        'Feature': scale_cols_present,
        'Mean': scaler.mean_,
        'Std': scaler.scale_
    })
    scaling_params.to_csv("../output/reports/scaling_parameters.csv", index=False)
    print("  Saved: ../output/reports/scaling_parameters.csv")

# =============================================================================
# Summary and Save
# =============================================================================
print("\nStep 3.5: Saving transformed data...")

df.to_csv("../output/cleaned/transport_delays_transformed.csv", index=False)
df.to_pickle("../output/cleaned/transport_delays_transformed.pkl")
print("  Saved: ../output/cleaned/transport_delays_transformed.csv")
print("  Saved: ../output/cleaned/transport_delays_transformed.pkl")

new_cols = df.shape[1] - initial_cols
print(f"\nTransformation complete. Generated {new_cols} new features.")
print(f"Final dataset size: {len(df)} rows x {df.shape[1]} columns")
print("=== PHASE 3 COMPLETE ===\n")

# =============================================================================
# PHASE 10: VISUALIZATION, POWER BI DATA EXPORTS & REPORTING
# Script: 10_reporting.py
# Purpose: Prepare Power BI data exports, create a combined Python dashboard,
#          and generate a final project summary.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=== PHASE 10: VISUALIZATION, POWER BI EXPORTS & REPORTING ===\n")

# --- Load data ----------------------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl.")
    exit(1)

if 'delayed' in df.columns:
    df['delayed_num'] = pd.to_numeric(df['delayed'], errors='coerce').fillna(0)
else:
    df['delayed_num'] = 0

print(f"Loaded: {len(df)} rows x {df.shape[1]} columns\n")

# =============================================================================
# Step 10.1: Prepare Power BI Data Exports
# =============================================================================
print("Step 10.1: Preparing Power BI data exports...")

# --- 1. Overall Summary (KPIs) ---
kpi_summary = pd.DataFrame({
    'Metric': [
        "Total Trips", "Delayed Trips", "On-Time Trips", "Delay Rate (%)", 
        "Avg Arrival Delay (min)", "Avg Departure Delay (min)", "Max Arrival Delay (min)",
        "Unique Stations", "Unique Routes", "Date Range Start", "Date Range End"
    ],
    'Value': [
        len(df),
        df['delayed_num'].sum(),
        (df['delayed_num'] == 0).sum(),
        round(df['delayed_num'].mean() * 100, 2),
        round(df['actual_arrival_delay_min'].mean(), 2) if 'actual_arrival_delay_min' in df.columns else 0,
        round(df['actual_departure_delay_min'].mean(), 2) if 'actual_departure_delay_min' in df.columns else 0,
        df['actual_arrival_delay_min'].max() if 'actual_arrival_delay_min' in df.columns else 0,
        pd.concat([df['origin_station'] if 'origin_station' in df.columns else pd.Series(), df['destination_station'] if 'destination_station' in df.columns else pd.Series()]).nunique(),
        df['route_id'].nunique() if 'route_id' in df.columns else 0,
        str(df['date'].min()) if 'date' in df.columns else "N/A",
        str(df['date'].max()) if 'date' in df.columns else "N/A"
    ]
})
kpi_summary.to_csv("../output/reports/powerbi_overall_summary.csv", index=False)
print("  Saved: powerbi_overall_summary.csv")

# --- 2. Station Rankings ---
if 'origin_station' in df.columns:
    station_rankings = df.groupby('origin_station').agg(
        total_trips=('origin_station', 'size'),
        avg_delay=('actual_arrival_delay_min', 'mean'),
        delay_rate=('delayed_num', lambda x: round(x.mean() * 100, 2))
    ).reset_index().sort_values('avg_delay', ascending=False)
    station_rankings['rank'] = range(1, len(station_rankings) + 1)
    station_rankings.to_csv("../output/reports/powerbi_station_rankings.csv", index=False)
    print("  Saved: powerbi_station_rankings.csv")

# --- 3. Hourly Patterns ---
if 'hour_of_day' in df.columns:
    df['day_type'] = np.where(df['is_weekend'] if 'is_weekend' in df.columns else False, 'Weekend', 'Weekday')
    hourly_patterns = df.groupby(['hour_of_day', 'day_type']).agg(
        avg_delay=('actual_arrival_delay_min', 'mean'),
        delay_count=('delayed_num', 'sum'),
        total_trips=('hour_of_day', 'size'),
        delay_rate=('delayed_num', lambda x: round(x.mean() * 100, 2))
    ).reset_index()
    hourly_patterns.to_csv("../output/reports/powerbi_hourly_patterns.csv", index=False)
    print("  Saved: powerbi_hourly_patterns.csv")

# --- 4. Cluster Summary ---
try:
    cluster_profiles = pd.read_csv("../output/reports/cluster_profiles.csv")
    cluster_profiles.to_csv("../output/reports/powerbi_cluster_summary.csv", index=False)
    print("  Saved: powerbi_cluster_summary.csv")
except FileNotFoundError:
    print("  Cluster profiles not available yet — skipping.")

# --- 5. Weather Impact ---
weather_cols = [c for c in df.columns if c.startswith('weather_condition')]
if weather_cols:
    # Inverse get_dummies roughly or just use the columns
    print("  Skipping raw weather impact mapping (requires non-encoded column). Using numeric flags internally.")

# --- 6. Model Comparison ---
try:
    model_comp = pd.read_csv("../output/reports/model_comparison.csv")
    model_comp.to_csv("../output/reports/powerbi_model_comparison.csv", index=False)
    print("  Saved: powerbi_model_comparison.csv")
except FileNotFoundError:
    print("  Model comparison not available yet — skipping.")

# --- 7. Full Transformed Dataset for Power BI Slicing ---
powerbi_cols = [c for c in df.columns if not c.endswith('_scaled') and not c.startswith('PC')]
powerbi_full = df[powerbi_cols]
powerbi_full.to_csv("../output/reports/powerbi_transformed_full.csv", index=False)
print("  Saved: powerbi_transformed_full.csv")

# =============================================================================
# Step 10.2: Create Python Combined Dashboard Plot (2x2)
# =============================================================================
print("\nStep 10.2: Creating combined Python dashboard...")
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Public Transport Delay Analysis - Dashboard", fontsize=18)

# Top-left: Delay distribution histogram
if 'actual_arrival_delay_min' in df.columns:
    sns.histplot(df['actual_arrival_delay_min'].dropna(), bins=40, color="steelblue", ax=ax1, kde=False)
    ax1.set_title("Delay Distribution")
    ax1.set_xlabel("Arrival Delay (min)")
    ax1.set_ylabel("Count")

# Top-right: Peak vs Off-Peak average delay
if 'peak_hour' in df.columns:
    df['peak_label'] = np.where(df['peak_hour'] == 1, 'Peak', 'Off-Peak')
    peak_df = df.groupby('peak_label')['actual_arrival_delay_min'].mean().reset_index()
    sns.barplot(data=peak_df, x='peak_label', y='actual_arrival_delay_min', ax=ax2, palette={"Off-Peak": "lightgreen", "Peak": "tomato"})
    ax2.set_title("Peak vs Off-Peak Delay")
    ax2.set_xlabel("")
    ax2.set_ylabel("Avg Delay (min)")
    for i, v in enumerate(peak_df['actual_arrival_delay_min']):
        ax2.text(i, v, f'{v:.1f}', ha='center', va='bottom')

# Bottom-left: Top 10 delayed origin stations
if 'origin_station' in df.columns:
    top_stations = df.groupby('origin_station')['actual_arrival_delay_min'].mean().reset_index()
    top_stations = top_stations.sort_values('actual_arrival_delay_min', ascending=False).head(10)
    sns.barplot(data=top_stations, y='origin_station', x='actual_arrival_delay_min', ax=ax3, palette='Reds_r')
    ax3.set_title("Top 10 Delayed Stations")
    ax3.set_ylabel("")
    ax3.set_xlabel("Avg Delay (min)")

# Bottom-right: Hourly delay pattern
if 'hour_of_day' in df.columns:
    hourly_line = df.groupby('hour_of_day')['actual_arrival_delay_min'].mean().reset_index()
    ax4.plot(hourly_line['hour_of_day'], hourly_line['actual_arrival_delay_min'], marker='o', color='steelblue', linewidth=2)
    ax4.set_title("Hourly Delay Pattern")
    ax4.set_xlabel("Hour")
    ax4.set_ylabel("Avg Delay (min)")
    ax4.set_xticks(range(0, 24, 2))

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig("../output/plots/comprehensive_delay_dashboard.png", dpi=300)
plt.close(fig)
print("  Saved: output/plots/comprehensive_delay_dashboard.png")

# =============================================================================
# Step 10.3: Generate Final Project Summary
# =============================================================================
print("\nStep 10.3: Generating project summary...")

outputs = []
for root, dirs, set_files in os.walk("../output"):
    for file in set_files:
        rel_path = os.path.relpath(os.path.join(root, file), "../output")
        folder = rel_path.split(os.sep)[0]
        cat_name = "Other"
        if folder == "cleaned": cat_name = "Cleaned Data"
        elif folder == "plots": cat_name = "Plots"
        elif folder == "models": cat_name = "Models"
        elif folder == "reports": cat_name = "Reports"
        outputs.append({'Category': cat_name, 'File': rel_path})

output_manifest = pd.DataFrame(outputs)
output_manifest.to_csv("../output/reports/output_manifest.csv", index=False)
print("  Saved: output/reports/output_manifest.csv")

print("\n  Output file manifest:")
for cat_name in output_manifest['Category'].unique():
    print(f"\n  [{cat_name}]")
    files = output_manifest[output_manifest['Category'] == cat_name]['File']
    for f in files:
        print(f"    - {f}")

print(f"\n  Total output files: {len(output_manifest)}")

print("\n  === PROJECT SUMMARY STATISTICS ===")
print(f"  Total records: {len(df)}")
print(f"  Features: {df.shape[1]}")
if 'date' in df.columns:
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
print(f"  Delay rate: {df['delayed_num'].mean() * 100:.1f}%")
if 'actual_arrival_delay_min' in df.columns:
    print(f"  Avg arrival delay: {df['actual_arrival_delay_min'].mean():.2f} min")

print("\n=== PHASE 10 COMPLETE ===")
print("\n====================================")
print("  ALL PHASES COMPLETE!")
print("  Review outputs in the output/ folder.")
print("====================================\n")

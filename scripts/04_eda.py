# =============================================================================
# PHASE 4: EXPLORATORY DATA ANALYSIS (EDA)
# Script: 04_eda.py
# Purpose: Generate comprehensive visualizations covering delay distributions,
#          temporal patterns, weather/event impact, station/route analysis,
#          correlation analysis, and target variable analysis.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=== PHASE 4: EXPLORATORY DATA ANALYSIS ===\n")

# --- Load transformed data ----------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl. Run 03_transformation.py first.")
    exit(1)

print(f"Loaded transformed data: {len(df)} rows x {df.shape[1]} columns\n")

# Ensure delayed is treated as numeric
if 'delayed' in df.columns:
    df['delayed_num'] = pd.to_numeric(df['delayed'], errors='coerce')

def save_plot(fig, filename):
    filepath = os.path.join("../output/plots", filename)
    fig.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: output/plots/{filename}")

# =============================================================================
# Step 4.1: Delay Distribution Analysis
# =============================================================================
print("Step 4.1: Delay distribution analysis...")

if 'actual_arrival_delay_min' in df.columns:
    fig1, ax1 = plt.subplots(figsize=(10, 7))
    sns.histplot(df['actual_arrival_delay_min'], bins=50, color="steelblue", kde=False, ax=ax1)
    mean_val = df['actual_arrival_delay_min'].mean()
    median_val = df['actual_arrival_delay_min'].median()
    ax1.axvline(mean_val, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_val:.2f}')
    ax1.axvline(median_val, color='orange', linestyle='dashed', linewidth=2, label=f'Median: {median_val:.2f}')
    ax1.set_title("Distribution of Arrival Delay (minutes)", fontsize=14)
    ax1.set_xlabel("Arrival Delay (min)")
    ax1.set_ylabel("Frequency")
    ax1.legend()
    save_plot(fig1, "04_1_arrival_delay_hist.png")

# =============================================================================
# Step 4.2: Correlation Analysis (Numeric Features)
# =============================================================================
print("Step 4.2: Correlation analysis...")
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 1:
    corr_matrix = df[numeric_cols].corr()
    fig2, ax2 = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', ax=ax2, vmin=-1, vmax=1)
    ax2.set_title("Correlation Matrix of Numeric Features", fontsize=16)
    save_plot(fig2, "04_2_correlation_heatmap.png")

print("=== PHASE 4 COMPLETE ===\n")
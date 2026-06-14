# =============================================================================
# PHASE 5: DIMENSIONALITY REDUCTION (PCA)
# Script: 05_pca.py
# Purpose: Perform PCA on numeric features, determine optimal components,
#          generate scree/biplot visualizations, and save results.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
import pickle

print("=== PHASE 5: DIMENSIONALITY REDUCTION (PCA) ===\n")

# --- Load transformed data ----------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl. Run 03_transformation.py first.")
    exit(1)

print(f"Loaded: {len(df)} rows x {df.shape[1]} columns\n")

# =============================================================================
# Step 5.1: Select Features for PCA
# =============================================================================
print("Step 5.1: Selecting numeric features for PCA...")

pca_features = [
  "actual_departure_delay_min", "actual_arrival_delay_min",
  "temperature_C", "humidity_percent", "wind_speed_kmh", "precipitation_mm",
  "event_attendance_est", "traffic_congestion_index"
]
pca_features = [f for f in pca_features if f in df.columns]

print(f"  Selected {len(pca_features)} features: {', '.join(pca_features)}")

pca_data = df[pca_features].dropna()
pca_indices = pca_data.index

# Standardize
scaler = StandardScaler()
scaled_pca_data = scaler.fit_transform(pca_data)

# =============================================================================
# Step 5.2: Fit PCA
# =============================================================================
print("\nStep 5.2: Fitting PCA Model...")

pca = PCA()
pca.fit(scaled_pca_data)

explained_variance = pca.explained_variance_ratio_ * 100
cumulative_variance = np.cumsum(explained_variance)

print("  Cumulative Explained Variance:")
for i, var in enumerate(cumulative_variance):
    print(f"  PC{i+1}: {var:.2f}%")

# Keep components that explain > 80% of variance
n_components = np.argmax(cumulative_variance >= 80) + 1
print(f"\n  Components retained to explain > 80% variance: {n_components}")

pca_optimal = PCA(n_components=n_components)
principal_components = pca_optimal.fit_transform(scaled_pca_data)
pc_df = pd.DataFrame(data=principal_components, columns=[f'PC{i+1}' for i in range(n_components)], index=pca_indices)

# Merge back with original
df = df.join(pc_df)

# =============================================================================
# Step 5.3: Visualizations
# =============================================================================
print("\nStep 5.3: Visualizations...")

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='--')
ax.set_title('Scree Plot')
ax.set_xlabel('Principal Component')
ax.set_ylabel('Variance Explained (%)')
fig.savefig("../output/plots/05_pca_scree_plot.png")
plt.close(fig)

# =============================================================================
# Step 5.4: Save Results
# =============================================================================
print("\nStep 5.4: Saving results...")
df.to_pickle("../output/cleaned/pca_transformed_data.pkl")
with open("../output/models/pca_model.pkl", "wb") as f:
    pickle.dump(pca_optimal, f)

print("=== PHASE 5 COMPLETE ===\n")

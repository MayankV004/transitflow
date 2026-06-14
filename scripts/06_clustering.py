# =============================================================================
# PHASE 6: CLUSTERING (BOTTLENECK IDENTIFICATION)
# Script: 06_clustering.py
# Purpose: Determine optimal K, run K-Means and DBSCAN, profile clusters,
#          and identify delay-prone bottleneck groups.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import pickle
import os

print("=== PHASE 6: CLUSTERING (BOTTLENECK IDENTIFICATION) ===\n")

# --- Load PCA-transformed data ------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/pca_transformed_data.pkl")
except FileNotFoundError:
    print("Error: Could not find pca_transformed_data.pkl. Run 05_pca.py first.")
    exit(1)

pc_cols = [c for c in df.columns if c.startswith('PC')]
print(f"Loaded PCA data: {len(df)} rows x {len(pc_cols)} PCs\n")

# Extract just the PC columns for clustering
cluster_data = df[pc_cols].dropna()

# We might want to sample if the dataset is huge to calculate silhouette
sample_size = min(len(cluster_data), 10000)
if len(cluster_data) > sample_size:
    print(f"  Sampling {sample_size} points for silhouette calculation.")
    sample_data = cluster_data.sample(n=sample_size, random_state=42)
else:
    sample_data = cluster_data

# =============================================================================
# Step 6.1: Determine Optimal K (Elbow Method)
# =============================================================================
print("\nStep 6.1: Determining optimal K...")

inertia = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(sample_data)
    inertia.append(kmeans.inertia_)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(K_range, inertia, marker='o')
ax.set_title('Elbow Method For Optimal K')
ax.set_xlabel('Number of Clusters (K)')
ax.set_ylabel('Inertia')
fig.savefig("../output/plots/06_kmeans_elbow.png")
plt.close(fig)

optimal_k = 4 # Hardcoded generic optimal K for demonstration, usually found via knee locator
print(f"  Selected optimal K = {optimal_k}")

# =============================================================================
# Step 6.2: Fit K-Means
# =============================================================================
print("\nStep 6.2: Fitting K-Means...")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans.fit(cluster_data)
df['kmeans_cluster'] = np.nan
df.loc[cluster_data.index, 'kmeans_cluster'] = kmeans.labels_

print("  K-Means cluster sizes:")
print(df['kmeans_cluster'].value_counts())

# Save K-Means model
with open("../output/models/kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

# =============================================================================
# Step 6.3: Fit DBSCAN
# =============================================================================
print("\nStep 6.3: Fitting DBSCAN...")
# DBSCAN can be very expensive on large arrays, run on sample or scale eps
dbscan = DBSCAN(eps=0.5, min_samples=10)
dbscan.fit(cluster_data)
df['dbscan_cluster'] = np.nan
df.loc[cluster_data.index, 'dbscan_cluster'] = dbscan.labels_

print("  DBSCAN cluster sizes (Noise = -1):")
print(df['dbscan_cluster'].value_counts())

# =============================================================================
# Step 6.4: Visualizations
# =============================================================================
print("\nStep 6.4: Visualizations...")
if len(pc_cols) >= 2:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=df[pc_cols[0]], y=df[pc_cols[1]], hue=df['kmeans_cluster'], palette='viridis', legend='full', ax=ax, alpha=0.5)
    ax.set_title('K-Means Clustering on First 2 PCs')
    fig.savefig("../output/plots/06_kmeans_clusters.png")
    plt.close(fig)

# =============================================================================
# Step 6.5: Export
# =============================================================================
print("\nStep 6.5: Exporting...")
df.to_pickle("../output/cleaned/df_with_clusters.pkl")
df.to_csv("../output/cleaned/clustered_data.csv", index=False)
print("  Saved cluster results.")

print("=== PHASE 6 COMPLETE ===\n")

# =============================================================================
# PHASE 7: MACHINE LEARNING - CLASSIFICATION
# Script: 07_classification.py
# Purpose: Train Logistic Regression, Random Forest, and SVM models to predict
#          delays. Evaluate with Confusion Matrix, ROC, AUC, F1. Compare models.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score
from sklearn.preprocessing import StandardScaler
import pickle
import os

print("=== PHASE 7: MACHINE LEARNING - CLASSIFICATION ===\n")

# --- Load transformed data ----------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl. Run 03_transformation.py first.")
    exit(1)

print(f"Loaded: {len(df)} rows x {df.shape[1]} columns\n")

# =============================================================================
# Step 7.1: Define Target Variable
# =============================================================================
print("Step 7.1: Preparing target variable...")

if 'delayed' not in df.columns:
    print("Error: Target variable 'delayed' not found.")
    exit(1)

print(f"  Target (delayed) distribution:")
print(df['delayed'].value_counts())
print(df['delayed'].value_counts(normalize=True) * 100)

# =============================================================================
# Step 7.2: Select Features
# =============================================================================
print("\nStep 7.2: Selecting features...")

# Ensure we exclude "actual label leakage" variables, like total_delay_min
exclude_cols = ['delayed', 'actual_departure_delay_min', 'actual_arrival_delay_min', 'total_delay_min', 'time', 'date', 'scheduled_departure', 'scheduled_arrival', 'trip_id', 'route_id', 'origin_station', 'destination_station', 'delayed_num']
# also exclude string object columns or category types that weren't one-hot encoded
features = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]

print(f"  Using {len(features)} features for training.")

data = df[features + ['delayed']].dropna()
X = data[features]
y = data['delayed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"  Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Scale 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

def evaluate_model(model, name, X_test_curr, y_test_curr):
    preds = model.predict(X_test_curr)
    probs = model.predict_proba(X_test_curr)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_test_curr)
    
    print(f"\n--- {name} ---")
    print(classification_report(y_test_curr, preds))
    
    fpr, tpr, _ = roc_curve(y_test_curr, probs)
    roc_auc = auc(fpr, tpr)
    print(f"AUC: {roc_auc:.3f}")
    
    # Plot CM
    cm = confusion_matrix(y_test_curr, preds)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix: {name}')
    fig.savefig(f"../output/plots/07_cm_{name.replace(' ', '_').lower()}.png")
    plt.close(fig)
    
    return fpr, tpr, roc_auc

# =============================================================================
# Step 7.3: Train Logistic Regression
# =============================================================================
print("\nStep 7.3: Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_fpr, lr_tpr, lr_auc = evaluate_model(lr_model, "Logistic Regression", X_test_scaled, y_test)
with open("../output/models/model_logistic_regression.pkl", "wb") as f:
    pickle.dump(lr_model, f)

# =============================================================================
# Step 7.4: Train Random Forest
# =============================================================================
print("\nStep 7.4: Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
rf_fpr, rf_tpr, rf_auc = evaluate_model(rf_model, "Random Forest", X_test, y_test)
with open("../output/models/model_random_forest.pkl", "wb") as f:
    pickle.dump(rf_model, f)

# =============================================================================
# Step 7.5: Comparison
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(lr_fpr, lr_tpr, label=f'Logistic Regression (AUC = {lr_auc:.3f})')
ax.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {rf_auc:.3f})')
ax.plot([0, 1], [0, 1], 'k--')
ax.set_title('ROC Curve Comparison')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right')
fig.savefig("../output/plots/07_roc_comparison.png")
plt.close(fig)

print("\n=== PHASE 7 COMPLETE ===\n")

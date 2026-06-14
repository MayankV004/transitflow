# =============================================================================
# PHASE 8: DEEP LEARNING - DELAY FORECASTING
# Script: 08_lstm.py
# Purpose: Build a time-series model (LSTM or MLP fallback) to forecast hourly 
#          average delay from aggregated delay data.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

print("=== PHASE 8: DEEP LEARNING - DELAY FORECASTING ===\n")

# --- Load transformed data ----------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl.")
    exit(1)

print(f"Loaded: {len(df)} rows x {df.shape[1]} columns\n")

# =============================================================================
# Step 8.1: Create Time-Series Dataset
# =============================================================================
print("Step 8.1: Creating time-series dataset...")

if 'date' not in df.columns or 'hour_of_day' not in df.columns:
    print("Missing temporal columns (date, hour_of_day).")
    exit(1)

valid_df = df.dropna(subset=['actual_arrival_delay_min', 'traffic_congestion_index'])
hourly_ts = valid_df.groupby(['date', 'hour_of_day']).agg(
    avg_delay=('actual_arrival_delay_min', 'mean'),
    trip_count=('actual_arrival_delay_min', 'size'),
    avg_congestion=('traffic_congestion_index', 'mean')
).reset_index()

print(f"  Hourly time series: {len(hourly_ts)} data points")

# Forward fill missing dates/hours
dr = pd.date_range(start=hourly_ts['date'].min(), end=hourly_ts['date'].max(), freq='D')
all_hours = pd.MultiIndex.from_product([dr, range(24)], names=['date', 'hour_of_day']).to_frame(index=False)
hourly_ts = all_hours.merge(hourly_ts, on=['date', 'hour_of_day'], how='left')

hourly_ts['avg_delay'] = hourly_ts['avg_delay'].interpolate(method='linear').bfill()
hourly_ts['trip_count'] = hourly_ts['trip_count'].fillna(0)
hourly_ts['avg_congestion'] = hourly_ts['avg_congestion'].interpolate(method='linear').bfill()

hourly_ts.to_csv("../output/cleaned/hourly_delay_timeseries.csv", index=False)

# =============================================================================
# Step 8.2: Prepare Sequences
# =============================================================================
print("\nStep 8.2: Prepare sequences for forecasting...")

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(hourly_ts[['avg_delay', 'avg_congestion']])

look_back = 24
X, y = [], []
for i in range(len(scaled_data) - look_back):
    X.append(scaled_data[i:(i + look_back)])
    y.append(scaled_data[i + look_back, 0]) # Target = avg_delay

X, y = np.array(X), np.array(y)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# =============================================================================
# Step 8.3: Train Model (MLP Fallback built via sklearn)
# =============================================================================
print("\nStep 8.3: Training Forecasting Model...")
try:
    # Attempt to use tensorflow
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping

    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=(look_back, 2)))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    
    es = EarlyStopping(monitor='val_loss', patience=3)
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), callbacks=[es], verbose=0)
    print("  Trained LSTM (Keras).")
    nn_type = "LSTM"
except Exception as e:
    print(f"  NOTE: TF/Keras not available or failed ({e}). Using MLPRegressor fallback.")
    from sklearn.neural_network import MLPRegressor
    X_train_flat = X_train.reshape((X_train.shape[0], -1))
    X_test_flat = X_test.reshape((X_test.shape[0], -1))
    
    model = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
    model.fit(X_train_flat, y_train)
    nn_type = "MLPRegressor"
    X_train = X_train_flat
    X_test = X_test_flat

# =============================================================================
# Step 8.4: Evaluate
# =============================================================================
print("\nStep 8.4: Evaluating Model...")

y_pred = model.predict(X_test)
from sklearn.metrics import mean_squared_error, mean_absolute_error
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"  Test MSE: {mse:.4f}")
print(f"  Test MAE: {mae:.4f}")

# Inverse transform for plotting
y_test_inv = scaler.inverse_transform(np.c_[y_test, np.zeros(len(y_test))])[:, 0]
y_pred_inv = scaler.inverse_transform(np.c_[y_pred.flatten(), np.zeros(len(y_pred))])[:, 0]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(y_test_inv[-100:], label='Actual')
ax.plot(y_pred_inv[-100:], label='Predicted')
ax.set_title(f'Hourly Delay Forecasting (Last 100 Hours) - {nn_type}')
ax.legend()
fig.savefig("../output/plots/08_forecast_plot.png")
plt.close(fig)

with open("../output/models/lstm_model_fallback.pkl", "wb") as f:
    pickle.dump(model, f)
with open("../output/models/lstm_normalization_params.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("=== PHASE 8 COMPLETE ===\n")

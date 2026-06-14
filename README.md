# TransitFlow: Public Transport Delay Analysis and Forecasting

A complete data science and machine learning pipeline for analyzing, modeling, and forecasting public transport delays.

This project covers the full lifecycle:
- Data loading and profiling
- Cleaning and quality control
- Feature engineering and transformation
- Exploratory analysis and visualization
- PCA dimensionality reduction
- Clustering for bottleneck patterns
- Classification for delay prediction
- Time-series forecasting (LSTM with MLP fallback)
- Network-based delay propagation analysis
- Reporting and Power BI export datasets

## 1) Project Objectives

- Build a reliable analytics pipeline for transport delay data.
- Identify key temporal, weather, and operational factors linked to delays.
- Predict whether a trip will be delayed using supervised models.
- Forecast short-term delay trends using sequential time-series modeling.
- Detect bottleneck clusters and delay propagation hubs in the network.
- Produce reusable outputs for dashboards and stakeholder reporting.

## 2) Tech Stack

### Core language
- Python 3.x

### Data and numerical computing
- pandas
- numpy

### Visualization
- matplotlib
- seaborn
- plotly

### Machine learning and statistics
- scikit-learn
- statsmodels

### Network analysis
- networkx

### Deep learning
- TensorFlow/Keras 

## 3) Repository Structure

- data/: raw input dataset
- scripts/: phase-wise pipeline scripts and orchestrator
- output/cleaned/: cleaned and transformed datasets
- output/models/: trained model artifacts
- output/plots/: generated static and interactive visualizations
- output/reports/: profiling, quality, and BI-ready report files
- docs/: project documentation

## 4) Pipeline Overview

The project is organized into 10 sequential phases:

1. 01_load_and_profile.py
2. 02_data_cleaning.py
3. 03_transformation.py
4. 04_eda.py
5. 05_pca.py
6. 06_clustering.py
7. 07_classification.py
8. 08_lstm.py
9. 09_propagation.py
10. 10_reporting.py

You can run all phases in order using run_all.py.

## 5) Setup and How to Run

## Prerequisites
- Python 3.9+ recommended
- pip

## Option A: Run everything (recommended)

From project root:

```bash
cd scripts
pip install -r requirements.txt
python run_all.py
```

## Option B: Run phase by phase

```bash
cd scripts
python 01_load_and_profile.py
python 02_data_cleaning.py
python 03_transformation.py
python 04_eda.py
python 05_pca.py
python 06_clustering.py
python 07_classification.py
python 08_lstm.py
python 09_propagation.py
python 10_reporting.py
```

## Optional: enable true LSTM training

If you want TensorFlow LSTM instead of the fallback MLP:

```bash
pip install tensorflow
python 08_lstm.py
```

## 6) Strong Performance and Quality Highlights

These are positive, production-relevant strengths observed from generated outputs and pipeline behavior.

- End-to-end reproducible workflow:
  - One-command execution through scripts/run_all.py with phase ordering and failure checks.

- Data quality robustness:
  - Missing-value treatment completed to zero remaining nulls across columns (see output/reports/missing_value_summary.csv).
  - Outlier handling is explicit and logged (see output/reports/outlier_detection_log.csv).
  - Cleaning audit trail is preserved (see output/reports/cleaning_log.csv).

- Rich feature engineering:
  - Temporal features (hour_of_day, weekend flags, time blocks)
  - Domain features (total_delay_min, extreme_weather, high_attendance_event)
  - Scaled variables and saved scaling parameters for reproducibility.

- Multi-model intelligence:
  - Classification with Logistic Regression and Random Forest including ROC and confusion matrices.
  - Time-series forecasting with sequence modeling and quantitative error metrics (MSE/MAE).
  - Unsupervised bottleneck analysis using K-Means and DBSCAN.

- Operational network insights:
  - Directed station graph built from actual route flows.
  - Centrality metrics for identifying propagation hubs (output/reports/station_network_metrics.csv).
  - Interactive network exploration via HTML visualization.

- BI-readiness:
  - Curated exports for Power BI including KPI summary, station rankings, hourly patterns, and transformed fact-level data.

## 7) Current Data Snapshot

From generated reporting outputs:

- Total trips analyzed: 2000
- Delayed trips: 1499
- On-time trips: 501
- Average arrival delay: 13.32 minutes
- Average departure delay: 8.69 minutes
- Unique stations: 50
- Unique routes: 20
- Date coverage: 2023-01-01 to 2023-01-22

Source: output/reports/powerbi_overall_summary.csv

## 8) Necessary Plots to Review

These visuals provide a fast but complete understanding of system behavior:

### Core data understanding
- output/plots/04_1_arrival_delay_hist.png
- output/plots/04_2_correlation_heatmap.png

### Dimensionality reduction and segmentation
- output/plots/05_pca_scree_plot.png
- output/plots/06_kmeans_elbow.png
- output/plots/06_kmeans_clusters.png

### Classification diagnostics
- output/plots/07_cm_logistic_regression.png
- output/plots/07_cm_random_forest.png
- output/plots/07_roc_comparison.png

### Forecasting
- output/plots/08_forecast_plot.png

### Network and executive view
- output/plots/interactive_delay_network.html
- output/plots/comprehensive_delay_dashboard.png

## 9) Key Output Files

### Datasets
- output/cleaned/transport_delays_cleaned.csv
- output/cleaned/transport_delays_transformed.csv
- output/cleaned/clustered_data.csv
- output/cleaned/hourly_delay_timeseries.csv

### Models
- output/models/model_logistic_regression.pkl
- output/models/model_random_forest.pkl
- output/models/kmeans_model.pkl
- output/models/pca_model.pkl
- output/models/lstm_model_fallback.pkl
- output/models/delay_network_graph.pkl

### Reports
- output/reports/data_profile.csv
- output/reports/missing_value_summary.csv
- output/reports/outlier_detection_log.csv
- output/reports/cleaning_log.csv
- output/reports/scaling_parameters.csv
- output/reports/station_network_metrics.csv
- output/reports/powerbi_overall_summary.csv
- output/reports/powerbi_station_rankings.csv
- output/reports/powerbi_hourly_patterns.csv
- output/reports/powerbi_transformed_full.csv

## 10) Typical Use Cases

- City transport analytics and planning
- Delay hotspot identification and operational triage
- Predictive alerting for likely delayed trips
- Time-based forecasting for staffing and dispatch
- Executive reporting through BI dashboards

=



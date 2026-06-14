# =============================================================================
# PHASE 9: DELAY PROPAGATION NETWORK ANALYSIS
# Script: 09_propagation.py
# Purpose: Build a station connectivity graph, compute centrality metrics,
#          identify top delay propagation hubs, and visualize the network.
# =============================================================================

import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
import os
import pickle

print("=== PHASE 9: DELAY PROPAGATION NETWORK ANALYSIS ===\n")

# --- Load transformed data ----------------------------------------------------
try:
    df = pd.read_pickle("../output/cleaned/transport_delays_transformed.pkl")
except FileNotFoundError:
    print("Error: Could not find transport_delays_transformed.pkl.")
    exit(1)

print(f"Loaded: {len(df)} rows x {df.shape[1]} columns\n")

# =============================================================================
# Step 9.1: Build Station Connectivity Graph
# =============================================================================
print("Step 9.1: Building station connectivity edges...")

if 'origin_station' not in df.columns or 'destination_station' not in df.columns:
    print("Error: Origin/Destination columns missing.")
    exit(1)

# Ensure delays are present
if 'actual_arrival_delay_min' not in df.columns or 'actual_departure_delay_min' not in df.columns:
    df['actual_arrival_delay_min'] = 0
    df['actual_departure_delay_min'] = 0

df['delay_change'] = df['actual_arrival_delay_min'] - df['actual_departure_delay_min']

edges = df.groupby(['origin_station', 'destination_station']).agg(
    trip_count=('date', 'size'),
    avg_arrival_delay=('actual_arrival_delay_min', 'mean'),
    avg_dep_delay=('actual_departure_delay_min', 'mean'),
    avg_delay_change=('delay_change', 'mean')
).reset_index()

# Extract delay amplification (delay change where it is > 0)
amp_df = df[df['delay_change'] > 0].groupby(['origin_station', 'destination_station'])['delay_change'].mean().reset_index()
amp_df.rename(columns={'delay_change': 'delay_amplification'}, inplace=True)

edges = edges.merge(amp_df, on=['origin_station', 'destination_station'], how='left')
edges['delay_amplification'] = edges['delay_amplification'].fillna(0)
edges = edges[edges['origin_station'] != edges['destination_station']] # No self-loops

print(f"  Generated {len(edges)} unique route edges.")
edges.to_csv("../output/reports/delay_propagation_edges.csv", index=False)

# =============================================================================
# Step 9.2: Compute Centrality Metrics
# =============================================================================
print("\nStep 9.2: Computing centrality metrics (NetworkX)...")

G = nx.from_pandas_edgelist(edges, source='origin_station', target='destination_station', 
                            edge_attr=['trip_count', 'avg_delay_change', 'delay_amplification'],
                            create_using=nx.DiGraph())

degree_cent = nx.degree_centrality(G)
in_degree = nx.in_degree_centrality(G)
out_degree = nx.out_degree_centrality(G)
betweenness = nx.betweenness_centrality(G, weight='trip_count')
closeness = nx.closeness_centrality(G)

metrics_df = pd.DataFrame({
    'Station': list(G.nodes()),
    'Degree': [degree_cent[n] for n in G.nodes()],
    'In_Degree': [in_degree[n] for n in G.nodes()],
    'Out_Degree': [out_degree[n] for n in G.nodes()],
    'Betweenness': [betweenness[n] for n in G.nodes()],
    'Closeness': [closeness[n] for n in G.nodes()]
})

metrics_df.to_csv("../output/reports/station_network_metrics.csv", index=False)

# Identify Hubs
print("  Top 5 Delay Propagation Hubs (Out-Degree Centrality):")
print(metrics_df.sort_values(by='Out_Degree', ascending=False).head(5))

with open("../output/models/delay_network_graph.pkl", "wb") as f:
    pickle.dump(G, f)

# =============================================================================
# Step 9.3: Interactive Visualization
# =============================================================================
print("\nStep 9.3: Building Interactive Visualization (Plotly)...")

pos = nx.spring_layout(G)

edge_x = []
edge_y = []
for edge in G.edges():
    x0, y0 = pos[edge[0]]
    x1, y1 = pos[edge[1]]
    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')

node_x = []
node_y = []
for node in G.nodes():
    x, y = pos[node]
    node_x.append(x)
    node_y.append(y)

node_trace = go.Scatter(x=node_x, y=node_y, mode='markers', hoverinfo='text',
                        marker=dict(showscale=True, colorscale='YlOrRd', reversescale=True,
                                    color=[], size=10, colorbar=dict(thickness=15, title=dict(text='Out-Degree', side='right'), xanchor='left')))

node_adjacencies = []
node_text = []
for node, adjacencies in enumerate(G.adjacency()):
    node_adjacencies.append(len(adjacencies[1]))
    node_text.append(f'{adjacencies[0]} - Connections: {len(adjacencies[1])}')

node_trace.marker.color = [out_degree[n] for n in G.nodes()]
node_trace.text = node_text

fig = go.Figure(data=[edge_trace, node_trace],
             layout=go.Layout(
                title=dict(text='Station Delay Propagation Network', font=dict(size=16)),
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20,l=5,r=5,t=40),
                annotations=[ dict(text="", showarrow=False, xref="paper", yref="paper", x=0.005, y=-0.002 ) ],
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                )

fig.write_html("../output/plots/interactive_delay_network.html")
print("  Saved: ../output/plots/interactive_delay_network.html")

print("\n=== PHASE 9 COMPLETE ===\n")

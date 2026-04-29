"""
Single Node Live Data Fetcher
Pulls a real road network from OpenStreetMap, picks the most critical
intersection (highest betweenness centrality), and saves it to CSV.
"""

import pandas as pd
import networkx as nx
import osmnx as ox

CITY = "Washington, D.C., USA"   # Change to any city

print(f"Downloading road network for: {CITY} ...")
G = ox.graph_from_place(CITY, network_type="drive", retain_all=False)
print(f"  Nodes: {G.number_of_nodes():,}  |  Edges: {G.number_of_edges():,}")

print("Computing centrality (this may take a minute) ...")
bc = nx.betweenness_centrality(G, normalized=True)
dc = nx.degree_centrality(G)
cc = nx.closeness_centrality(G)

# Pick the single most critical node (highest betweenness)
top_node = max(bc, key=bc.get)
attrs    = G.nodes[top_node]

# Pull the names of connected streets
connected_streets = list(set(
    data.get("name", "Unnamed")
    for _, _, data in G.edges(top_node, data=True)
    if data.get("name")
))

row = {
    "node_id":                top_node,
    "city":                   CITY,
    "latitude":               round(attrs.get("y", 0), 6),
    "longitude":              round(attrs.get("x", 0), 6),
    "street_count":           G.degree(top_node),
    "connected_streets":      ", ".join(connected_streets[:5]),
    "betweenness_centrality": round(bc[top_node], 6),
    "closeness_centrality":   round(cc[top_node], 6),
    "degree_centrality":      round(dc[top_node], 6),
    "interpretation":         "Highest-traffic bottleneck in the network",
}

df = pd.DataFrame([row])
df.to_csv("single_node_result.csv", index=False)

print("\n── RESULT ──────────────────────────────────────────")
print(df.T.to_string(header=False))
print(f"\nSaved → single_node_result.csv")
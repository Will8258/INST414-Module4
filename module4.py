"""
=============================================================================
Urban Road Network Analysis — Identifying Critical Infrastructure Bottlenecks
WITH CLUSTERING ANALYSIS
=============================================================================
Extends module4.py with:
  - K-Means clustering on centrality features
  - Elbow method for K selection
  - Cluster interpretation & labeling
  - Publication-ready figures + summary tables
=============================================================================
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ── Toggle: set USE_REAL_DATA = True to pull live OSM data
USE_REAL_DATA = True          # flip to True + set CITY for live run
CITY = "Washington, D.C., USA"

RANDOM_STATE = 42
OUTPUT_DIR   = "."             # where to write PNGs / CSVs


# =============================================================================
# NETWORK BUILDERS (unchanged from module4.py)
# =============================================================================
def fetch_real_network(city: str):
    import osmnx as ox
    print(f"Downloading road network for: {city} ...")
    G = ox.graph_from_place(city, network_type="drive", retain_all=False)
    print(f"  Nodes: {G.number_of_nodes():,}  |  Edges: {G.number_of_edges():,}")
    for node, data in G.nodes(data=True):
        data["lat"] = data.get("y")
        data["lon"] = data.get("x")
    return G


def build_simulated_network() -> nx.DiGraph:
    import random
    random.seed(RANDOM_STATE)
    G = nx.DiGraph()
    DISTRICTS = ["Downtown", "NW", "NE", "SE", "SW"]

    for i in range(10):
        for j in range(10):
            nid = f"node_{i}_{j}"
            G.add_node(nid,
                       lat=38.90 + i * 0.01,
                       lon=-77.00 + j * 0.01,
                       district=DISTRICTS[random.randint(0, 4)])

    for i in range(10):
        for j in range(10):
            road_type = "arterial" if (i % 3 == 0 or j % 3 == 0) else "local"
            if j + 1 < 10:
                L = random.uniform(80, 200)
                G.add_edge(f"node_{i}_{j}", f"node_{i}_{j+1}", length=L, road_type=road_type)
                G.add_edge(f"node_{i}_{j+1}", f"node_{i}_{j}", length=L, road_type=road_type)
            if i + 1 < 10:
                L = random.uniform(80, 200)
                G.add_edge(f"node_{i}_{j}", f"node_{i+1}_{j}", length=L, road_type=road_type)
                G.add_edge(f"node_{i+1}_{j}", f"node_{i}_{j}", length=L, road_type=road_type)

    center  = "node_5_5"
    corners = ["node_0_0", "node_9_0", "node_0_9", "node_9_9"]
    for corner in corners:
        G.add_edge(corner, center, length=150, road_type="highway")
        G.add_edge(center, corner, length=150, road_type="highway")

    return G


# =============================================================================
# CENTRALITY METRICS
# =============================================================================
def compute_network_metrics(G: nx.DiGraph) -> pd.DataFrame:
    print("\nComputing centrality metrics ...")
    bc = nx.betweenness_centrality(G, normalized=True)
    dc = nx.degree_centrality(G)
    cc = nx.closeness_centrality(G)

    rows = []
    for nid, attrs in G.nodes(data=True):
        rows.append({
            "node_id":                nid,
            "lat":                    attrs.get("lat", attrs.get("y")),
            "lon":                    attrs.get("lon", attrs.get("x")),
            "district":               attrs.get("district", "Unknown"),
            "betweenness_centrality": round(bc[nid], 6),
            "degree_centrality":      round(dc[nid], 6),
            "closeness_centrality":   round(cc[nid], 6),
        })

    df = pd.DataFrame(rows).sort_values("betweenness_centrality", ascending=False)
    return df


# =============================================================================
# ELBOW METHOD  →  choose optimal K
# =============================================================================
FEATURES = ["betweenness_centrality", "degree_centrality", "closeness_centrality"]

def elbow_analysis(df: pd.DataFrame, k_range=range(2, 11)) -> int:
    """
    Runs K-Means for each k in k_range, records inertia (WCSS) and silhouette.
    Plots the elbow curve and returns the recommended k.
    """
    print("\nRunning elbow analysis ...")
    X = StandardScaler().fit_transform(df[FEATURES])

    inertias    = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    # ── Plot elbow + silhouette side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("K-Selection: Elbow Method & Silhouette Score", fontsize=13, fontweight="bold")

    ax1.plot(list(k_range), inertias, "o-", color="#d62728", linewidth=2, markersize=7)
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.set_title("Elbow Curve")
    ax1.grid(alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "s-", color="#1f77b4", linewidth=2, markersize=7)
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score by k")
    ax2.grid(alpha=0.3)

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    ax2.axvline(best_k, color="red", linestyle="--", alpha=0.6, label=f"Best k={best_k}")
    ax2.legend()

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/fig1_elbow_silhouette.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close()

    print(f"  Recommended k (max silhouette): {best_k}")
    return best_k


# =============================================================================
# K-MEANS CLUSTERING
# =============================================================================
CLUSTER_LABELS = {
    "Major Hub / Bottleneck":       "#d62728",   # red
    "Connector Corridor":           "#ff7f0e",   # orange
    "Accessible Neighborhood":      "#2ca02c",   # green
    "Peripheral / Isolated Node":   "#1f77b4",   # blue
}

def assign_cluster_names(cluster_stats: pd.DataFrame) -> dict:
    """
    Heuristically name clusters based on their centroid profile.
    Returns {cluster_int → label_string}.
    """
    label_map = {}
    used = set()

    for idx, row in cluster_stats.iterrows():
        bc = row["betweenness_centrality"]
        dc = row["degree_centrality"]
        cc = row["closeness_centrality"]

        if bc == cluster_stats["betweenness_centrality"].max() and "Major Hub / Bottleneck" not in used:
            name = "Major Hub / Bottleneck"
        elif cc == cluster_stats["closeness_centrality"].min() and "Peripheral / Isolated Node" not in used:
            name = "Peripheral / Isolated Node"
        elif cc == cluster_stats["closeness_centrality"].max() and "Accessible Neighborhood" not in used:
            name = "Accessible Neighborhood"
        else:
            name = "Connector Corridor"

        # avoid collisions
        if name in used:
            name = f"Connector Corridor ({idx})"
        used.add(name)
        label_map[idx] = name

    return label_map


def run_clustering(df: pd.DataFrame, k: int) -> pd.DataFrame:
    print(f"\nRunning K-Means with k={k} ...")
    X  = StandardScaler().fit_transform(df[FEATURES])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    df = df.copy()
    df["cluster"] = km.fit_predict(X)

    # Cluster summary stats
    stats = df.groupby("cluster")[FEATURES].mean().round(4)
    stats["count"] = df.groupby("cluster").size()
    print("\nCluster centroids:")
    print(stats.to_string())

    # Auto-name clusters
    name_map = assign_cluster_names(stats)
    df["cluster_name"] = df["cluster"].map(name_map)

    return df, stats, name_map


# =============================================================================
# FIGURE 2: CLUSTER SCATTER — betweenness vs closeness
# =============================================================================
def plot_cluster_scatter(df: pd.DataFrame, name_map: dict):
    colors = list(CLUSTER_LABELS.values())
    palette = {name: colors[i % len(colors)] for i, name in enumerate(name_map.values())}

    fig, ax = plt.subplots(figsize=(9, 6))

    for cname, grp in df.groupby("cluster_name"):
        ax.scatter(grp["closeness_centrality"], grp["betweenness_centrality"],
                   label=cname, alpha=0.75, edgecolors="none", s=55,
                   color=palette.get(cname, "gray"))

    ax.set_xlabel("Closeness Centrality  (higher = better access to whole city)", fontsize=11)
    ax.set_ylabel("Betweenness Centrality  (higher = more of a bottleneck)", fontsize=11)
    ax.set_title("Intersection Clusters: Bottleneck Risk vs. Network Accessibility", fontsize=12, fontweight="bold")
    ax.legend(title="Cluster", fontsize=9)
    ax.grid(alpha=0.25)

    path = f"{OUTPUT_DIR}/fig2_cluster_scatter.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close()


# =============================================================================
# FIGURE 3: SPATIAL MAP of clusters
# =============================================================================
def plot_spatial_map(df: pd.DataFrame, G: nx.DiGraph, name_map: dict):
    colors = list(CLUSTER_LABELS.values())
    palette = {name: colors[i % len(colors)] for i, name in enumerate(name_map.values())}
    color_map = df.set_index("node_id")["cluster_name"].to_dict()

    pos = {n: (G.nodes[n].get("lon", G.nodes[n].get("x", 0)),
               G.nodes[n].get("lat", G.nodes[n].get("y", 0)))
           for n in G.nodes()}

    node_colors = [palette.get(color_map.get(n, ""), "#cccccc") for n in G.nodes()]

    fig, ax = plt.subplots(figsize=(11, 9))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.15, edge_color="#888888", arrows=False, width=0.5)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=80)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=n) for n, c in palette.items()]
    ax.legend(handles=legend_elements, title="Cluster", loc="lower right", fontsize=9)

    ax.set_title("Spatial Distribution of Intersection Clusters\n(Simulated DC-style Grid)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    path = f"{OUTPUT_DIR}/fig3_spatial_clusters.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close()


# =============================================================================
# FIGURE 4: CLUSTER PROFILE BAR CHART
# =============================================================================
def plot_cluster_profiles(stats: pd.DataFrame, name_map: dict):
    colors = list(CLUSTER_LABELS.values())
    palette = {name: colors[i % len(colors)] for i, name in enumerate(name_map.values())}

    stats_named = stats.copy()
    stats_named.index = [name_map[i] for i in stats_named.index]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Cluster Feature Profiles (Mean Centrality Values)", fontsize=13, fontweight="bold")

    for ax, feature in zip(axes, FEATURES):
        bars = ax.bar(range(len(stats_named)),
                      stats_named[feature],
                      color=[palette.get(n, "gray") for n in stats_named.index],
                      edgecolor="white", linewidth=0.7)
        ax.set_xticks(range(len(stats_named)))
        ax.set_xticklabels(stats_named.index, rotation=20, ha="right", fontsize=8)
        ax.set_title(feature.replace("_", " ").title(), fontsize=10)
        ax.set_ylabel("Mean Value")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/fig4_cluster_profiles.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved → {path}")
    plt.close()


# =============================================================================
# TABLE: CLUSTER SUMMARY + EXAMPLES
# =============================================================================
def print_cluster_summary(df: pd.DataFrame, stats: pd.DataFrame, name_map: dict):
    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY TABLE")
    print("=" * 70)

    for cid, cname in name_map.items():
        grp = df[df["cluster"] == cid]
        top2 = grp.nlargest(2, "betweenness_centrality")[["node_id", "district",
                                                           "betweenness_centrality",
                                                           "closeness_centrality"]]
        print(f"\n  Cluster {cid}: {cname}  (n={len(grp)})")
        print(f"  Avg Betweenness: {stats.loc[cid,'betweenness_centrality']:.4f}  "
              f"Avg Closeness: {stats.loc[cid,'closeness_centrality']:.4f}  "
              f"Avg Degree: {stats.loc[cid,'degree_centrality']:.4f}")
        print(f"  Example nodes:")
        print(top2.to_string(index=False))

    print("\n" + "=" * 70)
    print("TOP 10 BOTTLENECK INTERSECTIONS (Highest Betweenness)")
    print("=" * 70)
    top10 = df.head(10)[["node_id", "district", "cluster_name",
                          "betweenness_centrality", "closeness_centrality"]]
    print(top10.to_string(index=False))

    print("\n" + "=" * 70)
    print("BOTTOM 10 ACCESSIBILITY (Lowest Closeness — Equity Concern)")
    print("=" * 70)
    bot10 = df.nsmallest(10, "closeness_centrality")[["node_id", "district", "cluster_name",
                                                       "closeness_centrality", "betweenness_centrality"]]
    print(bot10.to_string(index=False))


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    # ── Step 1: Load network
    if USE_REAL_DATA:
        G = fetch_real_network(CITY)
    else:
        print("Using simulated DC-like grid (set USE_REAL_DATA=True for live OSM data)")
        G = build_simulated_network()

    # ── Step 2: Compute centrality metrics
    df = compute_network_metrics(G)

    # ── Step 3: Elbow analysis → choose k
    best_k = elbow_analysis(df, k_range=range(2, 9))
    # Override to 4 for interpretability if elbow suggests 2 on a small grid
    k = max(best_k, 4)
    print(f"\nUsing k={k} for final clustering.")

    # ── Step 4: Cluster
    df_clustered, cluster_stats, name_map = run_clustering(df, k=k)

    # ── Step 5: Print tables
    print_cluster_summary(df_clustered, cluster_stats, name_map)

    # ── Step 6: Figures
    print("\nGenerating figures ...")
    plot_cluster_scatter(df_clustered, name_map)
    plot_spatial_map(df_clustered, G, name_map)
    plot_cluster_profiles(cluster_stats, name_map)

    # ── Step 7: Save CSV
    out_csv = f"{OUTPUT_DIR}/network_clustered_results.csv"
    df_clustered.to_csv(out_csv, index=False)
    print(f"\n  Full results saved → {out_csv}")
    print("\nDone! Outputs: fig1_elbow_silhouette.png, fig2_cluster_scatter.png,")
    print("               fig3_spatial_clusters.png, fig4_cluster_profiles.png,")
    print("               network_clustered_results.csv")
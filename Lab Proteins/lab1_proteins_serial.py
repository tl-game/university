import time
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from matplotlib.ticker import ScalarFormatter

# =====================================================================================================================
# Definitions
# =====================================================================================================================

# Creating a class for k-means algorithm to reuse in other files
class KMeans:
    def __init__(self, dataset, k, seed=23):
        self.dataset = dataset
        self.k = k
        np.random.seed(seed)

        # Random initialization of centroids
        min_vals = np.min(dataset, axis=0)
        max_vals = np.max(dataset, axis=0)
        self.centroids = np.array([
            np.random.uniform(min_vals, max_vals)
            for _ in range(k)
        ])
        self.labels = np.zeros(self.dataset.shape[0], dtype=int)

    # Assign and update clusters
    def manage_clusters(self):
        self.labels = None
        # Compute Euclidean distance between points and centroids
        distances = np.linalg.norm(self.dataset[:, np.newaxis] - self.centroids, axis=2)
        self.labels = np.argmin(distances, axis=1)

        # Recalculate centroids
        new_centroids = np.zeros_like(self.centroids)
        for i in range(self.k):
            points = self.dataset[self.labels == i]
            if len(points) > 0:
                new_centroids[i] = np.mean(points, axis=0)

        self.centroids = new_centroids

    # Compute Within-Cluster Sum of Squares (WCSS)
    def compute_wcss(self):
        wcss = 0
        for i in range(self.k):
            points = self.dataset[self.labels == i]
            wcss += np.sum((points - self.centroids[i]) ** 2)
        return wcss

# Calculate longest protein sequence
def longest_protein(df, stime):
    longest_prot = df.sort_values("seq_length", ascending=False).iloc[0]
    best_cluster = longest_prot["cluster"]
    best_avg = df[df["cluster"] == best_cluster]["seq_length"].mean()
    print(f"Cluster {best_cluster} contains the longest protein")
    print(f"  - Average sequence length: {best_avg:.2f}")
    print(f"  - Longest protein protID: {longest_prot['protid']}, Length: {longest_prot['seq_length']}")
    print(f"Execution time: {round(time.time() - stime, 2)} seconds")

# Generate graphics
def generate_graphs(scaler, X, clusters: KMeans, k_values: list, wcss_list: list, optimal_k: int):

    # Elbow graph
    plt.figure(figsize=(6, 4))
    plt.plot(k_values, wcss_list, marker="o")
    plt.axvline(optimal_k, color="red", linestyle="--", label=f"Optimal k={optimal_k}")
    plt.title("Elbow Method (Serial)")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("WCSS")
    plt.legend(loc="upper right")

    ax = plt.gca()
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.ticklabel_format(style='plain', axis='y')

    # Scatter plot
    plt.figure(figsize=(6, 5))
    for i in range(optimal_k):
        cluster_points = X[clusters.labels == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], s=10, alpha=0.6, label=f"Cluster {i}")

    # Plot centroids
    for center in clusters.centroids:
        plt.scatter(center[0], center[1], marker='^', c='red', s=150, edgecolor='black', label="_nolegend_")
    plt.xlabel("Enzyme (scaled)")
    plt.ylabel("Hydrofob (scaled)")
    plt.title(f"K-Means Serial Hybrid (k={optimal_k})")
    plt.legend(loc="upper left")
    plt.grid(True)

    # Heatmap centroids (scaled)
    centroids_scaled = clusters.centroids  # Directly from your class
    centroids_df_scaled = pd.DataFrame(centroids_scaled, columns=["enzyme", "hydrofob"])
    plt.figure()
    sns.heatmap(centroids_df_scaled, annot=True, cmap="YlGnBu", cbar=True)
    plt.title("Centroid Heatmap (Scaled)")

    # Heatmap centroids (original values)
    centroids_original = scaler.inverse_transform(centroids_scaled)
    centroids_df_original = pd.DataFrame(centroids_original, columns=["enzyme", "hydrofob"])
    plt.figure()
    sns.heatmap(centroids_df_original, annot=True, fmt=".0f", cmap="YlOrBr", cbar=True)
    plt.title("Centroid Heatmap (Original Scale)")

    plt.show()

# =====================================================================================================================
# Main body of the program
# =====================================================================================================================
if __name__ == "__main__":
    # Step 1: Reading and preparing the data
    # Register start time
    start_time = time.time()

    # Read dataset
    df = pd.read_csv("proteins.csv")

    # Add sequence length
    df["seq_length"] = df["sequence"].apply(len)

    # Select data for clustering
    features = df[["enzyme", "hydrofob"]].values

    # Standardize selected data for accurate distance calculation
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    # Step 2: Find optimal k
    k_range = range(2, 11)
    wcss_list = []
    results = []
    max_iters = 100

    # Calculate WCSS for different k values, serial method
    print("Calculating k values and associated WCSS...")
    for k in k_range:
        training_cluster = KMeans(dataset=X, k=k)
        for _ in range(max_iters):
            training_cluster.manage_clusters()
        results.append((k, training_cluster.compute_wcss()))

    # Elbow method for optimal k selection
    k_values, wcss_list = zip(*results)
    x = np.array(k_values)
    y = np.array(wcss_list)
    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    distances = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    optimal_k = int(x[np.argmax(distances)])
    print(f"Optimal k: {optimal_k}")

    # Step 3: Cluster the data using the optimal k value using k-means
    print("Recalculating final clusters with optimal k value...")
    final_cluster = KMeans(dataset=X, k=optimal_k)
    for _ in range(max_iters):
        final_cluster.manage_clusters()
    df["cluster"] = final_cluster.labels

    # Step 4: Find the longest protein sequence, calculate cluster average and print the results
    longest_protein(df, start_time)

    # Step 5: Generate graphs
    generate_graphs(scaler, X, final_cluster, k_values, wcss_list, optimal_k)

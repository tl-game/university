import time
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import threading
from lab1_proteins_serial import KMeans, longest_protein, generate_graphs

# =====================================================================================================================
# Definitions
# =====================================================================================================================
def run_kmeans(X, k, max_iters):
    training_cluster = KMeans(dataset=X, k=k)
    for _ in range(max_iters):
        training_cluster.manage_clusters()
    wcss = training_cluster.compute_wcss()

    results.append((k, wcss))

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
    max_iters = 100

    # Calculate WCSS for different k values, using several threads
    print("Calculating k values and associated WCSS...")
    results = []
    threads = []
    for k in k_range:
        t = threading.Thread(target=run_kmeans, args=(X, k, max_iters))
        threads.append(t)
        t.start()
    # Wait for all threads to finish
    for t in threads:
        t.join()

    # Sort and unpack results
    results.sort(key=lambda x: x[0])

    # Elbow method
    k_values, wcss_list = zip(*results)
    x = np.array(k_range)
    y = np.array(wcss_list)
    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    distances = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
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

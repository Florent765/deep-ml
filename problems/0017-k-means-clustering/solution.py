import torch

def k_means_clustering(points, k, initial_centroids, max_iterations) -> list[tuple[float, ...]]:
    """
    Perform k-means clustering on `points` into `k` clusters.
    points: tensor of shape (n_points, n_features)
    initial_centroids: tensor of shape (k, n_features)
    max_iterations: maximum number of iterations
    Returns a list of k centroids as tuples, rounded to 4 decimals.
    """
    # Convert to tensors
    points_t = torch.as_tensor(points, dtype=torch.float) # [N, d]
    centroids = torch.as_tensor(initial_centroids, dtype=torch.float) # [k, d]
    # Your implementation here
    for _ in range(max_iterations):
        # Assignment
        dist = torch.cdist(points_t, centroids, p=2.0) # [N, k]
        clusters = torch.argmin(dist, dim=-1) # [N]

        # Update
        for cluster in range(k):
            mask = (clusters == cluster)
            if mask.any():
                cluster_points = points_t[mask]
                centroids[cluster] = cluster_points.mean(dim=0)
    
    return centroids.tolist()

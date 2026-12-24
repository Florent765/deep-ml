import numpy as np


def pairwise_sq_dists(X, C):
    # TODO: ||x||^2 + ||c||^2 - 2 x.c via one matrix product, clipped at 0
    X_sq = np.sum(X ** 2, axis=-1, keepdims=True)
    C_sq = np.sum(C ** 2, axis=-1)
    dot_products = X @ C.T

    return np.maximum(X_sq + C_sq - 2 * dot_products, 0)


def assign_clusters(X, C):
    # TODO: argmin over centroids
    dists = pairwise_sq_dists(X, C)
    labels = np.argmin(dists, axis=-1)

    return labels


def update_centroids(X, labels, C):
    # TODO: mean of each cluster's points; empty clusters keep their centroid
    sums = np.zeros_like(C)
    np.add.at(sums, labels, X)

    counts = np.bincount(labels, minlength=len(C))
    new_C = np.where(
        counts[:, None] > 0,
        sums / np.maximum(counts[:, None], 1.0),
        C
    )
    return new_C


def kmeans(X, C0, max_iter=100, tol=1e-6):
    # TODO: iterate until the largest centroid movement < tol; return (C, labels, n_iter)
    n_iter = 0
    C = C0

    for _ in range(max_iter):
        labels = assign_clusters(X, C)
        new_C = update_centroids(X, labels, C)
        shift = np.linalg.norm(new_C - C, axis=1).max()
        C = new_C
        n_iter += 1
        if shift < tol:
            break
    
    return C, assign_clusters(X, C), n_iter


def inertia(X, C, labels):
    return float(np.sum((X - C[labels]) ** 2))

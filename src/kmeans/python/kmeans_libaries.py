from numba import njit
import numpy as np
from sklearn.cluster import KMeans
import cv2

def k_means_sklearn(all_points: np.ndarray, k: int, max_iter: int) -> np.ndarray:
    """
    Use scikit-learn's highly optimized implementation.
    """
    kmeans = KMeans(n_clusters=k, max_iter=max_iter, n_init=1, random_state=42)
    kmeans.fit(all_points)
    return kmeans.cluster_centers_.astype(np.float32)

@njit
def euclidean_distance_vectorized(point: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """
    Calculate Euclidean distance from one point to all centroids at once.
    point: 1D array of shape (descriptor_dim,)
    centroids: 2D array of shape (k, descriptor_dim)
    Returns: 1D array of distances of shape (k,)
    """
    diff = centroids - point
    distances = np.sqrt(np.sum(diff * diff, axis=1))
    return distances

@njit(fastmath=True, cache=True)
def k_means_numba(all_points: np.ndarray, k: int, max_iter: int) -> np.ndarray:
    """
    Highly optimized k-means clustering using Numba.
    """
    total_points, descriptor_dim = all_points.shape

    # Initialize centroids randomly
    centroids = np.empty((k, descriptor_dim), dtype=np.float32)
    for i in range(k):
        random_point_idx = np.random.randint(0, total_points)
        for j in range(descriptor_dim):
            centroids[i, j] = all_points[random_point_idx, j]

    # Pre-allocate arrays
    assignments = np.empty(total_points, dtype=np.int32)
    distances_sq = np.empty(k, dtype=np.float32)

    for iter_num in range(max_iter):
        # Assignment step - fully vectorized distance calculation
        for point_idx in range(total_points):
            # Calculate squared distances to all centroids at once
            for cluster_id in range(k):
                dist_sq = 0.0
                for dim in range(descriptor_dim):
                    diff = all_points[point_idx, dim] - centroids[cluster_id, dim]
                    dist_sq += diff * diff
                distances_sq[cluster_id] = dist_sq

            # Find minimum distance cluster
            min_cluster = 0
            min_dist = distances_sq[0]
            for cluster_id in range(1, k):
                if distances_sq[cluster_id] < min_dist:
                    min_dist = distances_sq[cluster_id]
                    min_cluster = cluster_id
            assignments[point_idx] = min_cluster

        # Update step - vectorized centroid calculation
        # Reset centroids and counts
        for cluster_id in range(k):
            for dim in range(descriptor_dim):
                centroids[cluster_id, dim] = 0.0

        counts = np.zeros(k, dtype=np.int32)

        # Sum up points for each cluster
        for point_idx in range(total_points):
            cluster_id = assignments[point_idx]
            counts[cluster_id] += 1
            for dim in range(descriptor_dim):
                centroids[cluster_id, dim] += all_points[point_idx, dim]

        # Average the centroids
        for cluster_id in range(k):
            if counts[cluster_id] > 0:
                count = counts[cluster_id]
                for dim in range(descriptor_dim):
                    centroids[cluster_id, dim] /= count
    return centroids

def k_means_vectorized(all_points: np.ndarray, k: int, max_iter: int) -> np.ndarray:
    """
    Fully vectorized k-means using NumPy broadcasting - often fastest.
    """
    total_points, descriptor_dim = all_points.shape

    # Initialize centroids randomly
    indices = np.random.choice(total_points, k, replace=False)
    centroids = all_points[indices].copy()

    for _ in range(max_iter):
        # Vectorized distance calculation using broadcasting
        # Shape: (total_points, k)
        distances = np.sum((all_points[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2, axis=2)

        # Assign each point to closest centroid
        assignments = np.argmin(distances, axis=1)

        # Vectorized centroid update
        new_centroids = np.array([
            all_points[assignments == i].mean(axis=0) if np.any(assignments == i)
            else centroids[i] for i in range(k)
        ])

        centroids = new_centroids.astype(np.float32)
    return centroids

def k_means_opencv(all_points: np.ndarray, k: int, max_iter: int) -> np.ndarray:
    """
    Use OpenCV's k-means (C++ implementation).
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1.0)
    _, labels, centers = cv2.kmeans(all_points.astype(np.float32), k, None, criteria, 1, cv2.KMEANS_RANDOM_CENTERS)
    return centers

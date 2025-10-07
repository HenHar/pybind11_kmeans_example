import random
import math
import numpy as np
from typing import List, Optional

class Centroid:
    def __init__(self, descriptor_dim: Optional[int] = None, descriptors: Optional[List[np.ndarray]] = None):
        self.assigned_points = []

        if descriptor_dim is not None:
            # Initialize with random values
            self.centroid = np.random.uniform(0, 255, (1, descriptor_dim)).astype(np.float32)
        elif descriptors is not None:
            # Initialize with random descriptor from the dataset
            random_mat_idx = random.randint(0, len(descriptors) - 1)
            descriptor_idx = random.randint(0, descriptors[random_mat_idx].shape[0] - 1)
            self.centroid = descriptors[random_mat_idx][descriptor_idx:descriptor_idx+1, :].copy()
        else:
            raise ValueError("Either descriptor_dim or descriptors must be provided")

    def calculate_new_centroid(self):
        num_points = len(self.assigned_points)
        if num_points > 0:
            sum_points = np.zeros_like(self.centroid)
            for point in self.assigned_points:
                sum_points += point
            sum_points /= num_points
            self.centroid = sum_points

        self.assigned_points.clear()

def euclidean_distance(descriptor: np.ndarray, centroid: np.ndarray) -> float:
    """
    Calculate Euclidean distance between a descriptor and centroid.
    Both should be 1xN arrays.
    """
    distance_vec = centroid - descriptor
    total_distance = np.sum(distance_vec * distance_vec)
    return math.sqrt(total_distance)

def k_means(descriptors: List[np.ndarray], k: int, max_iter: int) -> np.ndarray:
    """
    Perform k-means clustering on descriptors.

    Args:
        descriptors: List of descriptor matrices (each can have multiple rows)
        k: Number of clusters
        max_iter: Maximum number of iterations

    Returns:
        Matrix of cluster centroids (k x descriptor_dim)
    """
    if not descriptors:
        raise ValueError("Descriptors list cannot be empty")
    descriptor_dim = descriptors[0].shape[1]

    # Initialize centroids
    centroids = []
    for i in range(k):
        centroid = Centroid(descriptors=descriptors)
        centroids.append(centroid)

    for iter_num in range(max_iter):
        # Assign points to centroids
        for descriptor in descriptors:
            for row_index in range(descriptor.shape[0]):
                keypoint = descriptor[row_index:row_index+1, :]  # Keep as 1xN matrix
                smallest_centroid_index = 0
                smallest_distance = float('inf')
                for centroid_index, centroid in enumerate(centroids):
                    distance = euclidean_distance(keypoint, centroid.centroid)
                    if distance < smallest_distance:
                        smallest_distance = distance
                        smallest_centroid_index = centroid_index
                centroids[smallest_centroid_index].assigned_points.append(keypoint.copy())

        # Update centroids
        for centroid in centroids:
            centroid.calculate_new_centroid()

    # Create final clusters matrix
    clusters = np.zeros((k, descriptor_dim), dtype=np.float32)
    for i in range(k):
        clusters[i, :] = centroids[i].centroid[0, :]  # Extract the row from 1xN matrix

    return clusters


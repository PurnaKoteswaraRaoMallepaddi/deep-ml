import math
def distance(point, centroid):
    total = 0
    for i in range(len(point)):
        total += (point[i]-centroid[i])**2
    return total**(0.5)

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    final_centroids = initial_centroids
    if len(points[0]) == 3:
        is_3d = True
    else:
        is_3d = False

    for iter in range(max_iterations):
        clusters = {centroid: [] for centroid in final_centroids}
        for point in points:
            min_distance = math.inf
            for centroid in final_centroids:
                dist = distance(point, centroid)
                if dist < min_distance:
                    point_cluster = centroid
                    min_distance = dist
            clusters[point_cluster].append(point)
            

        new_centroid = []
        for cluster in clusters.values():
            x = 0
            y = 0
            z = 0
            for point in cluster:
                x += point[0]
                y += point[1]
                if is_3d:
                    z += point[2]
            x /= len(cluster)
            y /= len(cluster)
            z /= len(cluster)
            new_centroid.append((x,y) if not is_3d else (x,y,z))
        final_centroids = new_centroid
    
    return final_centroids
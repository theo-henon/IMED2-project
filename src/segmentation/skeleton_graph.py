import cv2
import numpy as np
from skimage.morphology import skeletonize

def build_skeleton_graph(binary_image):
    """Build a skeleton graph from a binary image.

    Args:
        binary_image (np.ndarray): A 2D binary image where foreground pixels are 1 and background pixels are 0.

    Returns:
        nodes (list of tuples): List of coordinates of skeleton nodes.
        edges (list of tuples): List of edges represented as pairs of node indices.
    """
    # Skeletonize the binary image
    skeleton = skeletonize(binary_image > 0).astype(np.uint8)

    # Find coordinates of skeleton pixels
    y_coords, x_coords = cv2.findNonZero(skeleton).squeeze().T
    nodes = list(zip(y_coords, x_coords))

    # Create a mapping from pixel coordinates to node indices
    coord_to_index = {coord: idx for idx, coord in enumerate(nodes)}

    edges = []
    # Define 8-connectivity offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),          (0, 1),
               (1, -1), (1, 0), (1, 1)]

    # Iterate through each skeleton pixel to find edges
    for x, y in nodes:
        for dx, dy in offsets:
            neighbor = (x + dx, y + dy)
            if neighbor in coord_to_index:
                edges.append((coord_to_index[(x, y)], coord_to_index[neighbor]))

    return nodes, edges

def draw_skeleton_graph(image, nodes, edges):
    """Draw the skeleton graph on an image.

    Args:
        image (np.ndarray): The original image to draw on.
        nodes (list of tuples): List of coordinates of skeleton nodes.
        edges (list of tuples): List of edges represented as pairs of node indices.

    Returns:
        output_image (np.ndarray): Image with the skeleton graph drawn.
    """
    output_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Draw edges
    for start_idx, end_idx in edges:
        start_point = nodes[start_idx]
        end_point = nodes[end_idx]
        cv2.line(output_image, start_point, end_point, (0, 255, 0), 1)

    # Draw nodes
    for x, y in nodes:
        cv2.circle(output_image, (x, y), 2, (0, 0, 255), -1)

    return output_image


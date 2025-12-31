import cv2
import numpy as np

from src.segmentation.skeleton_graph import build_skeleton_graph, draw_skeleton_graph

# Read example image
img_true = cv2.imread("./data/manual1/01_dr.tif", cv2.IMREAD_GRAYSCALE)
img_pred = cv2.imread("./data/results/01_dr_seg.png", cv2.IMREAD_GRAYSCALE)

# Build skeleton graphs
nodes_true, edges_true = build_skeleton_graph(img_true // 255)
nodes_pred, edges_pred = build_skeleton_graph(img_pred // 255)

# Draw skeleton graphs
sg_true = skeleton_img_true = draw_skeleton_graph(img_true, nodes_true, edges_true)
sg_pred = skeleton_img_pred = draw_skeleton_graph(img_pred, nodes_pred, edges_pred)

# Save results
cv2.imwrite("./data/results/01_dr_skeleton_true.png", sg_true)
cv2.imwrite("./data/results/01_dr_skeleton_pred.png", sg_pred)

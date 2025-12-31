import cv2
import numpy as np
import os
from skimage.filters import frangi

from src.segmentation.frangi_filter import frangi_2d_filter
from src.segmentation.post_processing import hysteresis_thresholding, remove_border, remove_small_components, denoise_using_scalemap
from src.segmentation.metrics import mse_score, iou_score, dice_score

# Read example image
img = cv2.imread("./data/images/01_dr.JPG", cv2.IMREAD_GRAYSCALE)

# Apply frangi filter
vesselness, scale_map = frangi_2d_filter(img, sigmas=np.arange(1, 5.0, 1), beta=0.1, c=15, normalize=True)

# Post processing: Remove eye border
eye_mask = cv2.imread("./data/mask/01_dr_mask.tif", cv2.IMREAD_GRAYSCALE) // 255
seg = remove_border(vesselness, eye_mask, border_width=15)

# Post processing: Hysteresis thresholding
seg = hysteresis_thresholding(seg, low=90, high=98)

# Post processing: Remove small connected components
seg = remove_small_components(seg, min_area=1000)

# Post processing: Supress noise using scale map
seg = denoise_using_scalemap(seg, scale_map, min_scale=1.0, max_scale=4.0)

# Save results
os.makedirs("./data/results", exist_ok=True)
cv2.imwrite("./data/results/01_dr_seg.png", seg * 255)

# Load ground truth mask
gt_mask = cv2.imread("./data/manual1/01_dr.tif", cv2.IMREAD_GRAYSCALE)
y_true = (gt_mask // 255).astype(np.uint8).flatten()
y_pred = seg.flatten()

mse = mse_score(y_true=y_true, y_pred=y_pred)
iou = iou_score(y_true=y_true, y_pred=y_pred)
dice = dice_score(y_true=y_true, y_pred=y_pred)
print(f"MSE: {mse:.4f}, IoU: {iou:.4f}, Dice: {dice:.4f}")

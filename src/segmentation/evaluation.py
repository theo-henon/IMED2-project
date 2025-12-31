# For each image :
#   1. Apply preprocessing :
#      1.1 Convert RGB to grayscale 
#   1. Compute segmentation with frangi filter
#   2. Apply post processing : 
#       2.1 Remove border by distance transform
#   3. Load ground truth 
#   4. Compute IoU and Dice score between prediction and ground truth
#   5. Save results

import cv2
import numpy as np
import os
import pandas as pd

from frangi_filter import frangi_2d_filter
from post_processing import hysteresis_thresholding, remove_border, remove_small_components, denoise_using_scalemap
from metrics import iou_score, dice_score

if __name__ == "__main__":
    image_list = sorted(os.listdir("./data/images/"))
    mask_list = sorted(os.listdir("./data/mask/"))
    gt_list = sorted(os.listdir("./data/manual1/"))


    metrics = {'image': image_list, 'IoU': [], 'Dice': []}
    for i, img_file in enumerate(image_list):
        # Read example image
        img = cv2.imread(os.path.join("./data/images/", img_file), cv2.IMREAD_GRAYSCALE)

        # Apply frangi filter
        vesselness, scale_map = frangi_2d_filter(img, sigmas=np.arange(1, 5.0, 1), beta=0.1, c=15, normalize=True)

        # Post processing: Remove eye border
        eye_mask = cv2.imread(os.path.join("./data/mask/", mask_list[i]), cv2.IMREAD_GRAYSCALE)
        seg = remove_border(vesselness*255, eye_mask, border_width=15)

        # Post processing: Hysteresis thresholding
        seg = hysteresis_thresholding(seg, low=90, high=98)

        # Post processing: Remove small connected components
        seg = remove_small_components(seg, min_area=1000)

        # Post processing: Supress noise using scale map
        seg = denoise_using_scalemap(seg, scale_map, min_scale=1.0, max_scale=4.0)

        # Save results
        os.makedirs("./data/results", exist_ok=True)
        cv2.imwrite(os.path.join("./data/results/", img_file.replace('.JPG', '_seg.png')), seg * 255)

        # Load ground truth mask
        gt_mask = cv2.imread(os.path.join("./data/manual1/", gt_list[i]), cv2.IMREAD_GRAYSCALE)
        y_true = (gt_mask // 255).astype(np.uint8).flatten()
        y_pred = seg.flatten()

        iou = iou_score(y_true=y_true, y_pred=y_pred)
        dice = dice_score(y_true=y_true, y_pred=y_pred)
        print(f"Image: {img_file} -> IoU: {iou:.4f}, Dice: {dice:.4f}")

        metrics['IoU'].append(iou)
        metrics['Dice'].append(dice)

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv("./data/results/segmentation_metrics.csv", index=False)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":
    results = pd.read_csv("./data/results/segmentation_metrics.csv")

    mean_iou = np.mean(results['IoU'])
    mean_dice = np.mean(results['Dice'])
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Dice: {mean_dice:.4f}")

    # Plot IoU per image "histogram"
    plt.figure(figsize=(10, 5))
    plt.bar(results['image'], results['IoU'], color='skyblue')
    plt.xticks(rotation=90)
    plt.xlabel('Image')
    plt.ylabel('IoU Score')
    plt.title('IoU Score per Image')
    plt.tight_layout()
    plt.savefig("./data/results/iou_per_image.png")

    # Plot Dice per image "histogram"
    plt.figure(figsize=(10, 5))
    plt.bar(results['image'], results['Dice'], color='salmon')
    plt.xticks(rotation=90)
    plt.xlabel('Image')
    plt.ylabel('Dice Score')
    plt.title('Dice Score per Image')
    plt.tight_layout()
    plt.savefig("./data/results/dice_per_image.png")

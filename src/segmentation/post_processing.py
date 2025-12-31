import numpy as np
import cv2

def hysteresis_thresholding(img: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Apply hysteresis thresholding to the input image.
    
    Parameters
    ----------
    :param img: Image to threshold
    :type img: np.ndarray
    :param low: Low percentile value
    :type low: float
    :param high: High percentile value
    :type high: float

    Returns
    -------
    :return: Thresholded image (0/1)
    :rtype: np.ndarray
    """
    high = np.percentile(img, 98)
    low  = np.percentile(img, 77)

    strong = (img >= high).astype(np.uint8)
    weak   = (img >= low).astype(np.uint8)

    kernel = np.ones((3,3), np.uint8)

    prev = np.zeros_like(strong)
    curr = strong.copy()

    while not np.array_equal(curr, prev):
        prev = curr
        curr = cv2.dilate(curr, kernel)
        curr = curr & weak
    return curr

def remove_border(img: np.ndarray, mask: np.ndarray, border_width: int) -> np.ndarray:
    """
    Remove border regions from the image using distance transform on the mask.

    Parameters
    ----------
    img : ndarray
        Input image (grayscale).
    mask : ndarray
        Binary mask (0/1) indicating the region of interest.
    border_width : int
        Width of the border to remove (in pixels).

    Returns
    -------
    preprocessed_img : ndarray
        Image with border regions removed (set to zero).
    """
    # Distance transform
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, maskSize=5)

    # Create border mask
    mask_border_bin = (dist_transform <= border_width).astype(np.uint8)
    mask_interior = (mask & (1 - mask_border_bin)).astype(np.uint8)
    mask_interior_255 = (mask_interior * 255).astype(np.uint8)

    # Apply interior mask to image
    borderless_img = cv2.bitwise_and(img, img, mask=mask_interior_255)

    return borderless_img

def remove_small_components(img: np.ndarray, min_area: int) -> np.ndarray:
    """
    Remove small connected components from a binary image.

    Parameters
    ----------
    img : ndarray
        Input binary image (0/1).
    min_area : int
        Minimum area threshold. Components smaller than this will be removed.

    Returns
    -------
    cleaned_img : ndarray
        Binary image with small components removed (0/1).
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        img, connectivity=8
    )

    cleaned_img = np.zeros_like(img)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned_img[labels == i] = 1

    return cleaned_img

def denoise_using_scalemap(seg: np.ndarray, scale_map: np.ndarray, min_scale: float, max_scale: float) -> np.ndarray:
    """
    Suppress noise in the segmentation using the scale map.

    Parameters
    ----------
    seg : ndarray
        Input binary segmentation image (0/1).
    scale_map : ndarray
        Scale map corresponding to the segmentation.
    min_scale : float
        Minimum scale threshold.
    max_scale : float
        Maximum scale threshold.

    Returns
    -------
    cleaned_seg : ndarray
        Binary segmentation image with noise suppressed (0/1).
    """
    scale_mask = (scale_map >= min_scale) & (scale_map <= max_scale)
    cleaned_seg = (seg & scale_mask).astype(np.uint8)

    return cleaned_seg

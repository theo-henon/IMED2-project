import cv2
import numpy as np


def _ensure_odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


def sobel_hessian_2d(img: np.ndarray, sigma: float, border_type=cv2.BORDER_REPLICATE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute second-order derivatives using Sobel operator.

    Parameters
    ----------
    img : ndarray
        Input image (grayscale)
    sigma : float
        Scale (sigma) used for Gaussian smoothing before derivative computation.
    Returns
    -------
    I_xx : ndarray
        Second derivative w.r.t x
    I_yy : ndarray
        Second derivative w.r.t y
    I_xy : ndarray
        Mixed second derivative
    """
    I_xx = cv2.Sobel(img, cv2.CV_64F, 2, 0, ksize=3, scale=1, borderType=border_type)
    I_yy = cv2.Sobel(img, cv2.CV_64F, 0, 2, ksize=3, scale=1, borderType=border_type)
    I_xy = cv2.Sobel(img, cv2.CV_64F, 1, 1, ksize=3, scale=1, borderType=border_type)

    # scale normalization (Frangi): multiply Hessian by sigma^2
    I_xx *= (sigma ** 2)
    I_yy *= (sigma ** 2)
    I_xy *= (sigma ** 2)

    return I_xx, I_yy, I_xy

def hessian_eigenvalues_2d(I_xx: np.ndarray, I_yy: np.ndarray, I_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute eigenvalues of 2D Hessian matrix at each pixel.

    Parameters
    ----------
    I_xx : ndarray
        Second derivative w.r.t x
    I_yy : ndarray
        Second derivative w.r.t y
    I_xy : ndarray
        Mixed second derivative

    Returns
    -------
    lambda1 : ndarray
        First eigenvalue (smallest in absolute value)
    lambda2 : ndarray
        Second eigenvalue (largest in absolute value)
    """
    tmp = np.sqrt(((I_xx - I_yy) * 0.5) ** 2 + I_xy ** 2)
    trace_half = 0.5 * (I_xx + I_yy)
    lambda1 = trace_half - tmp
    lambda2 = trace_half + tmp
    return lambda1, lambda2


def frangi_2d_filter(img,
                     sigmas=np.linspace(1, 5, 5),
                     beta=0.5,
                     c=15,
                     normalize=True):
    """
    Frangi 2D vesselness filter (approximation via Gaussian blur + Sobel-based Hessian).

    Parameters
    ----------
    img : ndarray
        Input image (grayscale)
    sigmas : iterable of float
        Scales (sigma values) at which to compute the filter.
    beta : float
        Frangi parameter controlling sensitivity to blob-like structures (default 0.5).
    c : float
        Frangi parameter controlling sensitivity to background noise (default 15).
    normalize : bool
        If True, return vesselness normalized to [0,1].

    Returns
    -------
    vesselness : ndarray (float64)
        Vesselness image (same shape as input), values in [0,1] if normalize=True.
    scale_map : ndarray (float64)
        Map of scale that produced the max response per pixel (returned if return_scale is True).
    """
    img_gray = img.astype(np.float64)

    # scale intensities to [0,255] if the input is in [0,1]
    if img_gray.max() <= 1.0:
        img_gray = img_gray * 255.0

    rows, cols = img_gray.shape
    vesselness_max = np.zeros((rows, cols), dtype=np.float64)
    scale_map = np.zeros((rows, cols), dtype=np.float64)

    # constants
    beta_sq = 2 * (beta ** 2)
    c_sq = 2 * (c ** 2)

    for sigma in sigmas:
        # blur with Gaussian of sigma
        ksize = _ensure_odd(6 * sigma + 1)
        img_blur = cv2.GaussianBlur(img_gray, (ksize, ksize), sigmaX=sigma, sigmaY=sigma,
                                    borderType=cv2.BORDER_REPLICATE)

        # compute second derivatives via Sobel on the blurred image, and sigma-normalize
        I_xx, I_yy, I_xy = sobel_hessian_2d(img_blur, sigma=sigma, border_type=cv2.BORDER_REPLICATE)

        lambda1, lambda2 = hessian_eigenvalues_2d(I_xx, I_yy, I_xy)

        # ensure |lambda1| <= |lambda2| by swapping where necessary
        # compute absolute values
        abs_l1 = np.abs(lambda1)
        abs_l2 = np.abs(lambda2)
        swap_mask = abs_l1 > abs_l2
        if np.any(swap_mask):
            l1 = lambda1.copy()
            l2 = lambda2.copy()
            lambda1[swap_mask] = l2[swap_mask]
            lambda2[swap_mask] = l1[swap_mask]
            abs_l1 = np.abs(lambda1)
            abs_l2 = np.abs(lambda2)

        # Frangi vesselness formula
        # Rb = |lambda1| / |lambda2|
        # S = sqrt(lambda1^2 + lambda2^2)
        # vesselness = exp(-(Rb^2) / (2*beta^2)) * (1 - exp(-(S^2) / (2*c^2)))
        eps = 1e-12  # to avoid division by zero
        Rb = abs_l1 / (abs_l2 + eps)
        S = np.sqrt(lambda1 ** 2 + lambda2 ** 2)
        vesselness = np.exp(-(Rb ** 2) / beta_sq) * (1.0 - np.exp(-(S ** 2) / c_sq))

        # Set vesselness to zero where lambda2 is positive
        vesselness[lambda2 <= 0] = 0

        # keep maximum response across scales
        mask_better = vesselness > vesselness_max
        if np.any(mask_better):
            vesselness_max[mask_better] = vesselness[mask_better]
            scale_map[mask_better] = sigma

    # normalize to [0,1] if requested
    if normalize:
        vmax = vesselness_max.max()
        if vmax > 0:
            vesselness_max = vesselness_max / vmax

    return vesselness_max, scale_map

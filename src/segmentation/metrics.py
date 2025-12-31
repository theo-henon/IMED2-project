import numpy as np

def mse_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Mean Squared Error (MSE) between ground truth and predicted masks.

    Parameters
    ----------
    y_true : ndarray
        Ground truth binary mask.
    y_pred : ndarray
        Predicted binary mask.

    Returns
    -------
    mse : float
        Mean Squared Error score.
    """
    mse = np.mean((y_true - y_pred) ** 2)
    return mse

def iou_score(y_true : np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Intersection over Union (IoU) score between ground truth and predicted masks.

    Parameters
    ----------
    y_true : ndarray
        Ground truth binary mask.
    y_pred : ndarray
        Predicted binary mask.

    Returns
    -------
    iou : float
        Intersection over Union score.
    """
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    iou = intersection / union
    return iou

def dice_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Dice Coefficient between ground truth and predicted masks.

    Parameters
    ----------
    y_true : ndarray
        Ground truth binary mask.
    y_pred : ndarray
        Predicted binary mask.

    Returns
    -------
    dice : float
        Dice Coefficient score.
    """
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(y_true, y_pred).sum()
    size_sum = y_true.sum() + y_pred.sum()

    if size_sum == 0:
        return 1.0 if intersection == 0 else 0.0

    dice = (2.0 * intersection) / size_sum
    return dice

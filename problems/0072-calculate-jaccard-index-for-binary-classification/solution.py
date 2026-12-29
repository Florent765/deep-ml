import torch

def jaccard_index(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """
    Calculate the Jaccard Index for binary classification.

    Args:
        y_true: Binary tensor of true labels.
        y_pred: Binary tensor of predicted labels.

    Returns:
        Jaccard Index as a float rounded to 3 decimal places.
    """
    # Write your code here
    y_true = y_true.bool()
    y_pred = y_pred.bool()

    intersection = (y_true & y_pred).sum().item()
    union = (y_true | y_pred).sum().item()

    if union == 0:
        return 0.0
    
    return round(intersection / union, 3)
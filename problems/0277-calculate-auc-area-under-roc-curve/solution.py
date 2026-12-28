import numpy as np

def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    if P == 0 or N == 0:
        return 0

    auc = 0
    prev_tpr, prev_fpr = 0.0, 0.0
    for t in np.unique(y_scores)[::-1]:
        pred_pos = y_scores >= t

        tpr = np.sum(pred_pos & (y_true == 1)) / P
        fpr = np.sum(pred_pos & (y_true == 0)) / N

        auc += (tpr + prev_tpr) * (fpr - prev_fpr) / 2

        prev_tpr, prev_fpr = tpr, fpr

    return float(auc)
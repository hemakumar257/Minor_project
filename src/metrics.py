import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, mean_squared_error

def compute_regression_metrics(true_val, pred_val):
    true_val = np.array(true_val)
    pred_val = np.array(pred_val)
    
    if len(true_val) == 0:
        return {'mae': 0.0, 'rmse': 0.0}
        
    mae = mean_absolute_error(true_val, pred_val)
    rmse = np.sqrt(mean_squared_error(true_val, pred_val))
    return {'mae': mae, 'rmse': rmse}

def compute_classification_metrics(true_val, pred_val, is_binary=True):
    true_val = np.array(true_val)
    pred_val = np.array(pred_val)
    
    if len(true_val) == 0:
        return {'f1': 0.0, 'accuracy': 0.0}
    
    if is_binary:
        # pred_val are logits or probabilities, need to threshold
        preds = (pred_val > 0.5).astype(int)
        f1 = f1_score(true_val, preds, average='binary', zero_division=0)
    else:
        # pred_val are logits or class predictions
        if pred_val.ndim > 1 and pred_val.shape[1] > 1:
            preds = np.argmax(pred_val, axis=1)
        else:
            preds = pred_val
        f1 = f1_score(true_val, preds, average='weighted', zero_division=0)
        
    acc = accuracy_score(true_val, preds)
    return {'f1': f1, 'accuracy': acc}

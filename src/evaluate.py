import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, f1_score, accuracy_score

def evaluate_regression(model, dataloader, device):
    """
    Evaluates regression performance (SBP, DBP).
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs, task='regression')
            
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    mae = mean_absolute_error(all_targets, all_preds)
    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    r2 = r2_score(all_targets, all_preds)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'preds': all_preds,
        'targets': all_targets
    }

def evaluate_classification(model, dataloader, device):
    """
    Evaluates classification performance (Stress, Activity).
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs, task='classification')
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='weighted')
    
    return {
        'accuracy': acc,
        'f1_weighted': f1,
        'preds': np.array(all_preds),
        'targets': np.array(all_targets)
    }

if __name__ == "__main__":
    # Test metrics with dummy data
    y_true = np.array([[120, 80], [125, 82], [118, 78]])
    y_pred = np.array([[122, 79], [124, 83], [117, 77]])
    
    mae = mean_absolute_error(y_true, y_pred)
    print(f"Test MAE: {mae:.2f}")

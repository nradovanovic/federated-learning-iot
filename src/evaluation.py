import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from typing import Dict, List, Tuple, Optional
import torch.nn as nn


class MetricsCalculator:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
    
    def calculate_reconstruction_error(self, model: nn.Module, dataloader: torch.utils.data.DataLoader, 
                                      device: torch.device) -> np.ndarray:
        model.eval()
        errors = []
        
        with torch.no_grad():
            for batch in dataloader:
                # Handle tuple (inputs, labels) or just inputs
                if isinstance(batch, tuple):
                    inputs = batch[0]  # Get first element (inputs)
                else:
                    inputs = batch
                
                # inputs should already be a tensor from DataLoader
                # But ensure it's a tensor and not a list
                if isinstance(inputs, list):
                    # This shouldn't happen with DataLoader, but handle it
                    inputs = inputs[0] if len(inputs) > 0 else None
                    if inputs is None:
                        continue
                
                if not isinstance(inputs, torch.Tensor):
                    continue  # Skip if not a tensor
                
                inputs = inputs.to(device)
                error = model.get_reconstruction_error(inputs)
                errors.extend(error.cpu().numpy())
        
        return np.array(errors)
    
    def predict_anomalies(self, reconstruction_errors: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        if threshold is None:
            threshold = self.threshold
        
        threshold_value = np.percentile(reconstruction_errors, (1 - threshold) * 100)
        predictions = (reconstruction_errors > threshold_value).astype(int)
        return predictions
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_scores: Optional[np.ndarray] = None) -> Dict[str, float]:
        metrics = {}
        
        metrics['precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        metrics['precision_binary'] = precision_score(y_true, y_pred, average='binary', zero_division=0)
        metrics['recall_binary'] = recall_score(y_true, y_pred, average='binary', zero_division=0)
        metrics['f1_binary'] = f1_score(y_true, y_pred, average='binary', zero_division=0)
        
        if y_scores is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
            except ValueError:
                metrics['roc_auc'] = 0.0
        
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['tn'] = int(cm[0, 0])
        metrics['fp'] = int(cm[0, 1])
        metrics['fn'] = int(cm[1, 0])
        metrics['tp'] = int(cm[1, 1])
        
        return metrics
    
    def evaluate_model(self, model: nn.Module, dataloader: torch.utils.data.DataLoader, 
                      labels: Optional[np.ndarray], device: torch.device,
                      threshold: Optional[float] = None) -> Dict[str, float]:
        reconstruction_errors = self.calculate_reconstruction_error(model, dataloader, device)
        
        if labels is not None:
            predictions = self.predict_anomalies(reconstruction_errors, threshold)
            metrics = self.calculate_metrics(labels, predictions, reconstruction_errors)
            metrics['reconstruction_error_mean'] = float(np.mean(reconstruction_errors))
            metrics['reconstruction_error_std'] = float(np.std(reconstruction_errors))
            return metrics
        else:
            return {
                'reconstruction_error_mean': float(np.mean(reconstruction_errors)),
                'reconstruction_error_std': float(np.std(reconstruction_errors)),
                'reconstruction_error_min': float(np.min(reconstruction_errors)),
                'reconstruction_error_max': float(np.max(reconstruction_errors)),
            }
    
    def find_optimal_threshold(self, reconstruction_errors: np.ndarray, labels: np.ndarray) -> float:
        thresholds = np.linspace(0, 1, 100)
        best_threshold = 0.5
        best_f1 = 0.0
        
        for threshold in thresholds:
            threshold_value = np.percentile(reconstruction_errors, (1 - threshold) * 100)
            predictions = (reconstruction_errors > threshold_value).astype(int)
            f1 = f1_score(labels, predictions, average='binary', zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold


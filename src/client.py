import torch
import torch.nn as nn
from flwr.client import NumPyClient
import numpy as np
from typing import Dict, List, Tuple, Optional

from src.model import create_model
from src.data_loader import NetworkTrafficDataset
from torch.utils.data import DataLoader

np.seterr(all='ignore')

if not hasattr(np, '__version__'):
    import numpy
    np = numpy


class FederatedClient(NumPyClient):
    def __init__(self, cid: int, train_data: Tuple[np.ndarray, Optional[np.ndarray]], 
                 val_data: Tuple[np.ndarray, Optional[np.ndarray]], config: dict, device: torch.device):
        self.cid = cid
        self.config = config
        self.device = device
        
        self.train_features, self.train_labels = train_data
        self.val_features, self.val_labels = val_data
        
        self.model = create_model(config, device)
        self.criterion = nn.MSELoss()
        
        optimizer_name = config['training']['optimizer'].lower()
        if optimizer_name == 'adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=config['training']['learning_rate'],
                weight_decay=config['training']['weight_decay']
            )
        
        self.train_loader = self._create_dataloader(self.train_features, self.train_labels, shuffle=True)
        self.val_loader = self._create_dataloader(self.val_features, self.val_labels, shuffle=False)
    
    def _create_dataloader(self, features: np.ndarray, labels: Optional[np.ndarray], shuffle: bool) -> DataLoader:
        dataset = NetworkTrafficDataset(features, labels, window_size=self.config['data']['window_size'])
        return DataLoader(
            dataset, 
            batch_size=self.config['training']['batch_size'], 
            shuffle=shuffle
        )
    
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        import numpy
        params = []
        for _, val in self.model.state_dict().items():
            tensor = val.detach().cpu()
            if tensor.requires_grad:
                tensor = tensor.detach()
            params.append(tensor.numpy())
        return params
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=False)
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        
        self.model.train()
        num_epochs = self.config['training']['local_epochs']
        
        for epoch in range(num_epochs):
            total_loss = 0.0
            num_batches = 0
            
            for batch in self.train_loader:
                if isinstance(batch, tuple):
                    inputs, _ = batch
                else:
                    inputs = batch
                
                inputs = inputs.to(self.device)
                
                # Ensure inputs have correct shape for model
                # Model expects (batch, seq_len, features) or (batch, features)
                # If window_size > 1, inputs should be (batch, window_size, features)
                # If window_size = 1, inputs should be (batch, features)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, inputs)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        
        return self.get_parameters({}), len(self.train_features), {"loss": avg_loss}
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        
        self.model.eval()
        total_loss = 0.0
        num_samples = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                if isinstance(batch, tuple):
                    inputs, _ = batch
                else:
                    inputs = batch
                
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, inputs)
                
                batch_size = inputs.size(0)
                total_loss += loss.item() * batch_size
                num_samples += batch_size
        
        avg_loss = total_loss / max(num_samples, 1)
        
        metrics = {
            "loss": avg_loss,
            "num_samples": num_samples
        }
        
        return float(avg_loss), num_samples, metrics


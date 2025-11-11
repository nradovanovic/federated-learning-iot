import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
import os
from typing import Tuple, List, Optional


class NetworkTrafficDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: Optional[np.ndarray] = None, window_size: int = 1):
        # Make array writable to avoid PyTorch warning
        if not features.flags.writeable:
            features = features.copy()
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels) if labels is not None else None
        self.window_size = window_size
        
    def __len__(self):
        return len(self.features) - self.window_size + 1 if self.window_size > 1 else len(self.features)
    
    def __getitem__(self, idx):
        if self.window_size > 1:
            window = self.features[idx:idx+self.window_size]  # Shape: (window_size, features)
            # Return as sequence, not flattened
            if self.labels is not None:
                return window, self.labels[idx + self.window_size - 1]
            return window
        else:
            sample = self.features[idx]
            if self.labels is not None:
                return sample, self.labels[idx]
            return sample


class DataPreprocessor:
    def __init__(self, config: dict, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.is_fitted = False
        
    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        exclude_cols = ['pkSeqID', 'stime', 'ltime', 'saddr', 'daddr', 'attack', 'category', 'subcategory']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols
    
    def _encode_categorical(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        df_encoded = df.copy()
        categorical_cols = ['flgs', 'proto', 'state']
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        
        return df_encoded
    
    def load_dataset(self, file_path: str, has_labels: bool = False) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        df = pd.read_csv(file_path)
        
        if 'flgs_' in df.columns and 'flgs' not in df.columns:
            df = df.rename(columns={'flgs_': 'flgs'})
        
        if has_labels and 'attack' in df.columns:
            labels = (df['attack'] != 0).astype(int)
            return df, labels
        else:
            return df, None
    
    def preprocess(self, df: pd.DataFrame, fit_scaler: bool = False) -> np.ndarray:
        if 'flgs_' in df.columns and 'flgs' not in df.columns:
            df = df.rename(columns={'flgs_': 'flgs'})
        
        if self.feature_columns is None:
            self.feature_columns = self._get_feature_columns(df)
        else:
            current_cols = self._get_feature_columns(df)
            if set(current_cols) != set(self.feature_columns):
                self.feature_columns = current_cols
        
        df_encoded = self._encode_categorical(df, self.feature_columns)
        features = df_encoded[self.feature_columns].values
        
        if fit_scaler or not self.is_fitted:
            features = self.scaler.fit_transform(features)
            self.is_fitted = True
        else:
            features = self.scaler.transform(features)
        
        return features
    
    def split_data(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> Tuple[np.ndarray, ...]:
        if labels is not None:
            X_train, X_temp, y_train, y_temp = train_test_split(
                features, labels, 
                test_size=(1 - self.config['train_split']), 
                random_state=self.random_seed,
                stratify=labels
            )
            val_size = self.config['val_split'] / (self.config['val_split'] + self.config['test_split'])
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp,
                test_size=(1 - val_size),
                random_state=self.random_seed,
                stratify=y_temp
            )
            return X_train, X_val, X_test, y_train, y_val, y_test
        else:
            split_idx1 = int(len(features) * self.config['train_split'])
            split_idx2 = int(len(features) * (self.config['train_split'] + self.config['val_split']))
            return features[:split_idx1], features[split_idx1:split_idx2], features[split_idx2:]
    
    def assign_to_clients(self, features: np.ndarray, num_clients: int, labels: Optional[np.ndarray] = None) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
        np.random.seed(self.random_seed)
        indices = np.arange(len(features))
        np.random.shuffle(indices)
        
        client_data = []
        samples_per_client = len(features) // num_clients
        
        for i in range(num_clients):
            start_idx = i * samples_per_client
            end_idx = (i + 1) * samples_per_client if i < num_clients - 1 else len(features)
            client_indices = indices[start_idx:end_idx]
            
            client_features = features[client_indices]
            client_labels = labels[client_indices] if labels is not None else None
            client_data.append((client_features, client_labels))
        
        return client_data
    
    def create_dataloader(self, features: np.ndarray, labels: Optional[np.ndarray] = None, 
                         batch_size: int = 64, shuffle: bool = True, window_size: int = 1) -> DataLoader:
        dataset = NetworkTrafficDataset(features, labels, window_size)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


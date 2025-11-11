import argparse
import yaml
import torch
import numpy as np
import pickle
from pathlib import Path
import sys
import subprocess
import time
import os

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DataPreprocessor
from src.client import FederatedClient
from src.server import create_strategy, get_server_config
from src.evaluation import MetricsCalculator
import flwr as fl


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Run federated learning experiment")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Preprocessed data directory")
    parser.add_argument("--num-clients", type=int, default=None, help="Override number of clients")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/auto)")
    
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.num_clients:
        config['federated']['num_clients'] = args.num_clients
    
    seed = config['reproducibility']['seed']
    set_seed(seed)
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    data_dir = Path(args.data_dir)
    
    if not data_dir.exists():
        print(f"Preprocessed data not found at {data_dir}")
        print("Please run preprocessing first: python scripts/preprocess_data.py")
        return
    
    with open(data_dir / "preprocessor.pkl", 'rb') as f:
        preprocessor = pickle.load(f)
    
    num_clients = config['federated']['num_clients']
    
    print(f"Loading data for {num_clients} clients...")
    
    client_data = []
    for i in range(num_clients):
        client_dir = data_dir / f"client_{i}"
        if not client_dir.exists():
            print(f"Warning: Client {i} data not found, skipping...")
            continue
        
        train_features = np.load(client_dir / "train_features.npy")
        
        split_idx = int(len(train_features) * config['data']['train_split'])
        val_features = train_features[split_idx:]
        train_features = train_features[:split_idx]
        
        client_data.append((train_features, None, val_features, None))
    
    print(f"Loaded data for {len(client_data)} clients")
    
    def client_fn(cid: str):
        import numpy as np
        import torch
        
        client_id = int(cid)
        if client_id >= len(client_data):
            return None
        
        train_features, train_labels, val_features, val_labels = client_data[client_id]
        
        client = FederatedClient(
            cid=client_id,
            train_data=(train_features, train_labels),
            val_data=(val_features, val_labels),
            config=config,
            device=device
        )
        
        return client.to_client()
    
    strategy = create_strategy(config)
    server_config = get_server_config(config)
    
    print("Starting federated learning simulation...")
    print(f"Number of clients: {len(client_data)}")
    print(f"Number of rounds: {config['federated']['num_rounds']}")
    print(f"Local epochs per round: {config['training']['local_epochs']}")
    print(f"Window size: {config['data']['window_size']}")
    print("\nTraining in progress... (This may take 10-30 minutes on CPU)")
    print("="*60)
    
    from datetime import datetime
    start_time = datetime.now()
    
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=len(client_data),
        config=server_config,
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Total time: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    print("="*60)
    
    print("Saving final model...")
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    
    # Get the final aggregated parameters and create a model to save
    # Create a fresh client to access the model
    final_client_wrapper = client_fn("0")
    if final_client_wrapper:
        # Access the underlying NumPyClient
        if hasattr(final_client_wrapper, 'numpy_client'):
            final_client = final_client_wrapper.numpy_client
        elif hasattr(final_client_wrapper, '_numpy_client'):
            final_client = final_client_wrapper._numpy_client
        else:
            # Try direct access
            final_client = final_client_wrapper
        
        if hasattr(final_client, 'model'):
            model_path = model_dir / "federated_model.pth"
            torch.save(final_client.model.state_dict(), model_path)
            print(f"Model saved to {model_path}")
        else:
            print("Warning: Could not access model to save. Model may not be saved.")
    else:
        print("Warning: Could not create client to save model")
    
    print("\nNext steps:")
    print("1. Evaluate the model: python scripts/evaluate_model.py")
    print("2. Visualize results: jupyter notebook notebooks/visualization.ipynb")


if __name__ == "__main__":
    main()


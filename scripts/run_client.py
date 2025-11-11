import argparse
import yaml
import torch
import numpy as np
import pickle
from pathlib import Path
import sys
import flwr as fl

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DataPreprocessor
from src.client import FederatedClient


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Run federated learning client")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Preprocessed data directory")
    parser.add_argument("--cid", type=int, required=True, help="Client ID")
    parser.add_argument("--server-address", type=str, default="localhost:8080", help="Server address")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/auto)")
    
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    seed = config['reproducibility']['seed']
    set_seed(seed)
    
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Client {args.cid} using device: {device}")
    
    data_dir = Path(args.data_dir)
    
    if not data_dir.exists():
        print(f"Preprocessed data not found at {data_dir}")
        print("Please run preprocessing first: python scripts/preprocess_data.py")
        return
    
    with open(data_dir / "preprocessor.pkl", 'rb') as f:
        preprocessor = pickle.load(f)
    
    client_dir = data_dir / f"client_{args.cid}"
    if not client_dir.exists():
        print(f"Client {args.cid} data not found")
        return
    
    train_features = np.load(client_dir / "train_features.npy")
    
    split_idx = int(len(train_features) * config['data']['train_split'])
    val_features = train_features[split_idx:]
    train_features = train_features[:split_idx]
    
    client = FederatedClient(
        cid=args.cid,
        train_data=(train_features, None),
        val_data=(val_features, None),
        config=config,
        device=device
    )
    
    print(f"Client {args.cid} connecting to server at {args.server_address}")
    
    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client
    )


if __name__ == "__main__":
    main()


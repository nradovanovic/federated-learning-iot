import argparse
import yaml
import torch
import numpy as np
import pickle
from pathlib import Path
import sys
from typing import List
import copy

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DataPreprocessor
from src.client import FederatedClient
from src.server import create_strategy, get_server_config
import flwr as fl


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SimpleClientProxy:
    def __init__(self, client: FederatedClient):
        self.client = client
    
    def get_parameters(self, config=None):
        return self.client.get_parameters(config or {})
    
    def fit(self, parameters, config=None):
        return self.client.fit(parameters, config or {})
    
    def evaluate(self, parameters, config=None):
        return self.client.evaluate(parameters, config or {})


def aggregate_parameters(fit_results: List, strategy):
    from flwr.common import FitRes, Parameters
    from flwr.server.strategy import aggregate
    
    fit_res_list = []
    for params, num_samples, metrics in fit_results:
        fit_res = FitRes(
            parameters=Parameters(tensors=params, tensor_type="numpy.ndarray"),
            num_examples=num_samples,
            metrics=metrics
        )
        fit_res_list.append(fit_res)
    
    aggregated = strategy.aggregate_fit(0, fit_res_list, [])
    if aggregated and aggregated.parameters:
        return aggregated.parameters.tensors
    return fit_results[0][0] if fit_results else None


def run_federated_round(clients: List[FederatedClient], strategy, round_num: int, num_rounds: int, current_parameters: List):
    print(f"\n{'='*60}")
    print(f"Round {round_num + 1}/{num_rounds}")
    print(f"{'='*60}")
    
    num_selected = min(strategy.min_fit_clients, len(clients))
    selected_clients = clients[:num_selected]
    
    parameters = current_parameters
    if parameters is None:
        parameters = selected_clients[0].get_parameters({})
    
    fit_results = []
    for i, client in enumerate(selected_clients):
        print(f"  Training client {i}...", end=" ", flush=True)
        params, num_samples, metrics = client.fit(parameters, {})
        fit_results.append((params, num_samples, metrics))
        print(f"Loss: {metrics.get('loss', 0):.4f}")
    
    parameters = aggregate_parameters(fit_results, strategy)
    
    eval_results = []
    total_loss = 0.0
    total_samples = 0
    for i, client in enumerate(selected_clients):
        loss, num_samples, metrics = client.evaluate(parameters, {})
        eval_results.append((loss, num_samples, metrics))
        total_loss += loss * num_samples
        total_samples += num_samples
    
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    print(f"  Aggregated validation loss: {avg_loss:.4f}")
    
    return parameters


def main():
    parser = argparse.ArgumentParser(description="Run federated learning experiment (Windows-compatible)")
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
    
    clients = []
    for i in range(num_clients):
        client_dir = data_dir / f"client_{i}"
        if not client_dir.exists():
            print(f"Warning: Client {i} data not found, skipping...")
            continue
        
        train_features = np.load(client_dir / "train_features.npy")
        
        split_idx = int(len(train_features) * config['data']['train_split'])
        val_features = train_features[split_idx:]
        train_features = train_features[:split_idx]
        
        client = FederatedClient(
            cid=i,
            train_data=(train_features, None),
            val_data=(val_features, None),
            config=config,
            device=device
        )
        clients.append(client)
    
    print(f"Loaded {len(clients)} clients")
    
    strategy = create_strategy(config)
    num_rounds = config['federated']['num_rounds']
    
    print(f"\nStarting federated learning (Windows-compatible, no Ray)...")
    print(f"Number of clients: {len(clients)}")
    print(f"Number of rounds: {num_rounds}")
    
    final_parameters = None
    
    for round_num in range(num_rounds):
        try:
            final_parameters = run_federated_round(clients, strategy, round_num, num_rounds, final_parameters)
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user")
            break
        except Exception as e:
            print(f"\nError in round {round_num + 1}: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    print("\n" + "="*60)
    print("Training completed!")
    print("="*60)
    
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    
    if final_parameters and len(clients) > 0:
        clients[0].set_parameters(final_parameters)
        model_path = model_dir / "federated_model.pth"
        torch.save(clients[0].model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
    
    print("\nNext steps:")
    print("1. Evaluate the model: python scripts/evaluate_model.py")
    print("2. Visualize results: jupyter notebook notebooks/visualization.ipynb")


if __name__ == "__main__":
    main()


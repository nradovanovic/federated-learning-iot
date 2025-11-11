import flwr as fl
from flwr.server.strategy import FedAvg, FedProx
from flwr.common import Metrics
from typing import Dict, List, Tuple, Optional
import yaml
from datetime import datetime


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    total_samples = sum(num_samples for num_samples, _ in metrics)
    weighted_metrics = {}
    
    for num_samples, metric_dict in metrics:
        for key, value in metric_dict.items():
            if isinstance(value, (int, float)):
                if key not in weighted_metrics:
                    weighted_metrics[key] = 0.0
                weighted_metrics[key] += value * (num_samples / total_samples)
    
    return weighted_metrics


def on_fit_config_fn(server_round: int) -> Dict:
    """Return training configuration dict for each round."""
    return {
        "server_round": server_round,
    }


def on_evaluate_config_fn(server_round: int) -> Dict:
    """Return evaluation configuration dict for each round."""
    return {
        "server_round": server_round,
    }


def create_strategy(config: dict):
    aggregation_method = config['federated']['aggregation_method'].lower()
    
    strategy_config = {
        'fraction_fit': config['federated']['fraction_fit'],
        'fraction_evaluate': config['federated']['fraction_evaluate'],
        'min_fit_clients': config['federated']['min_fit_clients'],
        'min_evaluate_clients': config['federated']['min_evaluate_clients'],
        'min_available_clients': config['federated']['min_available_clients'],
        'evaluate_metrics_aggregation_fn': weighted_average,
    }
    
    if aggregation_method == "fedavg":
        strategy = FedAvg(**strategy_config)
    elif aggregation_method == "fedprox":
        mu = config.get('fedprox', {}).get('mu', 0.01)
        strategy = FedProx(proximal_mu=mu, **strategy_config)
    else:
        strategy = FedAvg(**strategy_config)
    
    return strategy


def get_server_config(config: dict):
    return fl.server.ServerConfig(num_rounds=config['federated']['num_rounds'])


if __name__ == "__main__":
    import sys
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    strategy = create_strategy(config)
    server_config = get_server_config(config)
    
    address = config['server']['address']
    port = config['server']['port']
    
    fl.server.start_server(
        server_address=f"{address}:{port}",
        config=server_config,
        strategy=strategy,
    )


import torch
import numpy as np
import yaml
from pathlib import Path
import pickle
import sys
import json
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from src.model import create_model
from src.data_loader import NetworkTrafficDataset
from src.evaluation import MetricsCalculator
from torch.utils.data import DataLoader


def main():
    config_path = "configs/config.yaml"
    model_path = Path("models/federated_model.pth")
    data_dir = Path("data/processed")
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    if not data_dir.exists():
        print(f"Error: Preprocessed data not found at {data_dir}")
        print("Please run: python scripts/preprocess_data.py")
        return
    
    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}")
        print("Please train the model first: python scripts/run_federated.py")
        return
    
    print("Loading test data...")
    iot_test_features = np.load(data_dir / "iot_test_features.npy")
    iot_test_labels = np.load(data_dir / "iot_test_labels.npy")
    
    print(f"IoT test samples: {len(iot_test_features)}")
    print(f"IoT attack rate: {iot_test_labels.mean():.2%}\n")
    
    print("Creating model...")
    model = create_model(config, device)
    
    print(f"Loading trained model from {model_path}...")
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    except RuntimeError as err:
        print("\nError while loading the model checkpoint:\n", err)
        print("\nThe saved model was likely trained with a different feature set.")
        print("Please re-run training (python scripts/run_federated.py) after preprocessing.")
        return

    model.eval()
    print("Model loaded successfully!\n")
    
    print("Preparing data loaders...")
    metrics_calc = MetricsCalculator(threshold=config['evaluation']['anomaly_threshold'])
    
    window_size = config['data']['window_size']
    
    iot_dataset = NetworkTrafficDataset(
        iot_test_features, 
        iot_test_labels, 
        window_size=window_size
    )
    iot_loader = DataLoader(
        iot_dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=False
    )
    
    # Align labels with windowed dataset
    if window_size > 1:
        iot_aligned_labels = iot_test_labels[window_size - 1:]
    else:
        iot_aligned_labels = iot_test_labels
    
    print("Evaluating on IoT test set...")
    iot_metrics = metrics_calc.evaluate_model(
        model, iot_loader, iot_aligned_labels, device
    )
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print("\n" + "-"*60)
    print("IoT Device Test Set Metrics:")
    print("-"*60)
    for key, value in iot_metrics.items():
        if key != 'confusion_matrix':
            if isinstance(value, float):
                print(f"  {key:25s}: {value:.4f}")
            else:
                print(f"  {key:25s}: {value}")
    if 'confusion_matrix' in iot_metrics:
        cm = np.array(iot_metrics['confusion_matrix'])
        print(f"\n  Confusion Matrix:")
        print(f"    {'':15s} Predicted")
        print(f"    {'':15s} Benign  Attack")
        print(f"    True Benign  {cm[0,0]:8d} {cm[0,1]:6d}")
        print(f"    True Attack  {cm[1,0]:8d} {cm[1,1]:6d}")
    
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    results_payload = {
        "generated_at_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "device": str(device),
        "federated_config": config.get("federated", {}),
        "training_config": config.get("training", {}),
        "evaluation_config": config.get("evaluation", {}),
        "metrics": iot_metrics,
    }

    json_path = results_dir / f"evaluation_results_{timestamp}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    if "confusion_matrix" in iot_metrics:
        cm_array = np.array(iot_metrics["confusion_matrix"], dtype=int)
        cm_path = results_dir / f"confusion_matrix_{timestamp}.csv"
        np.savetxt(cm_path, cm_array, fmt="%d", delimiter=",")

    print(f"\nResults saved to {json_path}")
    if "confusion_matrix" in iot_metrics:
        print(f"Confusion matrix saved to {cm_path}")

    print("\n" + "="*60)
    print("Evaluation complete!")
    print("="*60)
    print("\nFor visualizations, run: jupyter notebook notebooks/visualization.ipynb")


if __name__ == "__main__":
    main()


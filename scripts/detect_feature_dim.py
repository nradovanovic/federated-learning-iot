import pandas as pd
from pathlib import Path
import yaml


def detect_feature_dim(dataset_path: str) -> int:
    exclude_cols = ['pkSeqID', 'stime', 'ltime', 'saddr', 'daddr', 'attack', 'category', 'subcategory']
    
    df = pd.read_csv(dataset_path, nrows=1)
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    return len(feature_cols)


def main():
    config_path = "configs/config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    data_config = config['data']
    dataset_path = Path(data_config['dataset_path'])
    
    iot_train_path = dataset_path / data_config['iot_train']
    
    if iot_train_path.exists():
        feature_dim = detect_feature_dim(str(iot_train_path))
        print(f"Detected feature dimension: {feature_dim}")
        
        if config['model']['input_dim'] != feature_dim:
            print(f"Warning: Config has input_dim={config['model']['input_dim']}, but detected {feature_dim}")
            print("Consider updating config.yaml with the correct input_dim")
        else:
            print("Feature dimension matches config.")
    else:
        print(f"Dataset not found at {iot_train_path}")
        print("Please download the dataset first.")


if __name__ == "__main__":
    main()


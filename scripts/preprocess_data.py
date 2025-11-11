import argparse
import yaml
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data_loader import DataPreprocessor

COLUMNS_TO_REMOVE = {
    "pkSeqID",
    "seq",
    "state_number",
    "sbytes",
    "dbytes",
    "sum",
    "spkts",
    "dpkts",
    "srate",
    "drate",
    "TnBPSrcIP",
    "TnBPDstIP",
    "TnP_PSrcIP",
    "TnP_PDstIP",
    "TnP_PerProto",
    "TnP_Per_Dport",
    "AR_P_Proto_P_SrcIP",
    "AR_P_Proto_P_DstIP",
    "N_IN_Conn_P_DstIP",
    "N_IN_Conn_P_SrcIP",
    "AR_P_Proto_P_Sport",
    "AR_P_Proto_P_Dport",
    "Pkts_P_State_P_Protocol_P_DestIP",
    "Pkts_P_State_P_Protocol_P_SrcIP",
    "stime",
    "flgs_number",
}

METADATA_COLUMNS = {"attack", "category", "subcategory"}


def identify_columns_to_drop(df: pd.DataFrame) -> set:
    drop_cols = {col for col in COLUMNS_TO_REMOVE if col in df.columns}
    drop_cols.update(col for col in df.columns if df[col].nunique() <= 1)
    return drop_cols


def main():
    parser = argparse.ArgumentParser(description="Preprocess FTARL IDS datasets")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_config = config['data']
    dataset_path = Path(data_config['dataset_path'])
    random_seed = config['reproducibility']['seed']
    
    preprocessor = DataPreprocessor(data_config, random_seed=random_seed)
    
    print("Loading IoT training dataset...")
    iot_train_df, _ = preprocessor.load_dataset(
        dataset_path / data_config['iot_train'],
        has_labels=False
    )

    print("Cleaning IoT training data (removing leak/constant features)...")
    train_drop_cols = identify_columns_to_drop(iot_train_df)
    iot_train_df = iot_train_df.drop(columns=list(train_drop_cols), errors='ignore')
    iot_train_df = iot_train_df.drop_duplicates()

    print("Preprocessing IoT training data...")
    iot_train_features = preprocessor.preprocess(iot_train_df, fit_scaler=True)

    print("Loading IoT testing dataset...")
    iot_test_df, iot_test_labels = preprocessor.load_dataset(
        dataset_path / data_config['iot_test'],
        has_labels=True
    )

    print("Cleaning IoT testing data (removing leak/constant features)...")
    test_drop_cols = identify_columns_to_drop(iot_test_df) - METADATA_COLUMNS
    combined_drop_cols = (train_drop_cols | test_drop_cols) - METADATA_COLUMNS
    iot_train_df = iot_train_df.drop(columns=list(combined_drop_cols), errors='ignore')
    iot_test_df = iot_test_df.drop(columns=list(combined_drop_cols), errors='ignore')
    iot_test_df = iot_test_df.drop_duplicates()

    print("Preprocessing IoT testing data...")
    iot_test_features = preprocessor.preprocess(iot_test_df, fit_scaler=False)

    print("Splitting IoT data...")
    iot_X_train, iot_X_val, iot_X_test = preprocessor.split_data(iot_train_features)

    print("Assigning data to clients...")
    num_clients = config['federated']['num_clients']
    all_client_data = preprocessor.assign_to_clients(iot_X_train, num_clients)
    
    print(f"Created {len(all_client_data)} clients")
    
    print("Saving preprocessed data...")
    
    for i, (client_features, _) in enumerate(all_client_data):
        client_dir = output_dir / f"client_{i}"
        client_dir.mkdir(exist_ok=True)
        np.save(client_dir / "train_features.npy", client_features)
    
    np.save(output_dir / "iot_test_features.npy", iot_test_features)
    np.save(output_dir / "iot_test_labels.npy", iot_test_labels)
    
    with open(output_dir / "preprocessor.pkl", 'wb') as f:
        pickle.dump(preprocessor, f)
    
    feature_dim = iot_train_features.shape[1]
    
    print(f"Preprocessed data saved to {output_dir}")
    print(f"Feature dimension: {feature_dim}")
    print(f"Number of clients: {len(all_client_data)}")
    
    if config['model']['input_dim'] != feature_dim:
        print(f"\nWARNING: Config input_dim ({config['model']['input_dim']}) != actual feature dimension ({feature_dim})")
        print(f"Please update configs/config.yaml with input_dim: {feature_dim}")


if __name__ == "__main__":
    main()


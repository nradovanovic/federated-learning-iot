# Federated Learning for Attack Detection in Distributed IoT and PC Networks

This repository implements a federated learning pipeline for intrusion detection in distributed IoT and PC networks using the FTARL IDS Dataset.

## Project Overview

This project demonstrates how Federated Learning can enable secure and efficient training of intrusion detection models for distributed IoT and PC networks without requiring centralized sharing of raw data. The implementation uses:

- **Transformer-based Autoencoder** for anomaly detection
- **Federated Averaging (FedAvg)** using Flower framework
- **Multiple clients** simulating IoT and PC devices
- **Comprehensive evaluation metrics** (Precision, Recall, F1, ROC AUC)

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data loading and preprocessing
│   ├── model.py                # Transformer Autoencoder model
│   ├── client.py               # Federated learning client
│   ├── server.py               # Federated learning server
│   └── evaluation.py           # Evaluation metrics
├── scripts/
│   ├── download_dataset.py    # Dataset download instructions
│   ├── preprocess_data.py     # Data preprocessing script
│   ├── run_federated.py       # Main federated learning script
│   └── run_client.py          # Standalone client script
├── notebooks/
│   └── visualization.ipynb   # Visualization and analysis
├── configs/
│   └── config.yaml            # Configuration file
├── Datasets/                  # Dataset files (not included in repo)
├── Dockerfile                 # Docker image definition
├── docker-compose.yml         # Multi-container setup
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

### Prerequisites

- Python 3.10 or higher
- pip or conda
- Docker and Docker Compose (optional, for containerized setup)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd NISB
```

2. Create a virtual environment (recommended):
```bash
# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1

# Windows (Command Prompt)
python -m venv venv
venv\Scripts\activate.bat

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

**Note:** If you get an execution policy error on Windows PowerShell, run:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

3. Install dependencies:
```bash
# Upgrade pip first (use python.exe -m pip in virtual environment)
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset

### Download Instructions

The dataset is available at: https://data.mendeley.com/datasets/m8swht7tmn/1

1. Visit the Mendeley Data link above
2. Download the dataset files
3. Extract the CSV files to the `Datasets/` directory

Expected files:
- `iot_devices_dataset_for_training.csv`
- `iot_devices_dataset_for_testing.csv`

Alternatively, you can run:
```bash
python scripts/download_dataset.py
```
(This provides instructions for manual download due to authentication requirements)

## Usage

### Quick Start

1. **Preprocess data**: `python scripts/preprocess_data.py`
2. **Train model** (Flower simulation): `python scripts/run_federated.py`
   - Windows-friendly sequential alternative: `python scripts/run_federated_simple.py`
3. **Evaluate results**: `python scripts/evaluate_model.py`
4. **(Optional) Analyze datasets**: `python scripts/analyze_dataset.py`

### Step 1: Preprocess Data

Preprocess the datasets and assign them to clients:

```bash
python scripts/preprocess_data.py --config configs/config.yaml
```

This will:
- Load and preprocess the datasets
- Split data into train/validation/test sets
- Remove label-leaking and constant IoT features (e.g., `state_number`, `Tn*` aggregates, duplicate packet counts)
- Assign cleaned IoT data across the configured number of clients
- Save preprocessed data to `data/processed/`

### Step 2: Run Federated Learning

#### Option A: Single Machine Simulation (Recommended for Development)

Run the federated learning simulation on a single machine:

```bash
python scripts/run_federated.py --config configs/config.yaml
```

This uses Flower's simulation mode to run multiple clients on the same machine.

If you encounter Ray-related issues on Windows, use the sequential fallback:

```bash
python scripts/run_federated_simple.py --config configs/config.yaml
```

#### Option B: Distributed Setup with Docker

1. Build the Docker images:
```bash
docker-compose build
```

2. Start the server and clients:
```bash
docker-compose up
```

This will start:
- 1 server container
- 3 client containers

To scale to more clients, modify `docker-compose.yml` or use:
```bash
docker-compose up --scale client1=5
```

#### Option C: Manual Distributed Setup

1. Start the server (on one machine):
```bash
python src/server.py configs/config.yaml
```

2. Start clients (on same or different machines):
```bash
python scripts/run_client.py --cid 0 --server-address localhost:8080
python scripts/run_client.py --cid 1 --server-address localhost:8080
python scripts/run_client.py --cid 2 --server-address localhost:8080
```

### Step 3: Visualization

Open the Jupyter notebook for visualization and analysis:

```bash
jupyter notebook notebooks/visualization.ipynb
```

### Step 4 (Optional): Dataset Analysis

Generate descriptive statistics and plots for all raw CSV files:

```bash
python scripts/analyze_dataset.py --config configs/config.yaml --output reports/dataset_analysis
```

This produces:
- `dataset_summary.csv` with row counts, numeric feature counts, and attack rates
- Plots (`plots/` folder) showing class balances, feature histograms, correlations, and scatter relationships
- Optional arguments:
  - `--sample <N>`: down-sample each dataset for faster plotting
  - `--top-features <K>`: number of high-variance features to visualize (default 10)

> Tip: run this script before modelling when exploring new raw CSVs.

## Configuration

Edit `configs/config.yaml` to customize:

- **Federated Learning**: Number of clients, rounds, aggregation method
- **Model**: Architecture, dimensions, layers, dropout
- **Training**: Epochs, batch size, learning rate, optimizer
- **Data**: Dataset paths, splits, normalization, window size
- **Evaluation**: Metrics, threshold tuning
- **Server**: Address and port

### Example Configuration Changes

To use FedProx instead of FedAvg:
```yaml
federated:
  aggregation_method: "fedprox"

fedprox:
  mu: 0.01
```

To change the number of clients:
```yaml
federated:
  num_clients: 10
```

## Model Architecture

### Transformer Autoencoder

The default model uses a Transformer-based Autoencoder with:
- Input projection layer
- Transformer encoder (multi-head attention)
- Transformer decoder
- Output projection layer
- Positional encoding

### Alternative Architectures

You can switch to a simple autoencoder by changing the config:
```yaml
model:
  architecture: "simple_autoencoder"
```

## Evaluation Metrics

The system computes:
- **Precision** (macro and binary)
- **Recall** (macro and binary)
- **F1 Score** (macro and binary)
- **ROC AUC**
- **Confusion Matrix**

Metrics are calculated after each federated round and can be visualized in the Jupyter notebook.

## Reproducibility

The project includes:
- Fixed random seeds (configurable in `config.yaml`)
- Deterministic operations (when using CPU)
- Checkpointing support (can be extended)
- Complete configuration files

To ensure reproducibility:
1. Set `reproducibility.seed` in config
2. Set `reproducibility.deterministic: true`
3. Use the same Python and library versions

## Security & Privacy Considerations

### Current Implementation

- **No raw data sharing**: Only model parameters are shared
- **Local training**: Data remains on client devices
- **Secure aggregation**: Weighted averaging of model updates

### Optional Enhancements

The following security mechanisms can be integrated:

1. **Secure Aggregation**: Use cryptographic protocols to aggregate updates without revealing individual contributions
2. **Differential Privacy**: Add noise to gradients using DP-SGD
3. **Encrypted Communication**: Use TLS for all client-server communication
4. **Homomorphic Encryption**: Perform aggregation on encrypted parameters

### Trade-offs

- **Accuracy vs. Privacy**: Adding differential privacy may reduce model accuracy
- **Communication vs. Security**: Encrypted communication increases overhead
- **Computation vs. Privacy**: Homomorphic encryption significantly increases computation time

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure you're in the project root and PYTHONPATH includes the project directory
2. **Dataset not found**: Verify IoT dataset files are in `Datasets/`
3. **CUDA out of memory**: Reduce batch size or number of clients in config
4. **Port already in use**: Change the server port in `config.yaml`

### GPU Support

To use GPU acceleration:
1. Install CUDA-enabled PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
2. Set device to "cuda" in config or use `--device cuda` flag

## Performance Tips

1. **Use GPU**: Significantly faster training, especially for Transformer models
2. **Adjust batch size**: Larger batches = faster training but more memory
3. **Reduce local epochs**: Fewer epochs per round = faster convergence
4. **Use simulation mode**: Faster than distributed setup for development

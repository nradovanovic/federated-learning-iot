@echo off
echo ==========================================
echo Federated Learning IDS - Quick Start
echo ==========================================
echo.

echo Step 1: Checking Python environment...
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.10+
    exit /b 1
)

echo Step 2: Installing dependencies...
pip install -r requirements.txt

echo Step 3: Checking dataset...
if not exist "Datasets\iot_devices_dataset_for_training.csv" (
    echo Warning: Dataset not found. Please download from:
    echo https://data.mendeley.com/datasets/m8swht7tmn/1
    echo.
    echo Run: python scripts\download_dataset.py for instructions
    exit /b 1
)

echo Step 4: Preprocessing data...
python scripts\preprocess_data.py

echo Step 5: Detecting feature dimensions...
python scripts\detect_feature_dim.py

echo.
echo ==========================================
echo Setup complete!
echo ==========================================
echo.
echo To run federated learning:
echo   python scripts\run_federated.py
echo.
echo To visualize results:
echo   jupyter notebook notebooks\visualization.ipynb
echo.

pause


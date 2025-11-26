# config_params.py
import os

# ==========================
# 1. Paths & Directories
# ==========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'Research_and_Training', '02_Data')
RAW_AIS_DIR = os.path.join(DATA_DIR, 'raw_ais')
PROCESSED_AIS_DIR = os.path.join(DATA_DIR, 'processed_ais')

# ==========================
# 2. Physical & Environmental Parameters
# ==========================
PREDICT_AREA_NM = 50.0       # Prediction radius in Nautical Miles
SAMPLE_INTERVAL_MIN = 3      # Resampling interval in minutes

# Target Anchorage Polygon (Placeholder - User must update with actual coordinates)
# Format: List of (lon, lat) tuples
TARGET_ANCHORAGE_GIS = [
    (120.0, 30.0),
    (120.1, 30.0),
    (120.1, 30.1),
    (120.0, 30.1),
    (120.0, 30.0)
]

# ==========================
# 3. Data Structure & Features
# ==========================
RAW_AIS_COLUMNS = ['event_time', 'lon', 'lat', 'sog', 'cog', 'heading', 'mmsi']

# Crossformer Input Settings
INPUT_SEQ_LEN = 120          # Input sequence length (points)
# 120 points * 3 min = 360 min = 6 hours of history

# ==========================
# 4. Model Parameters
# ==========================
CROSSFORMER_PARAMS = {
    'input_len': INPUT_SEQ_LEN,
    'pred_len': 24,          # Placeholder, to be confirmed
    'd_model': 256,
    'n_heads': 4,
    # ...
}

SAC_PARAMS = {
    'gamma': 0.99,
    'tau': 0.005,
    # ...
}

DRO_PARAMS = {
    'num_scenarios': 100,
    'rho': 0.5,
    # ...
}

# ==========================
# 5. Optimization Parameters
# ==========================
NUM_SCENARIOS = 50
SERVICE_TIME_MIN = 60  # Minutes
SERVICE_TIME_MAX = 180 # Minutes
NUM_BERTHS = 5

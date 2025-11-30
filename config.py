## config.py ##

import os
import random
import numpy as np
import torch

# Artifact paths
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_gat_cnn_transformer.pth")
SCALER_FEATURE_PATH = os.path.join(ARTIFACTS_DIR, "feature_scaler.joblib")
SCALER_POLLUTANT_PATH = os.path.join(ARTIFACTS_DIR, "pollutant_scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "label_encoder.joblib")
COORDS_MAP_PATH = os.path.join(ARTIFACTS_DIR, "coords_map.json")
ALL_FEATURES_PATH = os.path.join(ARTIFACTS_DIR, "all_features.json")

# Data columns
DATETIME_COL = "datetime"
LOCATION_COL = "location_id"
POLLUTANT_COLS = [  # from CAMS (Copernicus Atmosphere Monitoring Service)
    'pm10_cams',
    'pm2_5_cams',
    'carbon_monoxide_cams',
    'nitrogen_dioxide_cams',
    'sulphur_dioxide_cams',
    'ozone_cams'
]
COORDS_COLS = ['lat', 'lon']

# Model configuration
HISTORY = 24  # 24 hours (1 day) of historical data
HORIZON = 8   # predict next 8 hours
D_MODEL = 64  # transformer hidden dimension, tuned on validation set
N_HEADS = 4   # multi-head attention heads
NUM_LAYERS = 6  # transformer encoder layers
DROPOUT = 0.4  # high dropout helps with small dataset
MAX_DISTANCE_KM = 30  # stations within 30km are considered neighbors

# Runtime configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42  # for reproducibility

# Set seeds for all random generators
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
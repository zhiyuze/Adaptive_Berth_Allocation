# deployment_config.py
# Configuration for Realtime Deployment

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Deployment Parameters
SCENARIO_COUNT = 100

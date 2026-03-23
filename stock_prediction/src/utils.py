import random
import numpy as np
import yaml
import os

def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    
    # Check if torch is installed to set it
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load project configuration."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

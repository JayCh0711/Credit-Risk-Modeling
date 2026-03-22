"""
Helper Utilities for Credit Risk Modeling
=========================================

Common utility functions used across the project.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import pandas as pd
import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
        
    Example:
        >>> set_random_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    logger.debug(f"Random seed set to {seed}")


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        
    Example:
        >>> config = load_config("configs/model_config.yaml")
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def save_config(config: Dict[str, Any], config_path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
        
    Example:
        >>> save_config({"key": "value"}, "configs/custom_config.yaml")
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    logger.info(f"Saved configuration to {config_path}")


def get_timestamp() -> str:
    """
    Get current timestamp as formatted string.
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS
        
    Example:
        >>> timestamp = get_timestamp()
        >>> print(timestamp)  # "20240115_143052"
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_model_id(model_name: str, version: str) -> str:
    """
    Generate unique model identifier.
    
    Args:
        model_name: Name of the model
        version: Model version
        
    Returns:
        Unique model identifier
        
    Example:
        >>> model_id = generate_model_id("pd_model", "1.0")
        >>> print(model_id)  # "pd_model_v1.0_20240115_143052"
    """
    timestamp = get_timestamp()
    return f"{model_name}_v{version}_{timestamp}"


def calculate_gini_from_auc(auc: float) -> float:
    """
    Calculate Gini coefficient from AUC.
    
    Gini = 2 * AUC - 1
    
    Args:
        auc: Area Under ROC Curve
        
    Returns:
        Gini coefficient
        
    Example:
        >>> gini = calculate_gini_from_auc(0.75)
        >>> print(gini)  # 0.50
    """
    return 2 * auc - 1


def calculate_auc_from_gini(gini: float) -> float:
    """
    Calculate AUC from Gini coefficient.
    
    AUC = (Gini + 1) / 2
    
    Args:
        gini: Gini coefficient
        
    Returns:
        AUC value
        
    Example:
        >>> auc = calculate_auc_from_gini(0.50)
        >>> print(auc)  # 0.75
    """
    return (gini + 1) / 2


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a decimal value as percentage string.
    
    Args:
        value: Decimal value (e.g., 0.75)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
        
    Example:
        >>> format_percentage(0.7532)
        '75.32%'
    """
    return f"{value * 100:.{decimals}f}%"


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if not.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
        
    Example:
        >>> path = ensure_directory("artifacts/models")
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_memory_usage(df: pd.DataFrame) -> Dict[str, float]:
    """
    Get memory usage of DataFrame in MB.
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        Dictionary with memory statistics
        
    Example:
        >>> memory = get_memory_usage(df)
        >>> print(memory)  # {"total_mb": 45.2, "per_column_avg_mb": 2.3}
    """
    total_bytes = df.memory_usage(deep=True).sum()
    total_mb = total_bytes / (1024 ** 2)
    
    return {
        "total_mb": round(total_mb, 2),
        "rows": len(df),
        "columns": len(df.columns),
        "per_row_bytes": round(total_bytes / len(df), 2) if len(df) > 0 else 0
    }


def save_artifact(
    obj: Any,
    filename: str,
    artifact_type: str = "models"
) -> str:
    """
    Save an artifact (model, features, etc.) to disk.
    
    Args:
        obj: Object to save
        filename: Filename without extension
        artifact_type: Type of artifact (models, features, reports)
        
    Returns:
        Path where artifact was saved
        
    Example:
        >>> path = save_artifact(model, "pd_model_v1", "models")
    """
    import joblib
    
    artifact_dir = ensure_directory(f"artifacts/{artifact_type}")
    filepath = artifact_dir / f"{filename}.joblib"
    
    joblib.dump(obj, filepath)
    logger.info(f"Saved artifact to {filepath}")
    
    return str(filepath)


def load_artifact(filepath: Union[str, Path]) -> Any:
    """
    Load an artifact from disk.
    
    Args:
        filepath: Path to artifact file
        
    Returns:
        Loaded object
        
    Example:
        >>> model = load_artifact("artifacts/models/pd_model_v1.joblib")
    """
    import joblib
    
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Artifact not found: {filepath}")
    
    obj = joblib.load(filepath)
    logger.info(f"Loaded artifact from {filepath}")
    
    return obj
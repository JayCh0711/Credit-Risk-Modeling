"""
Base Model Class for Credit Risk Modeling
==========================================

Abstract base class that all models must inherit from.
Ensures consistent interface across different model types.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from src.utils.logger import get_logger, audit_log
from src.utils.helpers import generate_model_id, ensure_directory
from src.utils.constants import ModelType, ModelStatus

logger = get_logger(__name__)


class BaseModel(ABC):
    """
    Abstract base class for all credit risk models.
    
    All model implementations must inherit from this class
    and implement the required abstract methods.
    
    Attributes:
        model_name: Name of the model
        model_type: Type of model (logistic_regression, xgboost, etc.)
        version: Model version
        model_id: Unique model identifier
        is_fitted: Whether model has been trained
    """
    
    def __init__(
        self,
        model_name: str,
        model_type: ModelType,
        version: str = "1.0.0",
        random_state: int = 42
    ):
        """
        Initialize base model.
        
        Args:
            model_name: Name for the model
            model_type: Type of model
            version: Model version string
            random_state: Random seed for reproducibility
        """
        self.model_name = model_name
        self.model_type = model_type
        self.version = version
        self.random_state = random_state
        
        # Generate unique model ID
        self.model_id = generate_model_id(model_name, version)
        
        # Model state
        self.model_ = None
        self.is_fitted_ = False
        self.feature_names_: List[str] = []
        
        # Training metadata
        self.training_date_: Optional[datetime] = None
        self.training_samples_: int = 0
        self.training_metrics_: Dict[str, float] = {}
        
        # Model status
        self.status = ModelStatus.DEVELOPMENT
        
        logger.info(f"Initialized {model_type.value} model: {model_name} (v{version})")
    
    @abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        **kwargs
    ) -> "BaseModel":
        """
        Train the model.
        
        Args:
            X: Training features
            y: Training target
            **kwargs: Additional training arguments
            
        Returns:
            Self
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted class labels (0 or 1)
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities.
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted probabilities for each class
        """
        pass
    
    def predict_default_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probability of default (class 1).
        
        Args:
            X: Features for prediction
            
        Returns:
            Predicted probability of default
        """
        proba = self.predict_proba(X)
        
        # Handle both 1D and 2D outputs
        if proba.ndim == 2:
            return proba[:, 1]
        return proba
    
    def _validate_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and align features for prediction.
        
        Args:
            X: Input features
            
        Returns:
            Validated features
        """
        if not self.is_fitted_:
            raise RuntimeError(f"Model {self.model_name} is not fitted.")
        
        # Check for missing features
        missing_features = set(self.feature_names_) - set(X.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        
        # Select and order features
        return X[self.feature_names_]
    
    def save(self, filepath: Optional[Union[str, Path]] = None) -> str:
        """
        Save model to disk.
        
        Args:
            filepath: Optional path to save model
            
        Returns:
            Path where model was saved
        """
        if filepath is None:
            save_dir = ensure_directory("artifacts/models")
            filepath = save_dir / f"{self.model_id}.joblib"
        
        filepath = Path(filepath)
        
        # Save model object
        model_data = {
            "model": self.model_,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "model_id": self.model_id,
            "version": self.version,
            "feature_names": self.feature_names_,
            "is_fitted": self.is_fitted_,
            "training_date": self.training_date_,
            "training_samples": self.training_samples_,
            "training_metrics": self.training_metrics_,
            "status": self.status,
            "random_state": self.random_state
        }
        
        joblib.dump(model_data, filepath)
        
        logger.info(f"Model saved to {filepath}")
        audit_log(
            action="SAVE",
            entity="MODEL",
            entity_id=self.model_id,
            details=f"Saved to {filepath}"
        )
        
        return str(filepath)
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "BaseModel":
        """
        Load model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded model instance
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        # Create instance and restore state
        instance = cls.__new__(cls)
        instance.model_ = model_data["model"]
        instance.model_name = model_data["model_name"]
        instance.model_type = model_data["model_type"]
        instance.model_id = model_data["model_id"]
        instance.version = model_data["version"]
        instance.feature_names_ = model_data["feature_names"]
        instance.is_fitted_ = model_data["is_fitted"]
        instance.training_date_ = model_data["training_date"]
        instance.training_samples_ = model_data["training_samples"]
        instance.training_metrics_ = model_data["training_metrics"]
        instance.status = model_data["status"]
        instance.random_state = model_data["random_state"]
        
        logger.info(f"Model loaded from {filepath}")
        audit_log(
            action="LOAD",
            entity="MODEL",
            entity_id=instance.model_id,
            details=f"Loaded from {filepath}"
        )
        
        return instance
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model metadata and information.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "model_type": self.model_type.value,
            "model_id": self.model_id,
            "version": self.version,
            "status": self.status.value,
            "is_fitted": self.is_fitted_,
            "feature_count": len(self.feature_names_),
            "training_date": self.training_date_.isoformat() if self.training_date_ else None,
            "training_samples": self.training_samples_,
            "training_metrics": self.training_metrics_
        }
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name='{self.model_name}', "
            f"type='{self.model_type.value}', "
            f"version='{self.version}', "
            f"fitted={self.is_fitted_})"
        )
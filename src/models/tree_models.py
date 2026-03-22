"""
Tree-Based Models for Credit Risk
==================================

XGBoost and LightGBM models for credit risk scoring.
Used as challenger models to benchmark against
logistic regression.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.models.base_model import BaseModel
from src.utils.logger import get_logger, audit_log
from src.utils.constants import ModelType
from src.utils.exceptions import ModelTrainingError

logger = get_logger(__name__)


class XGBoostModel(BaseModel):
    """
    XGBoost model for credit risk scoring.
    
    Gradient boosting model used as a challenger
    to benchmark against interpretable models.
    
    Example:
        >>> model = XGBoostModel("xgb_challenger")
        >>> model.fit(X_train, y_train, X_val, y_val)
        >>> predictions = model.predict_proba(X_test)
    """
    
    def __init__(
        self,
        model_name: str = "xgboost_model",
        version: str = "1.0.0",
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        min_child_weight: int = 50,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        scale_pos_weight: Optional[float] = None,
        early_stopping_rounds: int = 50,
        random_state: int = 42
    ):
        """
        Initialize XGBoost model.
        
        Args:
            model_name: Name for the model
            version: Model version
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            min_child_weight: Minimum sum of instance weight in child
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns
            scale_pos_weight: Balancing of positive and negative weights
            early_stopping_rounds: Early stopping patience
            random_state: Random seed
        """
        super().__init__(
            model_name=model_name,
            model_type=ModelType.XGBOOST,
            version=version,
            random_state=random_state
        )
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        
        # Best iteration tracking
        self.best_iteration_: Optional[int] = None
        self.feature_importances_: Optional[pd.DataFrame] = None
        
        logger.info(
            f"XGBoost initialized | "
            f"n_estimators={n_estimators}, max_depth={max_depth}, lr={learning_rate}"
        )
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs
    ) -> "XGBoostModel":
        """
        Train the XGBoost model.
        
        Args:
            X: Training features
            y: Training target
            X_val: Validation features (for early stopping)
            y_val: Validation target
            **kwargs: Additional arguments
            
        Returns:
            Self
        """
        import xgboost as xgb
        
        logger.info(f"Training {self.model_name} on {len(X)} samples...")
        
        start_time = datetime.now()
        
        try:
            # Store feature names
            self.feature_names_ = X.columns.tolist()
            
            # Calculate scale_pos_weight if not provided
            if self.scale_pos_weight is None:
                n_neg = (y == 0).sum()
                n_pos = (y == 1).sum()
                scale_pos_weight = n_neg / n_pos
            else:
                scale_pos_weight = self.scale_pos_weight
            
            # Initialize model
            self.model_ = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                min_child_weight=self.min_child_weight,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric="auc",
                n_jobs=-1
            )
            
            # Prepare evaluation set
            eval_set = [(X, y)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))
            
            # Fit model
            self.model_.fit(
                X, y,
                eval_set=eval_set,
                verbose=False
            )
            
            # Store best iteration
            self.best_iteration_ = self.model_.best_iteration if hasattr(self.model_, 'best_iteration') else self.n_estimators
            
            # Store training metadata
            self.is_fitted_ = True
            self.training_date_ = datetime.now()
            self.training_samples_ = len(X)
            
            # Calculate training metrics
            train_proba = self.predict_proba(X)[:, 1]
            from sklearn.metrics import roc_auc_score, log_loss
            
            self.training_metrics_ = {
                "auc": roc_auc_score(y, train_proba),
                "log_loss": log_loss(y, train_proba),
                "best_iteration": self.best_iteration_
            }
            
            # Extract feature importance
            self._extract_feature_importance()
            
            duration = (datetime.now() - start_time).total_seconds()
            
            logger.info(
                f"Training complete | "
                f"AUC: {self.training_metrics_['auc']:.4f} | "
                f"Best iteration: {self.best_iteration_} | "
                f"Duration: {duration:.2f}s"
            )
            
            audit_log(
                action="TRAIN",
                entity="MODEL",
                entity_id=self.model_id,
                details=f"AUC={self.training_metrics_['auc']:.4f}"
            )
            
            return self
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise ModelTrainingError(
                model_name=self.model_name,
                reason=str(e)
            )
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        X_validated = self._validate_features(X)
        return self.model_.predict(X_validated)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        X_validated = self._validate_features(X)
        return self.model_.predict_proba(X_validated)
    
    def _extract_feature_importance(self) -> None:
        """Extract feature importance from model."""
        importances = self.model_.feature_importances_
        
        self.feature_importances_ = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": importances
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        
        # Normalize importance
        self.feature_importances_["importance_normalized"] = (
            self.feature_importances_["importance"] / 
            self.feature_importances_["importance"].sum()
        )
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance."""
        if self.feature_importances_ is None:
            raise RuntimeError("Model not fitted.")
        return self.feature_importances_.copy()
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "scale_pos_weight": self.scale_pos_weight,
            "random_state": self.random_state
        }


class LightGBMModel(BaseModel):
    """
    LightGBM model for credit risk scoring.
    
    Gradient boosting model known for speed and efficiency.
    
    Example:
        >>> model = LightGBMModel("lgbm_challenger")
        >>> model.fit(X_train, y_train)
        >>> predictions = model.predict_proba(X_test)
    """
    
    def __init__(
        self,
        model_name: str = "lightgbm_model",
        version: str = "1.0.0",
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_data_in_leaf: int = 100,
        feature_fraction: float = 0.8,
        bagging_fraction: float = 0.8,
        bagging_freq: int = 5,
        is_unbalance: bool = True,
        random_state: int = 42
    ):
        """
        Initialize LightGBM model.
        
        Args:
            model_name: Name for the model
            version: Model version
            n_estimators: Number of boosting iterations
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            num_leaves: Maximum number of leaves
            min_data_in_leaf: Minimum data in leaf
            feature_fraction: Feature subsampling ratio
            bagging_fraction: Data subsampling ratio
            bagging_freq: Bagging frequency
            is_unbalance: Handle imbalanced classes
            random_state: Random seed
        """
        super().__init__(
            model_name=model_name,
            model_type=ModelType.LIGHTGBM,
            version=version,
            random_state=random_state
        )
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.bagging_freq = bagging_freq
        self.is_unbalance = is_unbalance
        
        self.best_iteration_: Optional[int] = None
        self.feature_importances_: Optional[pd.DataFrame] = None
        
        logger.info(
            f"LightGBM initialized | "
            f"n_estimators={n_estimators}, max_depth={max_depth}, lr={learning_rate}"
        )
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs
    ) -> "LightGBMModel":
        """
        Train the LightGBM model.
        
        Args:
            X: Training features
            y: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional arguments
            
        Returns:
            Self
        """
        import lightgbm as lgb
        
        logger.info(f"Training {self.model_name} on {len(X)} samples...")
        
        start_time = datetime.now()
        
        try:
            # Store feature names
            self.feature_names_ = X.columns.tolist()
            
            # Initialize model
            self.model_ = lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_data_in_leaf=self.min_data_in_leaf,
                feature_fraction=self.feature_fraction,
                bagging_fraction=self.bagging_fraction,
                bagging_freq=self.bagging_freq,
                is_unbalance=self.is_unbalance,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1
            )
            
            # Fit model
            eval_set = [(X, y)]
            if X_val is not None and y_val is not None:
                eval_set.append((X_val, y_val))
            
            self.model_.fit(
                X, y,
                eval_set=eval_set
            )
            
            # Store best iteration
            self.best_iteration_ = self.model_.best_iteration_ if hasattr(self.model_, 'best_iteration_') else self.n_estimators
            
            # Store training metadata
            self.is_fitted_ = True
            self.training_date_ = datetime.now()
            self.training_samples_ = len(X)
            
            # Calculate training metrics
            train_proba = self.predict_proba(X)[:, 1]
            from sklearn.metrics import roc_auc_score, log_loss
            
            self.training_metrics_ = {
                "auc": roc_auc_score(y, train_proba),
                "log_loss": log_loss(y, train_proba),
                "best_iteration": self.best_iteration_
            }
            
            # Extract feature importance
            self._extract_feature_importance()
            
            duration = (datetime.now() - start_time).total_seconds()
            
            logger.info(
                f"Training complete | "
                f"AUC: {self.training_metrics_['auc']:.4f} | "
                f"Duration: {duration:.2f}s"
            )
            
            audit_log(
                action="TRAIN",
                entity="MODEL",
                entity_id=self.model_id,
                details=f"AUC={self.training_metrics_['auc']:.4f}"
            )
            
            return self
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise ModelTrainingError(
                model_name=self.model_name,
                reason=str(e)
            )
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels."""
        X_validated = self._validate_features(X)
        return self.model_.predict(X_validated)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        X_validated = self._validate_features(X)
        return self.model_.predict_proba(X_validated)
    
    def _extract_feature_importance(self) -> None:
        """Extract feature importance."""
        importances = self.model_.feature_importances_
        
        self.feature_importances_ = pd.DataFrame({
            "feature": self.feature_names_,
            "importance": importances
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        
        self.feature_importances_["importance_normalized"] = (
            self.feature_importances_["importance"] / 
            self.feature_importances_["importance"].sum()
        )
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance."""
        if self.feature_importances_ is None:
            raise RuntimeError("Model not fitted.")
        return self.feature_importances_.copy()
    
    def get_hyperparameters(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "is_unbalance": self.is_unbalance,
            "random_state": self.random_state
        }
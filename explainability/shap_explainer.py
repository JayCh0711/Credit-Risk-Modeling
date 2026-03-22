"""
SHAP Explainability Module for Credit Risk Models
===================================================

Provides model-agnostic explanations using SHAP
(SHapley Additive exPlanations).

Regulatory Requirement:
- ECOA/Regulation B requires adverse action reasons
- SR 11-7 requires model interpretability documentation
- Fair lending requires disparate impact analysis
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import shap

from src.utils.logger import get_logger, audit_log
from src.utils.helpers import ensure_directory

logger = get_logger(__name__)


class SHAPExplainer:
    """
    SHAP-based model explainer for credit risk models.
    
    Provides:
    - Global feature importance
    - Local (individual) explanations
    - Feature interaction analysis
    
    Example:
        >>> explainer = SHAPExplainer(model)
        >>> explainer.fit(X_train)
        >>> explanations = explainer.explain(X_test)
    """
    
    def __init__(
        self,
        model: Any,
        model_type: str = "auto",
        max_samples: int = 1000
    ):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model object
            model_type: Type of model ('tree', 'linear', 'auto')
            max_samples: Maximum samples for background dataset
        """
        self.model = model
        self.model_type = model_type
        self.max_samples = max_samples
        
        # Will be set during fit
        self.explainer_ = None
        self.background_data_ = None
        self.feature_names_: List[str] = []
        self.is_fitted_ = False
        
        # Cached results
        self.global_shap_values_ = None
        
        logger.info(f"SHAPExplainer initialized | model_type={model_type}")
    
    def fit(self, X_background: pd.DataFrame) -> "SHAPExplainer":
        """
        Fit SHAP explainer with background dataset.
        
        Args:
            X_background: Background data for SHAP calculations
            
        Returns:
            Self
            
        Example:
            >>> explainer.fit(X_train)
        """
        
        
        logger.info(f"Fitting SHAP explainer on {len(X_background)} samples...")
        
        self.feature_names_ = X_background.columns.tolist()
        
        # Sample background data if too large
        if len(X_background) > self.max_samples:
            self.background_data_ = X_background.sample(
                n=self.max_samples, random_state=42
            )
        else:
            self.background_data_ = X_background.copy()
        
        # Determine explainer type
        actual_model = self._get_underlying_model()
        
        if self.model_type == "auto":
            self.model_type = self._detect_model_type(actual_model)
        
        # Create appropriate explainer
        if self.model_type == "tree":
            self.explainer_ = shap.TreeExplainer(actual_model)
        elif self.model_type == "linear":
            self.explainer_ = shap.LinearExplainer(
                actual_model,
                self.background_data_
            )
        else:
            # Use KernelExplainer as fallback (slower but model-agnostic)
            predict_fn = self._get_predict_function()
            background_summary = shap.kmeans(self.background_data_, 50)
            self.explainer_ = shap.KernelExplainer(predict_fn, background_summary)
        
        self.is_fitted_ = True
        logger.info(f"SHAP explainer fitted | type={self.model_type}")
        
        return self
    
    def _get_underlying_model(self) -> Any:
        """Extract the underlying sklearn/xgboost/lightgbm model."""
        if hasattr(self.model, 'model_'):
            return self.model.model_
        return self.model
    
    def _detect_model_type(self, model: Any) -> str:
        """Auto-detect model type for SHAP."""
        model_class = type(model).__name__.lower()
        
        if any(tree_type in model_class for tree_type in 
               ['xgb', 'lgbm', 'lightgbm', 'randomforest', 'gradient']):
            return "tree"
        elif 'logistic' in model_class or 'linear' in model_class:
            return "linear"
        else:
            return "kernel"
    
    def _get_predict_function(self):
        """Get prediction function for KernelExplainer."""
        if hasattr(self.model, 'predict_proba'):
            def predict_fn(X):
                if isinstance(X, np.ndarray):
                    X = pd.DataFrame(X, columns=self.feature_names_)
                proba = self.model.predict_proba(X)
                if proba.ndim == 2:
                    return proba[:, 1]
                return proba
            return predict_fn
        else:
            return self.model.predict
    
    def explain(
        self,
        X: pd.DataFrame,
        max_samples: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanations for given data.
        
        Args:
            X: Data to explain
            max_samples: Maximum samples to explain
            
        Returns:
            Dictionary with SHAP values and metadata
            
        Example:
            >>> explanations = explainer.explain(X_test)
        """
        if not self.is_fitted_:
            raise RuntimeError("Explainer not fitted. Call fit() first.")
        
        logger.info(f"Generating SHAP explanations for {len(X)} samples...")
        
        # Sample if needed
        if max_samples and len(X) > max_samples:
            X_sample = X.sample(n=max_samples, random_state=42)
        else:
            X_sample = X
        
        # Calculate SHAP values
        shap_values = self.explainer_.shap_values(X_sample)
        
        # Handle multi-output (binary classification returns list)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Take class 1 (default)
        
        # Get expected value (base value)
        expected_value = self.explainer_.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        result = {
            "shap_values": shap_values,
            "expected_value": expected_value,
            "feature_names": self.feature_names_,
            "data": X_sample,
            "n_samples": len(X_sample)
        }
        
        logger.info(f"SHAP explanations generated for {len(X_sample)} samples")
        
        return result
    
    def get_global_importance(
        self,
        X: pd.DataFrame,
        max_samples: Optional[int] = 500
    ) -> pd.DataFrame:
        """
        Calculate global feature importance using SHAP.
        
        Args:
            X: Data for importance calculation
            max_samples: Maximum samples to use
            
        Returns:
            DataFrame with feature importance
            
        Example:
            >>> importance = explainer.get_global_importance(X_train)
        """
        explanations = self.explain(X, max_samples)
        shap_values = explanations["shap_values"]
        
        # Calculate mean absolute SHAP value per feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            "feature": self.feature_names_,
            "mean_abs_shap": mean_abs_shap
        })
        
        # Normalize
        total = importance_df["mean_abs_shap"].sum()
        importance_df["importance_pct"] = (
            importance_df["mean_abs_shap"] / total * 100
        )
        
        # Sort by importance
        importance_df = importance_df.sort_values(
            "mean_abs_shap", ascending=False
        ).reset_index(drop=True)
        
        # Cache
        self.global_shap_values_ = shap_values
        
        logger.info("Global SHAP importance calculated")
        
        return importance_df
    
    def explain_single(
        self,
        X_single: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Explain a single prediction.
        
        Args:
            X_single: Single row DataFrame
            
        Returns:
            Dictionary with detailed explanation
            
        Example:
            >>> explanation = explainer.explain_single(X_test.iloc[[0]])
        """
        if not self.is_fitted_:
            raise RuntimeError("Explainer not fitted. Call fit() first.")
        
        if len(X_single) != 1:
            X_single = X_single.iloc[[0]]
        
        # Calculate SHAP values
        shap_values = self.explainer_.shap_values(X_single)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        shap_values = shap_values.flatten()
        
        # Get expected value
        expected_value = self.explainer_.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        # Create feature contribution table
        contributions = pd.DataFrame({
            "feature": self.feature_names_,
            "feature_value": X_single.iloc[0].values,
            "shap_value": shap_values,
            "abs_shap_value": np.abs(shap_values),
            "direction": ["Increases Risk" if s > 0 else "Decreases Risk" 
                         for s in shap_values]
        }).sort_values("abs_shap_value", ascending=False).reset_index(drop=True)
        
        # Calculate prediction
        predicted_value = expected_value + shap_values.sum()
        
        return {
            "expected_value": expected_value,
            "predicted_value": predicted_value,
            "contributions": contributions,
            "top_positive": contributions[contributions["shap_value"] > 0].head(5),
            "top_negative": contributions[contributions["shap_value"] < 0].head(5)
        }
    
    def get_feature_dependence(
        self,
        feature_name: str,
        X: pd.DataFrame,
        max_samples: int = 500
    ) -> pd.DataFrame:
        """
        Get SHAP dependence data for a single feature.
        
        Useful for understanding feature-target relationship.
        
        Args:
            feature_name: Feature to analyze
            X: Data to use
            max_samples: Maximum samples
            
        Returns:
            DataFrame with feature values and SHAP values
        """
        explanations = self.explain(X, max_samples)
        
        feature_idx = self.feature_names_.index(feature_name)
        
        return pd.DataFrame({
            "feature_value": explanations["data"][feature_name].values,
            "shap_value": explanations["shap_values"][:, feature_idx]
        })
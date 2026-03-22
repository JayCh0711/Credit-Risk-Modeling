"""
Feature Engineering Module for Credit Risk Modeling
====================================================

Handles feature creation, transformation, and preparation
for credit risk models.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.exceptions import FeatureEngineeringError
from src.features.woe_binning import WOEBinner, BinningResult
from src.features.feature_selection import FeatureSelector

logger = get_logger(__name__)


class FeatureEngineer:
    """
    Feature engineering pipeline for credit risk modeling.
    
    Combines:
    - WOE binning and transformation
    - Feature selection
    - Feature creation
    
    Example:
        >>> engineer = FeatureEngineer()
        >>> engineer.fit(X_train, y_train)
        >>> X_transformed = engineer.transform(X_train)
    """
    
    def __init__(
        self,
        woe_config: Optional[Dict[str, Any]] = None,
        selection_config: Optional[Dict[str, Any]] = None,
        create_interactions: bool = False,
        interaction_top_n: int = 5
    ):
        """
        Initialize FeatureEngineer.
        
        Args:
            woe_config: Configuration for WOE binning
            selection_config: Configuration for feature selection
            create_interactions: Whether to create interaction features
            interaction_top_n: Number of top features for interactions
        """
        # WOE Binner
        woe_params = woe_config or {}
        self.woe_binner = WOEBinner(**woe_params)
        
        # Feature Selector
        selection_params = selection_config or {}
        self.feature_selector = FeatureSelector(**selection_params)
        
        self.create_interactions = create_interactions
        self.interaction_top_n = interaction_top_n
        
        # Fitted attributes
        self.selected_features_: List[str] = []
        self.feature_ivs_: Dict[str, float] = {}
        self.is_fitted_ = False
        
        logger.info("FeatureEngineer initialized")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: Optional[List[str]] = None
    ) -> "FeatureEngineer":
        """
        Fit feature engineering pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            features: Features to process (default: all)
            
        Returns:
            Self
            
        Example:
            >>> engineer.fit(X_train, y_train)
        """
        logger.info("Fitting feature engineering pipeline...")
        
        if features is None:
            # Select numeric and categorical features
            features = X.select_dtypes(
                include=['int64', 'float64', 'object', 'category']
            ).columns.tolist()
        
        # Step 1: Fit WOE binning
        logger.info("Step 1: WOE binning...")
        self.woe_binner.fit(X, y, features)
        self.feature_ivs_ = self.woe_binner.feature_ivs_.copy()
        
        # Step 2: Feature selection
        logger.info("Step 2: Feature selection...")
        self.selected_features_ = self.feature_selector.fit_select(
            X, y, self.feature_ivs_
        )
        
        self.is_fitted_ = True
        
        logger.info(
            f"Feature engineering complete | "
            f"Selected: {len(self.selected_features_)} features"
        )
        
        # Audit log
        audit_log(
            action="FIT",
            entity="FEATURE_ENGINEERING",
            details=f"Selected {len(self.selected_features_)} features"
        )
        
        return self
    
    def transform(
        self,
        X: pd.DataFrame,
        include_original: bool = False
    ) -> pd.DataFrame:
        """
        Transform features using fitted pipeline.
        
        Args:
            X: Feature DataFrame
            include_original: Whether to include original features
            
        Returns:
            Transformed DataFrame
            
        Example:
            >>> X_transformed = engineer.transform(X_test)
        """
        if not self.is_fitted_:
            raise RuntimeError("FeatureEngineer not fitted. Call fit() first.")
        
        logger.info("Transforming features...")
        
        # Get WOE transformed features
        X_woe = self.woe_binner.transform(X, self.selected_features_)
        
        # Optionally create interactions
        if self.create_interactions:
            X_interactions = self._create_interactions(X_woe)
            X_woe = pd.concat([X_woe, X_interactions], axis=1)
        
        # Optionally include original features
        if include_original:
            X_woe = pd.concat([X[self.selected_features_], X_woe], axis=1)
        
        logger.info(f"Transformation complete | Shape: {X_woe.shape}")
        
        return X_woe
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: Optional[List[str]] = None,
        include_original: bool = False
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            features: Features to process
            include_original: Whether to include original features
            
        Returns:
            Transformed DataFrame
        """
        return self.fit(X, y, features).transform(X, include_original)
    
    def _create_interactions(self, X_woe: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features from top WOE features."""
        
        # Get top features by IV
        top_features = sorted(
            self.feature_ivs_.items(),
            key=lambda x: x[1],
            reverse=True
        )[:self.interaction_top_n]
        
        top_woe_cols = [f"{f}_woe" for f, _ in top_features if f"{f}_woe" in X_woe.columns]
        
        interactions = pd.DataFrame(index=X_woe.index)
        
        for i, col1 in enumerate(top_woe_cols):
            for col2 in top_woe_cols[i+1:]:
                interaction_name = f"{col1}__x__{col2}"
                interactions[interaction_name] = X_woe[col1] * X_woe[col2]
        
        logger.debug(f"Created {len(interactions.columns)} interaction features")
        
        return interactions
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance based on IV.
        
        Returns:
            DataFrame with feature importance
        """
        return self.woe_binner.get_iv_summary()
    
    def get_selected_features(self) -> List[str]:
        """
        Get list of selected features.
        
        Returns:
            List of feature names
        """
        return self.selected_features_.copy()
    
    def get_feature_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive feature engineering summary.
        
        Returns:
            Dictionary with summary statistics
        """
        return {
            "total_features_processed": len(self.feature_ivs_),
            "features_selected": len(self.selected_features_),
            "features_removed": len(self.feature_selector.removed_features_),
            "selected_features": self.selected_features_,
            "removed_features": self.feature_selector.get_removed_features(),
            "iv_summary": self.woe_binner.get_iv_summary().to_dict('records')
        }
"""
Feature Selection Module for Credit Risk Modeling
==================================================

Implements multiple feature selection methods:
- Information Value (IV) based selection
- Correlation filtering
- Variance Inflation Factor (VIF) for multicollinearity
- Statistical tests
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif

from src.utils.logger import get_logger, audit_log
from src.utils.exceptions import (
    FeatureSelectionError,
    HighCorrelationError,
    HighVIFError
)
from src.utils.constants import (
    IV_USELESS,
    MAX_CORRELATION,
    MAX_VIF
)

logger = get_logger(__name__)


class FeatureSelector:
    """
    Feature selection for credit risk modeling.
    
    Implements industry-standard feature selection methods:
    1. IV-based selection: Keep features with IV > threshold
    2. Correlation filter: Remove highly correlated features
    3. VIF filter: Remove features with high multicollinearity
    4. Combined selection: Apply all methods
    
    Example:
        >>> selector = FeatureSelector(iv_threshold=0.02, max_correlation=0.7)
        >>> selected_features = selector.fit_select(X_train, y_train, iv_values)
    """
    
    def __init__(
        self,
        iv_threshold: float = IV_USELESS,
        max_correlation: float = MAX_CORRELATION,
        max_vif: float = MAX_VIF,
        max_features: Optional[int] = None
    ):
        """
        Initialize FeatureSelector.
        
        Args:
            iv_threshold: Minimum IV to keep feature
            max_correlation: Maximum allowed correlation between features
            max_vif: Maximum allowed VIF
            max_features: Maximum number of features to select
        """
        self.iv_threshold = iv_threshold
        self.max_correlation = max_correlation
        self.max_vif = max_vif
        self.max_features = max_features
        
        # Selection results
        self.selected_features_: List[str] = []
        self.removed_features_: Dict[str, str] = {}  # feature -> reason
        self.selection_report_: Dict[str, Any] = {}
        
        logger.info(
            f"FeatureSelector initialized | "
            f"IV threshold: {iv_threshold}, Max correlation: {max_correlation}"
        )
    
    def select_by_iv(
        self,
        feature_ivs: Dict[str, float],
        min_iv: Optional[float] = None
    ) -> Tuple[List[str], List[str]]:
        """
        Select features based on Information Value.
        
        Args:
            feature_ivs: Dictionary of feature -> IV value
            min_iv: Minimum IV threshold (default: self.iv_threshold)
            
        Returns:
            Tuple of (selected features, removed features)
            
        Example:
            >>> selected, removed = selector.select_by_iv(iv_values)
        """
        if min_iv is None:
            min_iv = self.iv_threshold
        
        selected = []
        removed = []
        
        for feature, iv in feature_ivs.items():
            if iv >= min_iv:
                selected.append(feature)
            else:
                removed.append(feature)
                self.removed_features_[feature] = f"Low IV ({iv:.4f} < {min_iv})"
        
        logger.info(
            f"IV selection: {len(selected)} selected, {len(removed)} removed"
        )
        
        return selected, removed
    
    def filter_by_correlation(
        self,
        X: pd.DataFrame,
        features: List[str],
        feature_ivs: Optional[Dict[str, float]] = None
    ) -> Tuple[List[str], List[Tuple[str, str, float]]]:
        """
        Remove highly correlated features.
        
        When two features are highly correlated, keep the one with higher IV
        (or first one if IV not provided).
        
        Args:
            X: Feature DataFrame
            features: List of features to check
            feature_ivs: Optional IV values to decide which feature to keep
            
        Returns:
            Tuple of (selected features, removed pairs with correlation)
            
        Example:
            >>> selected, removed_pairs = selector.filter_by_correlation(X, features, iv_values)
        """
        logger.info(f"Checking correlations among {len(features)} features...")
        
        # Calculate correlation matrix
        X_subset = X[features].select_dtypes(include=[np.number])
        corr_matrix = X_subset.corr().abs()
        
        # Find highly correlated pairs
        removed_features = set()
        removed_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                feat_i = corr_matrix.columns[i]
                feat_j = corr_matrix.columns[j]
                correlation = corr_matrix.iloc[i, j]
                
                if correlation > self.max_correlation:
                    # Decide which to remove
                    if feature_ivs:
                        iv_i = feature_ivs.get(feat_i, 0)
                        iv_j = feature_ivs.get(feat_j, 0)
                        
                        if iv_i >= iv_j:
                            to_remove = feat_j
                        else:
                            to_remove = feat_i
                    else:
                        to_remove = feat_j  # Remove second one
                    
                    if to_remove not in removed_features:
                        removed_features.add(to_remove)
                        removed_pairs.append((feat_i, feat_j, correlation))
                        self.removed_features_[to_remove] = (
                            f"High correlation ({correlation:.4f}) with "
                            f"{feat_i if to_remove == feat_j else feat_j}"
                        )
        
        selected = [f for f in features if f not in removed_features]
        
        logger.info(
            f"Correlation filter: {len(selected)} selected, "
            f"{len(removed_features)} removed"
        )
        
        return selected, removed_pairs
    
    def calculate_vif(
        self,
        X: pd.DataFrame,
        features: List[str]
    ) -> pd.DataFrame:
        """
        Calculate Variance Inflation Factor for features.
        
        VIF > 5: Moderate multicollinearity
        VIF > 10: High multicollinearity
        
        Args:
            X: Feature DataFrame
            features: List of features to check
            
        Returns:
            DataFrame with VIF values
            
        Example:
            >>> vif_df = selector.calculate_vif(X, features)
        """
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        
        X_numeric = X[features].select_dtypes(include=[np.number]).dropna()
        
        if len(X_numeric.columns) < 2:
            return pd.DataFrame({"feature": features, "vif": [1.0] * len(features)})
        
        vif_data = []
        
        for i, feature in enumerate(X_numeric.columns):
            try:
                vif = variance_inflation_factor(X_numeric.values, i)
                vif_data.append({"feature": feature, "vif": vif})
            except:
                vif_data.append({"feature": feature, "vif": np.nan})
        
        vif_df = pd.DataFrame(vif_data)
        vif_df = vif_df.sort_values("vif", ascending=False)
        
        return vif_df
    
    def filter_by_vif(
        self,
        X: pd.DataFrame,
        features: List[str],
        iterative: bool = True
    ) -> Tuple[List[str], List[str]]:
        """
        Remove features with high VIF (multicollinearity).
        
        Args:
            X: Feature DataFrame
            features: List of features to check
            iterative: Whether to iteratively remove features
            
        Returns:
            Tuple of (selected features, removed features)
            
        Example:
            >>> selected, removed = selector.filter_by_vif(X, features)
        """
        logger.info(f"Checking VIF for {len(features)} features...")
        
        current_features = features.copy()
        removed = []
        
        if iterative:
            # Iteratively remove highest VIF feature
            while True:
                vif_df = self.calculate_vif(X, current_features)
                max_vif = vif_df["vif"].max()
                
                if max_vif <= self.max_vif or len(current_features) <= 2:
                    break
                
                # Remove feature with highest VIF
                worst_feature = vif_df.loc[vif_df["vif"].idxmax(), "feature"]
                current_features.remove(worst_feature)
                removed.append(worst_feature)
                self.removed_features_[worst_feature] = f"High VIF ({max_vif:.2f})"
                
                logger.debug(f"Removed '{worst_feature}' (VIF={max_vif:.2f})")
        else:
            # One-shot removal
            vif_df = self.calculate_vif(X, current_features)
            high_vif = vif_df[vif_df["vif"] > self.max_vif]["feature"].tolist()
            
            for feature in high_vif:
                current_features.remove(feature)
                removed.append(feature)
                vif_val = vif_df[vif_df["feature"] == feature]["vif"].values[0]
                self.removed_features_[feature] = f"High VIF ({vif_val:.2f})"
        
        logger.info(
            f"VIF filter: {len(current_features)} selected, {len(removed)} removed"
        )
        
        return current_features, removed
    
    def fit_select(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_ivs: Dict[str, float],
        apply_iv_filter: bool = True,
        apply_correlation_filter: bool = True,
        apply_vif_filter: bool = True
    ) -> List[str]:
        """
        Apply all selection methods and return final features.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            feature_ivs: Dictionary of feature IV values
            apply_iv_filter: Whether to apply IV filtering
            apply_correlation_filter: Whether to apply correlation filtering
            apply_vif_filter: Whether to apply VIF filtering
            
        Returns:
            List of selected feature names
            
        Example:
            >>> selected = selector.fit_select(X_train, y_train, iv_values)
        """
        logger.info("Starting feature selection pipeline...")
        
        # Start with all features that have IV values
        current_features = list(feature_ivs.keys())
        initial_count = len(current_features)
        
        # Step 1: IV filter
        if apply_iv_filter:
            current_features, _ = self.select_by_iv(
                {f: feature_ivs[f] for f in current_features}
            )
        
        # Step 2: Correlation filter
        if apply_correlation_filter and len(current_features) > 1:
            current_features, _ = self.filter_by_correlation(
                X, current_features, feature_ivs
            )
        
        # Step 3: VIF filter
        if apply_vif_filter and len(current_features) > 2:
            current_features, _ = self.filter_by_vif(X, current_features)
        
        # Step 4: Limit number of features
        if self.max_features and len(current_features) > self.max_features:
            # Keep top features by IV
            iv_sorted = sorted(
                [(f, feature_ivs.get(f, 0)) for f in current_features],
                key=lambda x: x[1],
                reverse=True
            )
            removed = [f for f, _ in iv_sorted[self.max_features:]]
            current_features = [f for f, _ in iv_sorted[:self.max_features]]
            
            for f in removed:
                self.removed_features_[f] = "Exceeded max_features limit"
        
        self.selected_features_ = current_features
        
        # Create report
        self.selection_report_ = {
            "initial_features": initial_count,
            "final_features": len(current_features),
            "removed_count": len(self.removed_features_),
            "removed_features": self.removed_features_.copy()
        }
        
        logger.info(
            f"Feature selection complete | "
            f"Selected: {len(current_features)}/{initial_count}"
        )
        
        # Audit log
        audit_log(
            action="SELECT",
            entity="FEATURES",
            details=f"Selected {len(current_features)} from {initial_count} features"
        )
        
        return current_features
    
    def get_selection_report(self) -> Dict[str, Any]:
        """
        Get detailed feature selection report.
        
        Returns:
            Dictionary with selection details
        """
        return self.selection_report_
    
    def get_removed_features(self) -> Dict[str, str]:
        """
        Get removed features with reasons.
        
        Returns:
            Dictionary of feature -> removal reason
        """
        return self.removed_features_.copy()
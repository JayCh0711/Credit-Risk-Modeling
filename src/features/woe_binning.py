"""
Weight of Evidence (WOE) and Information Value (IV) Module
==========================================================

Industry-standard binning technique for credit risk modeling.
Used for:
- Feature transformation (WOE encoding)
- Feature selection (IV-based)
- Scorecard development

Regulatory Note:
- WOE provides monotonic relationship with log-odds
- IV measures predictive power (required for SR 11-7 documentation)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.utils.logger import get_logger, audit_log
from src.utils.exceptions import WOEBinningError, LowInformationValueError
from src.utils.constants import (
    IV_USELESS,
    IV_WEAK,
    IV_MEDIUM,
    IV_STRONG,
    MIN_BIN_SIZE,
    MAX_BINS
)

logger = get_logger(__name__)


@dataclass
class BinningResult:
    """
    Container for binning results of a single feature.
    
    Attributes:
        feature_name: Name of the feature
        iv: Information Value
        bins: List of bin edges or categories
        woe_values: WOE value for each bin
        bin_stats: Detailed statistics per bin
    """
    feature_name: str
    iv: float
    bins: List[Any]
    woe_values: Dict[Any, float]
    bin_stats: pd.DataFrame
    is_numeric: bool
    monotonic: bool = True
    
    @property
    def iv_strength(self) -> str:
        """Get IV strength category."""
        if self.iv < IV_USELESS:
            return "Not Predictive"
        elif self.iv < IV_WEAK:
            return "Weak"
        elif self.iv < IV_MEDIUM:
            return "Medium"
        elif self.iv < IV_STRONG:
            return "Strong"
        else:
            return "Very Strong"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "iv": self.iv,
            "iv_strength": self.iv_strength,
            "n_bins": len(self.bins) if self.is_numeric else len(self.woe_values),
            "is_monotonic": self.monotonic,
            "is_numeric": self.is_numeric
        }


class WOEBinner:
    """
    Weight of Evidence Binner for credit risk modeling.
    
    Performs optimal binning of features and calculates WOE/IV.
    
    WOE Formula:
        WOE = ln(Distribution of Goods / Distribution of Bads)
        
    IV Formula:
        IV = Σ (Distribution of Goods - Distribution of Bads) × WOE
    
    IV Interpretation:
        < 0.02: Not predictive
        0.02 - 0.1: Weak
        0.1 - 0.3: Medium
        0.3 - 0.5: Strong
        > 0.5: Very Strong (check for overfitting)
    
    Example:
        >>> binner = WOEBinner()
        >>> binner.fit(X_train, y_train)
        >>> X_woe = binner.transform(X_train)
    """
    
    def __init__(
        self,
        min_bin_size: float = MIN_BIN_SIZE,
        max_bins: int = MAX_BINS,
        min_iv: float = IV_USELESS,
        handle_missing: str = "separate_bin",
        regularization: float = 0.5
    ):
        """
        Initialize WOEBinner.
        
        Args:
            min_bin_size: Minimum proportion of samples per bin (default 5%)
            max_bins: Maximum number of bins for numerical features
            min_iv: Minimum IV to consider feature predictive
            handle_missing: How to handle missing values ('separate_bin' or 'mode')
            regularization: Smoothing factor to avoid extreme WOE values
        """
        self.min_bin_size = min_bin_size
        self.max_bins = max_bins
        self.min_iv = min_iv
        self.handle_missing = handle_missing
        self.regularization = regularization
        
        # Fitted attributes
        self.binning_results_: Dict[str, BinningResult] = {}
        self.feature_ivs_: Dict[str, float] = {}
        self.is_fitted_ = False
        
        logger.info(
            f"WOEBinner initialized | "
            f"min_bin_size: {min_bin_size}, max_bins: {max_bins}"
        )
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: Optional[List[str]] = None
    ) -> "WOEBinner":
        """
        Fit WOE binning on training data.
        
        Args:
            X: Feature DataFrame
            y: Binary target Series (0/1)
            features: List of features to bin (default: all)
            
        Returns:
            Self
            
        Example:
            >>> binner.fit(X_train, y_train)
        """
        logger.info(f"Fitting WOE binning on {len(X)} samples...")
        
        if features is None:
            features = X.columns.tolist()
        
        # Validate target
        if not set(y.dropna().unique()).issubset({0, 1}):
            raise ValueError("Target must be binary (0/1)")
        
        n_goods = (y == 0).sum()
        n_bads = (y == 1).sum()
        
        logger.info(f"Target distribution - Goods: {n_goods:,}, Bads: {n_bads:,}")
        
        # Fit each feature
        for feature in features:
            try:
                result = self._fit_feature(X[feature], y, feature)
                self.binning_results_[feature] = result
                self.feature_ivs_[feature] = result.iv
                
                logger.debug(
                    f"  {feature}: IV={result.iv:.4f} ({result.iv_strength}), "
                    f"Bins={len(result.woe_values)}"
                )
                
            except Exception as e:
                logger.warning(f"Failed to bin '{feature}': {str(e)}")
                continue
        
        self.is_fitted_ = True
        
        # Summary
        n_predictive = sum(1 for iv in self.feature_ivs_.values() if iv >= self.min_iv)
        logger.info(
            f"WOE fitting complete | "
            f"Features: {len(self.feature_ivs_)}, Predictive (IV>={self.min_iv}): {n_predictive}"
        )
        
        # Audit log
        audit_log(
            action="FIT",
            entity="WOE_BINNING",
            details=f"Features: {len(self.feature_ivs_)}, Predictive: {n_predictive}"
        )
        
        return self
    
    def _fit_feature(
        self,
        feature: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> BinningResult:
        """
        Fit binning for a single feature.
        
        Args:
            feature: Feature Series
            target: Target Series
            feature_name: Name of feature
            
        Returns:
            BinningResult object
        """
        # Check if numeric or categorical
        is_numeric = pd.api.types.is_numeric_dtype(feature)
        
        if is_numeric:
            return self._fit_numeric_feature(feature, target, feature_name)
        else:
            return self._fit_categorical_feature(feature, target, feature_name)
    
    def _fit_numeric_feature(
        self,
        feature: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> BinningResult:
        """Fit binning for numeric feature using quantile-based binning."""
        
        # Handle missing values
        mask_valid = ~feature.isna()
        feature_valid = feature[mask_valid]
        target_valid = target[mask_valid]
        
        # Calculate number of bins based on unique values
        n_unique = feature_valid.nunique()
        n_bins = min(self.max_bins, n_unique)
        
        if n_bins < 2:
            raise WOEBinningError(
                feature_name=feature_name,
                reason=f"Too few unique values: {n_unique}"
            )
        
        # Calculate quantile-based bin edges
        try:
            # Use qcut for equal-frequency binning
            _, bin_edges = pd.qcut(
                feature_valid, 
                q=n_bins, 
                retbins=True, 
                duplicates='drop'
            )
            bin_edges = bin_edges.tolist()
            
            # Extend edges to include all values
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            
        except ValueError:
            # Fall back to equal-width binning
            bin_edges = np.linspace(
                feature_valid.min(), 
                feature_valid.max(), 
                n_bins + 1
            ).tolist()
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
        
        # Assign bins
        feature_binned = pd.cut(
            feature_valid, 
            bins=bin_edges, 
            labels=False, 
            include_lowest=True
        )
        
        # Calculate WOE and IV
        bin_stats, woe_values, iv = self._calculate_woe_iv(
            feature_binned, 
            target_valid,
            feature_name
        )
        
        # Handle missing values as separate bin
        if self.handle_missing == "separate_bin" and feature.isna().any():
            missing_stats = self._calculate_missing_bin_stats(
                feature, target, feature_name
            )
            bin_stats = pd.concat([bin_stats, missing_stats])
            woe_values["Missing"] = missing_stats["woe"].values[0]
            iv += missing_stats["iv_contribution"].values[0]
        
        # Check monotonicity
        woe_list = [woe_values[i] for i in sorted(woe_values.keys()) if i != "Missing"]
        is_monotonic = self._check_monotonicity(woe_list)
        
        return BinningResult(
            feature_name=feature_name,
            iv=iv,
            bins=bin_edges,
            woe_values=woe_values,
            bin_stats=bin_stats,
            is_numeric=True,
            monotonic=is_monotonic
        )
    
    def _fit_categorical_feature(
        self,
        feature: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> BinningResult:
        """Fit binning for categorical feature."""
        
        # Handle missing
        feature_filled = feature.fillna("Missing") if self.handle_missing == "separate_bin" else feature
        
        # Get unique categories
        categories = feature_filled.dropna().unique().tolist()
        
        if len(categories) < 2:
            raise WOEBinningError(
                feature_name=feature_name,
                reason=f"Too few categories: {len(categories)}"
            )
        
        # Calculate WOE and IV
        bin_stats, woe_values, iv = self._calculate_woe_iv_categorical(
            feature_filled, 
            target,
            feature_name
        )
        
        return BinningResult(
            feature_name=feature_name,
            iv=iv,
            bins=categories,
            woe_values=woe_values,
            bin_stats=bin_stats,
            is_numeric=False,
            monotonic=True  # N/A for categorical
        )
    
    def _calculate_woe_iv(
        self,
        feature_binned: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> Tuple[pd.DataFrame, Dict[int, float], float]:
        """
        Calculate WOE and IV for binned feature.
        
        Returns:
            Tuple of (bin_stats DataFrame, woe_values dict, total IV)
        """
        # Create cross-tabulation
        cross_tab = pd.crosstab(feature_binned, target)
        
        # Handle case where columns might not exist
        if 0 not in cross_tab.columns:
            cross_tab[0] = 0
        if 1 not in cross_tab.columns:
            cross_tab[1] = 0
        
        cross_tab = cross_tab[[0, 1]]
        cross_tab.columns = ["goods", "bads"]
        
        # Add regularization to avoid division by zero
        cross_tab["goods"] = cross_tab["goods"] + self.regularization
        cross_tab["bads"] = cross_tab["bads"] + self.regularization
        
        # Calculate totals
        total_goods = cross_tab["goods"].sum()
        total_bads = cross_tab["bads"].sum()
        
        # Calculate distributions
        cross_tab["dist_goods"] = cross_tab["goods"] / total_goods
        cross_tab["dist_bads"] = cross_tab["bads"] / total_bads
        
        # Calculate WOE
        cross_tab["woe"] = np.log(cross_tab["dist_goods"] / cross_tab["dist_bads"])
        
        # Calculate IV contribution
        cross_tab["iv_contribution"] = (
            (cross_tab["dist_goods"] - cross_tab["dist_bads"]) * cross_tab["woe"]
        )
        
        # Total IV
        total_iv = cross_tab["iv_contribution"].sum()
        
        # Create WOE mapping
        woe_values = cross_tab["woe"].to_dict()
        
        # Add bin info
        cross_tab["bin"] = cross_tab.index
        cross_tab["count"] = cross_tab["goods"] + cross_tab["bads"] - 2 * self.regularization
        cross_tab["bad_rate"] = (cross_tab["bads"] - self.regularization) / cross_tab["count"]
        
        return cross_tab, woe_values, total_iv
    
    def _calculate_woe_iv_categorical(
        self,
        feature: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> Tuple[pd.DataFrame, Dict[str, float], float]:
        """Calculate WOE and IV for categorical feature."""
        
        # Create cross-tabulation
        cross_tab = pd.crosstab(feature, target)
        
        if 0 not in cross_tab.columns:
            cross_tab[0] = 0
        if 1 not in cross_tab.columns:
            cross_tab[1] = 0
            
        cross_tab = cross_tab[[0, 1]]
        cross_tab.columns = ["goods", "bads"]
        
        # Add regularization
        cross_tab["goods"] = cross_tab["goods"] + self.regularization
        cross_tab["bads"] = cross_tab["bads"] + self.regularization
        
        # Calculate totals
        total_goods = cross_tab["goods"].sum()
        total_bads = cross_tab["bads"].sum()
        
        # Calculate distributions
        cross_tab["dist_goods"] = cross_tab["goods"] / total_goods
        cross_tab["dist_bads"] = cross_tab["bads"] / total_bads
        
        # Calculate WOE
        cross_tab["woe"] = np.log(cross_tab["dist_goods"] / cross_tab["dist_bads"])
        
        # Calculate IV contribution
        cross_tab["iv_contribution"] = (
            (cross_tab["dist_goods"] - cross_tab["dist_bads"]) * cross_tab["woe"]
        )
        
        # Total IV
        total_iv = cross_tab["iv_contribution"].sum()
        
        # Create WOE mapping
        woe_values = cross_tab["woe"].to_dict()
        
        # Add bin info
        cross_tab["category"] = cross_tab.index
        cross_tab["count"] = cross_tab["goods"] + cross_tab["bads"] - 2 * self.regularization
        cross_tab["bad_rate"] = (cross_tab["bads"] - self.regularization) / cross_tab["count"]
        
        return cross_tab, woe_values, total_iv
    
    def _calculate_missing_bin_stats(
        self,
        feature: pd.Series,
        target: pd.Series,
        feature_name: str
    ) -> pd.DataFrame:
        """Calculate statistics for missing value bin."""
        
        mask_missing = feature.isna()
        goods = ((target == 0) & mask_missing).sum() + self.regularization
        bads = ((target == 1) & mask_missing).sum() + self.regularization
        
        total_goods = (target == 0).sum() + self.regularization * (self.max_bins + 1)
        total_bads = (target == 1).sum() + self.regularization * (self.max_bins + 1)
        
        dist_goods = goods / total_goods
        dist_bads = bads / total_bads
        
        woe = np.log(dist_goods / dist_bads)
        iv_contribution = (dist_goods - dist_bads) * woe
        
        return pd.DataFrame({
            "bin": ["Missing"],
            "goods": [goods],
            "bads": [bads],
            "dist_goods": [dist_goods],
            "dist_bads": [dist_bads],
            "woe": [woe],
            "iv_contribution": [iv_contribution],
            "count": [mask_missing.sum()],
            "bad_rate": [bads / (goods + bads)]
        }).set_index("bin")
    
    def _check_monotonicity(self, woe_values: List[float]) -> bool:
        """Check if WOE values are monotonic."""
        if len(woe_values) < 2:
            return True
        
        increasing = all(woe_values[i] <= woe_values[i+1] for i in range(len(woe_values)-1))
        decreasing = all(woe_values[i] >= woe_values[i+1] for i in range(len(woe_values)-1))
        
        return increasing or decreasing
    
    def transform(
        self,
        X: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Transform features to WOE values.
        
        Args:
            X: Feature DataFrame
            features: Features to transform (default: all fitted features)
            
        Returns:
            DataFrame with WOE-transformed features
            
        Example:
            >>> X_woe = binner.transform(X_train)
        """
        if not self.is_fitted_:
            raise RuntimeError("WOEBinner not fitted. Call fit() first.")
        
        if features is None:
            features = list(self.binning_results_.keys())
        
        X_woe = pd.DataFrame(index=X.index)
        
        for feature in features:
            if feature not in self.binning_results_:
                logger.warning(f"Feature '{feature}' not in fitted features, skipping")
                continue
            
            result = self.binning_results_[feature]
            
            if result.is_numeric:
                X_woe[f"{feature}_woe"] = self._transform_numeric(
                    X[feature], result
                )
            else:
                X_woe[f"{feature}_woe"] = self._transform_categorical(
                    X[feature], result
                )
        
        logger.info(f"Transformed {len(X_woe.columns)} features to WOE")
        return X_woe
    
    def _transform_numeric(
        self,
        feature: pd.Series,
        result: BinningResult
    ) -> pd.Series:
        """Transform numeric feature to WOE."""
        
        # Bin the feature
        feature_binned = pd.cut(
            feature,
            bins=result.bins,
            labels=False,
            include_lowest=True
        )
        
        # Map to WOE
        woe_series = feature_binned.map(result.woe_values)
        
        # Handle missing
        if "Missing" in result.woe_values:
            woe_series = woe_series.fillna(result.woe_values["Missing"])
        else:
            # Use median WOE for missing
            median_woe = np.median(list(result.woe_values.values()))
            woe_series = woe_series.fillna(median_woe)
        
        return woe_series
    
    def _transform_categorical(
        self,
        feature: pd.Series,
        result: BinningResult
    ) -> pd.Series:
        """Transform categorical feature to WOE."""
        
        feature_filled = feature.fillna("Missing")
        woe_series = feature_filled.map(result.woe_values)
        
        # Handle unseen categories with median WOE
        median_woe = np.median(list(result.woe_values.values()))
        woe_series = woe_series.fillna(median_woe)
        
        return woe_series
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        features: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            features: Features to process
            
        Returns:
            WOE-transformed DataFrame
        """
        return self.fit(X, y, features).transform(X, features)
    
    def get_iv_summary(self) -> pd.DataFrame:
        """
        Get summary of Information Values for all features.
        
        Returns:
            DataFrame with IV values sorted by importance
            
        Example:
            >>> iv_summary = binner.get_iv_summary()
            >>> print(iv_summary.head(10))
        """
        if not self.is_fitted_:
            raise RuntimeError("WOEBinner not fitted. Call fit() first.")
        
        data = []
        for feature, result in self.binning_results_.items():
            data.append({
                "feature": feature,
                "iv": result.iv,
                "iv_strength": result.iv_strength,
                "n_bins": len(result.woe_values),
                "is_numeric": result.is_numeric,
                "is_monotonic": result.monotonic
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values("iv", ascending=False).reset_index(drop=True)
        
        return df
    
    def get_predictive_features(
        self,
        min_iv: Optional[float] = None
    ) -> List[str]:
        """
        Get list of features with IV above threshold.
        
        Args:
            min_iv: Minimum IV threshold (default: self.min_iv)
            
        Returns:
            List of predictive feature names
        """
        if min_iv is None:
            min_iv = self.min_iv
        
        return [
            feature for feature, iv in self.feature_ivs_.items()
            if iv >= min_iv
        ]
    
    def get_bin_stats(self, feature: str) -> pd.DataFrame:
        """
        Get detailed bin statistics for a feature.
        
        Args:
            feature: Feature name
            
        Returns:
            DataFrame with bin statistics
        """
        if feature not in self.binning_results_:
            raise ValueError(f"Feature '{feature}' not found")
        
        return self.binning_results_[feature].bin_stats